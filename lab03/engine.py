"""Student training loop, validation-based model selection and inference."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from data import (CLASSES, CXRDataset, audit_splits, build_transform,
                  read_labeled, read_test, write_submission)
from metrics import classification_metrics, save_json, write_evaluation, write_predictions
from modeling import WEIGHT_NAMES, build_model
from runtime import choose_device, environment, now, seed_everything, seed_worker, synchronize


def load_splits(args):
    root = args.data_root.resolve()
    return (read_labeled(root / args.train_dir, args.train_csv),
            read_labeled(root / args.val_dir, args.val_csv))


def class_weights(labels, power=0.5):
    counts = torch.bincount(torch.tensor(labels), minlength=len(CLASSES)).float()
    if (counts == 0).any():
        raise ValueError("Training requires examples of all four classes")
    weights = counts.pow(-power)
    # Weighted loss is averaged over examples; expected weight on train is one.
    return weights / ((weights * counts).sum() / counts.sum())


def make_loader(records, transform, *, batch_size, workers, device, seed,
                training=False, balance="none"):
    generator = torch.Generator().manual_seed(seed)
    sampler = None
    if training and balance == "sampler":
        labels = torch.tensor([record.label for record in records])
        counts = torch.bincount(labels, minlength=len(CLASSES)).double()
        sampler = WeightedRandomSampler(1 / counts[labels], len(records), replacement=True,
                                        generator=generator)
    return DataLoader(CXRDataset(records, transform), batch_size=batch_size,
                      shuffle=training and sampler is None, sampler=sampler,
                      num_workers=workers, pin_memory=device.type == "cuda",
                      worker_init_fn=seed_worker, generator=generator)


@torch.inference_mode()
def evaluate_model(model, loader, device):
    model.eval()
    targets, names, probabilities = [], [], []
    loss_sum = 0.0
    for images, labels, filenames in loader:
        logits = model(images.to(device))
        labels = labels.to(device)
        loss_sum += nn.functional.cross_entropy(logits, labels, reduction="sum").item()
        probabilities.append(logits.softmax(dim=1).cpu().numpy())
        targets.extend(labels.cpu().tolist())
        names.extend(filenames)
    probs = np.concatenate(probabilities)
    metrics = classification_metrics(targets, probs.argmax(axis=1))
    metrics["loss"] = loss_sum / len(targets)
    metrics["loss_definition"] = "unweighted cross entropy without label smoothing"
    return metrics, names, probs, targets


def serialize_args(args):
    return {key: str(value.resolve()) if isinstance(value, Path) else value
            for key, value in vars(args).items() if not key.startswith("_")}


def check_data(args):
    device = choose_device(args.device)
    seed_everything(args.seed, args.threads)
    train, val = load_splits(args)
    test = read_test(args.data_root / args.test_dir, args.sample_csv)
    audit = audit_splits(train, val, test, verify_images=True)
    if args.strict_counts and audit["warnings"]:
        raise ValueError("Strict dataset check failed: " + "; ".join(audit["warnings"]))
    result = {"environment": environment(device), "dataset": audit}
    if args.output:
        if args.output.exists():
            raise FileExistsError(args.output)
        save_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("DATA CHECK PASSED" + (" (see count/duplicate warnings)" if audit["warnings"] else ""))


def train(args):
    device = choose_device(args.device)
    seed_everything(args.seed, args.threads)
    train_records, val_records = load_splits(args)
    print("Checking image integrity and exact train/validation overlap...", flush=True)
    audit = audit_splits(train_records, val_records, verify_images=args.verify_images)
    if args.strict_counts and audit["warnings"]:
        raise ValueError("Strict dataset check failed: " + "; ".join(audit["warnings"]))
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=False)
    config = serialize_args(args)
    config["classes"] = list(CLASSES)
    config["initial_weights"] = WEIGHT_NAMES[args.model] if args.pretrained else None
    config["model_selection"] = "max validation macro-F1; lower validation CE breaks ties"
    config["train_loss_definition"] = "mean over examples of class-weighted, optionally smoothed cross entropy"
    config["label_manifest_sha256"] = {
        split: hashlib.sha256(path.read_bytes()).hexdigest()
        for split, path in (("train", args.train_csv), ("val", args.val_csv)) if path is not None}
    save_json(run / "config.json", config)
    save_json(run / "dataset.json", audit)
    if args.train_csv is not None:
        preparation = args.train_csv.parent / "preparation.json"
        if preparation.is_file():
            report = json.loads(preparation.read_text())
            if report.get("train_manifest_sha256") == config["label_manifest_sha256"]["train"]:
                save_json(run / "data_preparation.json", report)
    save_json(run / "environment.json", environment(device))
    source_dir = run / "source"
    source_dir.mkdir()
    hashes = {}
    for path in sorted(Path(__file__).parent.glob("*.py")):
        shutil.copy2(path, source_dir / path.name)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    save_json(run / "source_sha256.json", hashes)
    started = now()
    save_json(run / "status.json", {"status": "running", "started_at": started})
    try:
        _train(args, config, audit, device, run, train_records, val_records)
    except BaseException as exc:
        save_json(run / "status.json", {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                                       "started_at": started, "finished_at": now(),
                                       "error": f"{type(exc).__name__}: {exc}"})
        raise
    save_json(run / "status.json", {"status": "complete", "started_at": started, "finished_at": now()})


def _train(args, config, audit, device, run, train_records, val_records):
    train_loader = make_loader(train_records, build_transform(args.image_size, args.augmentation, args.equalize),
                               batch_size=args.batch_size, workers=args.workers, device=device,
                               seed=args.seed, training=True, balance=args.balance)
    val_loader = make_loader(val_records, build_transform(args.image_size, equalize=args.equalize),
                             batch_size=args.batch_size, workers=args.workers, device=device, seed=args.seed)
    model = build_model(args.model, args.pretrained).to(device)
    labels = [record.label for record in train_records]
    weights = class_weights(labels, args.class_weight_power) if args.balance == "weighted_ce" else None
    criterion = nn.CrossEntropyLoss(weight=weights.to(device) if weights is not None else None,
                                    label_smoothing=args.label_smoothing, reduction="none")
    save_json(run / "training_details.json", {
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "class_weights": weights.tolist() if weights is not None else [1.0] * len(CLASSES),
        "balance": args.balance, "sampler": "inverse-frequency, replacement" if args.balance == "sampler" else None,
        "train_transform": repr(train_loader.dataset.transform), "val_transform": repr(val_loader.dataset.transform),
    })
    backbone = [p for name, p in model.named_parameters() if not name.startswith("fc.")]
    optimizer = torch.optim.AdamW([
        {"params": backbone, "lr": args.lr * args.backbone_lr_factor},
        {"params": model.fc.parameters(), "lr": args.lr},
    ], weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_key = (-1.0, float("-inf"))
    best_epoch, stale = 0, 0
    header = ["epoch", "train_loss", "train_sampled_macro_f1", "val_loss", "val_macro_f1",
              "val_accuracy", "backbone_lr", "head_lr", "seconds", "is_best"]
    with (run / "history.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            synchronize(device)
            start = time.perf_counter()
            model.train()
            loss_sum, count = 0.0, 0
            train_targets, train_predictions = [], []
            for images, targets, _ in train_loader:
                images, targets = images.to(device), targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    logits = model(images)
                    loss = criterion(logits, targets).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
                loss_sum += loss.item() * len(targets)
                count += len(targets)
                train_targets.extend(targets.detach().cpu().tolist())
                train_predictions.extend(logits.detach().argmax(dim=1).cpu().tolist())
            val_metrics, _, _, _ = evaluate_model(model, val_loader, device)
            key = (val_metrics["macro_f1"], -val_metrics["loss"])
            improved = key > best_key
            if improved:
                best_key, best_epoch, stale = key, epoch, 0
                torch.save({"format_version": 1, "classes": list(CLASSES), "config": config,
                            "epoch": epoch, "val_metrics": val_metrics, "dataset": audit,
                            "state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()}},
                           run / "best.pt")
            else:
                stale += 1
            synchronize(device)
            row = {"epoch": epoch, "train_loss": loss_sum / count,
                   "train_sampled_macro_f1": classification_metrics(train_targets, train_predictions)["macro_f1"],
                   "val_loss": val_metrics["loss"], "val_macro_f1": val_metrics["macro_f1"],
                   "val_accuracy": val_metrics["accuracy"],
                   "backbone_lr": optimizer.param_groups[0]["lr"], "head_lr": optimizer.param_groups[1]["lr"],
                   "seconds": time.perf_counter() - start, "is_best": int(improved)}
            writer.writerow(row)
            handle.flush()
            print(f"epoch {epoch:03d}/{args.epochs} loss={row['train_loss']:.4f} "
                  f"val_macro_f1={row['val_macro_f1']:.4f} val_acc={row['val_accuracy']:.4f} "
                  f"seconds={row['seconds']:.1f}" + (" *" if improved else ""), flush=True)
            scheduler.step()
            if args.patience and stale >= args.patience:
                print(f"Early stopping; best epoch={best_epoch}", flush=True)
                break
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    metrics, names, probabilities, targets = evaluate_model(model, val_loader, device)
    metrics.update({"split": "validation", "best_epoch": best_epoch,
                    "selection": config["model_selection"], "kaggle_score": None})
    write_evaluation(run / "validation", metrics, names, probabilities, targets)
    save_json(run / "best_metrics.json", metrics)
    print(f"COMPLETE: best validation macro-F1={metrics['macro_f1']:.4f}; artifacts: {run}", flush=True)


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1 or tuple(checkpoint.get("classes", ())) != CLASSES:
        raise ValueError("Checkpoint format/class order does not match this project")
    config = checkpoint["config"]
    if tuple(config["classes"]) != CLASSES:
        raise ValueError("Checkpoint config has inconsistent class order")
    model = build_model(config["model"], pretrained=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.to(device).eval(), checkpoint


def evaluate_checkpoint(args):
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    device = choose_device(args.device)
    seed_everything(args.seed, args.threads)
    model, checkpoint = load_model(args.checkpoint, device)
    config = checkpoint["config"]
    records = read_labeled(args.data_root / args.val_dir, args.val_csv)
    loader = make_loader(records, build_transform(config["image_size"], equalize=config["equalize"]),
                         batch_size=args.batch_size, workers=args.workers, device=device, seed=args.seed)
    metrics, names, probabilities, targets = evaluate_model(model, loader, device)
    metrics.update({"split": "validation", "checkpoint": str(args.checkpoint.resolve()),
                    "checkpoint_epoch": checkpoint["epoch"], "kaggle_score": None})
    write_evaluation(args.output_dir, metrics, names, probabilities, targets)
    print(json.dumps(metrics, indent=2))


def predict(args):
    probability_path = args.output.with_name(args.output.stem + ".probabilities.csv")
    metadata_path = args.output.with_name(args.output.stem + ".metadata.json")
    for path in (args.output, probability_path, metadata_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite prediction artifact: {path}")
    device = choose_device(args.device)
    seed_everything(args.seed, args.threads)
    model, checkpoint = load_model(args.checkpoint, device)
    config = checkpoint["config"]
    records = read_test(args.data_root / args.test_dir, args.sample_csv)
    loader = make_loader(records, build_transform(config["image_size"], equalize=config["equalize"]),
                         batch_size=args.batch_size, workers=args.workers, device=device, seed=args.seed)
    names, probabilities = [], []
    with torch.inference_mode():
        for images, _, filenames in loader:
            probabilities.append(model(images.to(device)).softmax(dim=1).cpu().numpy())
            names.extend(filenames)
    probs = np.concatenate(probabilities)
    if names != [record.filename for record in records]:
        raise RuntimeError("Inference order differs from the sample CSV")
    # Validate probabilities before writing the required one-hot CSV.
    write_predictions(probability_path, names, probs)
    write_submission(args.sample_csv, probs.argmax(axis=1), args.output)
    save_json(metadata_path, {"created_at": now(), "checkpoint": str(args.checkpoint.resolve()),
                              "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                              "sample_csv_sha256": hashlib.sha256(args.sample_csv.read_bytes()).hexdigest(),
                              "checkpoint_epoch": checkpoint["epoch"], "classes": list(CLASSES),
                              "count": len(records), "format": "one-hot argmax; template row order preserved",
                              "environment": environment(device), "kaggle_score": None})
    print(f"Wrote {len(names)} predictions to {args.output}")


def summarize(args):
    rows = []
    for path in sorted(args.runs_dir.glob("*/best_metrics.json")):
        run = path.parent
        if not (run / "status.json").exists() or json.loads((run / "status.json").read_text())["status"] != "complete":
            continue
        config = json.loads((run / "config.json").read_text())
        metrics = json.loads(path.read_text())
        rows.append({"run": run.name, "model": config["model"], "seed": config["seed"],
                     "balance": config["balance"], "augmentation": config["augmentation"],
                     "equalize": config["equalize"], "best_epoch": metrics["best_epoch"],
                     "val_macro_f1": metrics["macro_f1"], "val_accuracy": metrics["accuracy"],
                     **{f"f1_{name}": metrics["per_class"][name]["f1"] for name in CLASSES}})
    if not rows:
        raise ValueError(f"No completed experiment runs under {args.runs_dir}")
    rows.sort(key=lambda row: row["val_macro_f1"], reverse=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Summarized {len(rows)} completed runs to {args.output}; scores are validation only")
