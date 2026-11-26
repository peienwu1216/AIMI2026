"""K-fold training on the pooled train+validation images with GPU-side augmentation.

Every image is decoded once into memory (grayscale, stretched to a square), kept on the
device as uint8, and augmented there, so the Apple-GPU training loop has no data loader.
Folds are stratified by class and grouped by exact-duplicate SHA-256, with a fixed fold
seed, so out-of-fold (OOF) probabilities from different runs can be compared and ensembled.

Each run directory receives:
  config.json, environment.json, folds.csv, history.csv, status.json
  oof.npy        (N, 4)     final-epoch OOF probabilities of the evaluated weights
  oof_best.npy   (N, 4)     OOF probabilities at each fold's best validation epoch (optimistic)
  test.npy       (K, T, 4)  test probabilities per fold from the final weights
  test_best.npy  (K, T, 4)  test probabilities per fold from the best-epoch weights
  metrics.json              OOF macro-F1 and per-class scores

    python cv_train.py --run-name r18-384 --model resnet18.a1_in1k --image-size 384
    python ensemble.py --runs results/cv/r18-384 --output submissions/LAB3_113511103_cv.csv
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

BASE = Path(__file__).resolve().parent
os.environ.setdefault("TORCH_HOME", str(BASE.parent / "_env" / "torch"))
os.environ.setdefault("HF_HOME", str(BASE.parent / "_env" / "hf"))
LOCAL_DEPS = BASE.parent / "_env" / "pydeps"  # timm lives here; the shared venv stays untouched
if LOCAL_DEPS.is_dir() and str(LOCAL_DEPS) not in sys.path:
    sys.path.append(str(LOCAL_DEPS))

import timm  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from cache_images import EQUALIZE_MODES, RESIZE_MODES, decode  # noqa: E402
from data import CLASSES, read_labeled, read_test  # noqa: E402
from metrics import classification_metrics, save_json  # noqa: E402
from runtime import choose_device, environment, now, seed_everything, synchronize  # noqa: E402

GRAY_MEAN, GRAY_STD = 0.449, 0.226  # mean of the ImageNet RGB statistics


# ----------------------------------------------------------------------------- data
def load_data(args):
    root = args.data_root.resolve()
    train_csv = args.train_csv or root / "prepared" / "train_data.csv"
    train = read_labeled(root / "train_images", train_csv)
    val = read_labeled(root / "val_images", root / "val_data.csv")
    test = read_test(root / "test_images", args.sample_csv)
    pool = train + val
    print(f"Decoding {len(pool)} labelled + {len(test)} test images at {args.image_size}px "
          f"(resize={args.resize}, equalize={args.equalize}) ...", flush=True)
    images, hashes = decode([r.path for r in pool], args.image_size, args.workers, args.resize, args.equalize)
    test_images, _ = decode([r.path for r in test], args.image_size, args.workers, args.resize, args.equalize)
    group_of: dict[str, int] = {}
    groups = np.array([group_of.setdefault(h, len(group_of)) for h in hashes])
    labels = np.array([r.label for r in pool])
    info = {"train_manifest": str(train_csv),
            "train_manifest_sha256": hashlib.sha256(Path(train_csv).read_bytes()).hexdigest(),
            "pool": len(pool), "from_train": len(train), "from_val": len(val), "test": len(test),
            "class_counts": {c: int((labels == i).sum()) for i, c in enumerate(CLASSES)},
            "exact_duplicate_images_grouped": int(len(groups) - len(group_of))}
    return (images, labels, groups, [r.filename for r in pool],
            ["train"] * len(train) + ["val"] * len(val), test_images, [r.filename for r in test], info)


def make_folds(labels, groups, k, seed):
    folds = np.full(len(labels), -1)
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for fold, (_, held) in enumerate(splitter.split(np.zeros(len(labels)), labels, groups)):
        folds[held] = fold
    assert (folds >= 0).all()
    return folds


def to_input(batch_u8):
    return (batch_u8.float() / 255.0 - GRAY_MEAN) / GRAY_STD


def augment(x, args):
    """Random affine + horizontal flip + intensity jitter on a float [0,1] N×1×H×W batch."""
    n, dev = x.shape[0], x.device
    u = lambda: torch.rand(n, device=dev) * 2 - 1  # noqa: E731
    angle = u() * math.radians(args.rotate)
    scale = 1 + u() * args.scale
    flip = torch.where(torch.rand(n, device=dev) < args.hflip, -1.0, 1.0)
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.stack([torch.stack([cos * flip, -sin, u() * 2 * args.translate], 1),
                         torch.stack([sin * flip, cos, u() * 2 * args.translate], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    if args.gamma > 0:
        x = x.clamp(1e-4, 1).pow(torch.exp(u() * args.gamma).view(n, 1, 1, 1))
    if args.contrast > 0 or args.brightness > 0:
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) * (1 + u() * args.contrast).view(n, 1, 1, 1) + mean + (u() * args.brightness).view(n, 1, 1, 1)
    if args.erase > 0:  # one random rectangle per selected image, filled with noise
        h, w = x.shape[2:]
        for i in torch.nonzero(torch.rand(n) < args.erase).flatten().tolist():
            eh, ew = int(h * np.random.uniform(0.1, 0.3)), int(w * np.random.uniform(0.1, 0.3))
            top, left = np.random.randint(0, h - eh), np.random.randint(0, w - ew)
            x[i, :, top:top + eh, left:left + ew] = torch.rand(1, eh, ew, device=dev)
    return x.clamp(0, 1)


# ----------------------------------------------------------------------------- model
RADDINO_DEFAULT = BASE.parent / "_env" / "hf" / "rad-dino" / "backbone_compatible.safetensors"
NORMALIZATION = {"raddino": (0.5307, 0.2583)}  # RAD-DINO preprocessor_config.json; others use ImageNet gray


def build(args, pretrained=True):
    if args.model == "raddino":  # DINOv2 ViT-B/14 pretrained on chest X-rays (Microsoft RAD-DINO, MIT)
        overlay = {"file": str(args.raddino_weights)} if pretrained else None
        return timm.create_model("vit_base_patch14_dinov2", pretrained=pretrained, pretrained_cfg_overlay=overlay,
                                 num_classes=len(CLASSES), in_chans=1, img_size=args.image_size,
                                 drop_rate=args.dropout, drop_path_rate=args.drop_path)
    if args.model == "dinov2":  # same ViT-B/14 architecture, natural-image (LVD-142M) self-supervised weights
        return timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=pretrained, num_classes=len(CLASSES),
                                 in_chans=1, img_size=args.image_size, drop_rate=args.dropout,
                                 drop_path_rate=args.drop_path)
    try:
        return timm.create_model(args.model, pretrained=pretrained, num_classes=len(CLASSES), in_chans=1,
                                 drop_rate=args.dropout, drop_path_rate=args.drop_path)
    except TypeError as exc:  # e.g. DenseNet has no stochastic depth
        if "drop_path_rate" not in str(exc):
            raise
        print(f"{args.model}: no drop-path support; training without it", flush=True)
        return timm.create_model(args.model, pretrained=pretrained, num_classes=len(CLASSES), in_chans=1,
                                 drop_rate=args.dropout)


def class_weights(labels, power):
    counts = np.bincount(labels, minlength=len(CLASSES)).astype(np.float64)
    weights = counts ** -power
    return torch.tensor(weights / ((weights * counts).sum() / counts.sum()), dtype=torch.float32)


class Loss(nn.Module):
    def __init__(self, weight, smoothing, focal_gamma):
        super().__init__()
        self.register_buffer("weight", weight)
        self.smoothing, self.gamma = smoothing, focal_gamma

    def forward(self, logits, target):
        logp = logits.float().log_softmax(1)
        k = logits.shape[1]
        soft = torch.full_like(logp, self.smoothing / k).scatter_(1, target[:, None], 1 - self.smoothing + self.smoothing / k)
        per_class = -(soft * logp)
        if self.gamma > 0:
            per_class = per_class * (1 - logp.exp()).pow(self.gamma)
        return (per_class.sum(1) * self.weight[target]).mean()


class EMA:
    def __init__(self, model, decay):
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.decay, self.steps = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        d = min(self.decay, (1 + self.steps) / (10 + self.steps))
        for e, m in zip(self.model.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(m.detach(), alpha=1 - d)
            else:
                e.copy_(m)


AMP_DTYPES = {"none": None, "fp16": torch.float16, "bf16": torch.bfloat16}
EVAL_AMP = None  # set in main(): CUDA evaluates under the same autocast dtype as training


@torch.inference_mode()
def predict(model, images_u8, batch_size, tta):
    """Returns (main, plain): main averages the horizontal flip when tta is on; plain never does."""
    model.eval()
    out, out_plain = [], []
    for i in range(0, len(images_u8), batch_size):
        x = to_input(images_u8[i:i + batch_size])
        if images_u8.is_cuda:
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(x.device.type, dtype=EVAL_AMP, enabled=EVAL_AMP is not None):
            plain = model(x).float().softmax(1)
            main = (plain + model(x.flip(3)).float().softmax(1)) / 2 if tta else plain
        out.append(main.cpu())
        out_plain.append(plain.cpu())
    return torch.cat(out).numpy(), torch.cat(out_plain).numpy()


def cross_entropy(probs, labels):
    return float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-7, 1)).mean())


# ----------------------------------------------------------------------------- training
def train_fold(fold, tr, va, images, labels, test_images, args, device, history):
    seed_everything(args.seed + fold, args.threads)
    model = build(args, args.pretrained).to(device)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    if args.layer_decay > 0:  # ViT: per-block LR scale decays from the head towards the patch embedding
        from timm.optim import create_optimizer_v2
        optimizer = create_optimizer_v2(model, opt="adamw", lr=args.lr, weight_decay=args.weight_decay,
                                        layer_decay=args.layer_decay)
        base_lrs = [args.lr * g.get("lr_scale", 1.0) for g in optimizer.param_groups]
    else:
        head = set(id(p) for p in model.get_classifier().parameters())
        groups = {"backbone_decay": [], "backbone_no_decay": [], "head": []}
        for p in model.parameters():
            key = "head" if id(p) in head else ("backbone_no_decay" if p.ndim <= 1 else "backbone_decay")
            groups[key].append(p)
        optimizer = torch.optim.AdamW([
            {"params": groups["backbone_decay"], "lr": args.lr, "weight_decay": args.weight_decay},
            {"params": groups["backbone_no_decay"], "lr": args.lr, "weight_decay": 0.0},
            {"params": groups["head"], "lr": args.lr * args.head_lr_mult, "weight_decay": args.weight_decay},
        ])
        base_lrs = [g["lr"] for g in optimizer.param_groups]
    steps_per_epoch = len(tr) // args.batch_size
    total, warm = steps_per_epoch * args.epochs, int(steps_per_epoch * args.warmup_epochs)

    def lr_factor(step):
        if step < warm:
            return (step + 1) / warm
        progress = (step - warm) / max(1, total - warm)
        return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    amp_dtype = AMP_DTYPES[args.amp]
    scaler = torch.amp.GradScaler(device.type, enabled=args.amp == "fp16")
    criterion = Loss(class_weights(labels[tr], args.class_weight_power), args.label_smoothing, args.focal_gamma).to(device)
    ema = EMA(model, args.ema) if args.ema > 0 else None
    tr_t = torch.as_tensor(tr, device=device)
    if args.sampler_power > 0:
        counts = np.bincount(labels[tr], minlength=len(CLASSES)).astype(np.float64)
        sample_p = torch.as_tensor(counts[labels[tr]] ** -args.sampler_power, dtype=torch.float64)
    labels_t = torch.as_tensor(labels, device=device)
    val_u8, val_y = images[torch.as_tensor(va, device=device)], labels[va]
    best = {"f1": -1.0, "loss": float("inf"), "epoch": 0, "state": None, "probs": None}
    step = 0
    for epoch in range(1, args.epochs + 1):
        synchronize(device)
        start = time.perf_counter()
        model.train()
        if args.sampler_power > 0:
            order = torch.multinomial(sample_p, len(tr), replacement=True).to(device)
        else:
            order = torch.randperm(len(tr), device=device)
        loss_sum = 0.0
        micro = args.micro_batch or args.batch_size
        for b in range(steps_per_epoch):
            batch = tr_t[order[b * args.batch_size:(b + 1) * args.batch_size]]
            for g, base in zip(optimizer.param_groups, base_lrs):
                g["lr"] = base * lr_factor(step)
            optimizer.zero_grad(set_to_none=True)
            loss = 0.0
            for chunk in batch.split(micro):  # gradient accumulation when micro < batch size
                x = augment(images[chunk].float() / 255.0, args)
                x = (x - GRAY_MEAN) / GRAY_STD
                if args.channels_last:
                    x = x.contiguous(memory_format=torch.channels_last)
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    logits = model(x)
                part = criterion(logits, labels_t[chunk]) * (len(chunk) / len(batch))
                scaler.scale(part).backward()
                loss = loss + part.detach()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            if ema:
                ema.update(model)
            loss_sum += loss.item()
            step += 1
        evaluated = ema.model if ema else model
        probs = predict(evaluated, val_u8, args.eval_batch_size, args.tta)[0]
        metrics = classification_metrics(val_y, probs.argmax(1))
        val_loss = cross_entropy(probs, val_y)
        improved = (metrics["macro_f1"], -val_loss) > (best["f1"], -best["loss"])
        if improved:
            best.update(f1=metrics["macro_f1"], loss=val_loss, epoch=epoch, probs=probs,
                        state={k: v.detach().to("cpu", copy=True) for k, v in evaluated.state_dict().items()})
        synchronize(device)
        row = {"fold": fold, "epoch": epoch, "train_loss": loss_sum / steps_per_epoch, "val_loss": val_loss,
               "val_macro_f1": metrics["macro_f1"], "val_accuracy": metrics["accuracy"],
               **{f"f1_{c}": metrics["per_class"][c]["f1"] for c in CLASSES},
               "lr": optimizer.param_groups[0]["lr"], "seconds": time.perf_counter() - start, "is_best": int(improved)}
        history.writerow(row)
        per_class = " ".join(f"{metrics['per_class'][c]['f1']:.3f}" for c in CLASSES)
        print(f"fold {fold} epoch {epoch:02d}/{args.epochs} loss={row['train_loss']:.4f} val_loss={val_loss:.4f} "
              f"val_f1={metrics['macro_f1']:.4f} acc={metrics['accuracy']:.4f} [{per_class}] "
              f"{row['seconds']:.0f}s" + (" *" if improved else ""), flush=True)
    evaluated = ema.model if ema else model
    out = {"best_epoch": best["epoch"], "oof_best": best["probs"]}
    out["oof"], out["oof_notta"] = predict(evaluated, val_u8, args.eval_batch_size, args.tta)
    out["test"], out["test_notta"] = predict(evaluated, test_images, args.eval_batch_size, args.tta)
    if ema:  # the same run without weight averaging: raw final weights
        out["oof_raw"] = predict(model, val_u8, args.eval_batch_size, args.tta)[0]
        out["test_raw"] = predict(model, test_images, args.eval_batch_size, args.tta)[0]
    else:
        out["oof_raw"], out["test_raw"] = out["oof"], out["test"]
    out["state"] = {k: v.detach().cpu() for k, v in evaluated.state_dict().items()}
    evaluated.load_state_dict(best["state"])
    out["test_best"] = predict(evaluated, test_images, args.eval_batch_size, args.tta)[0]
    return out


def main():
    parser = argparse.ArgumentParser(description="K-fold CXR training on train+val (see module docstring)")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--results-dir", type=Path, default=BASE / "results" / "cv")
    parser.add_argument("--data-root", type=Path, default=BASE.parent / "_env" / "data")
    parser.add_argument("--train-csv", type=Path, default=None, help="Default: <data-root>/prepared/train_data.csv")
    parser.add_argument("--sample-csv", type=Path, default=BASE / "test_data_sample.csv")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--workers", type=int, default=8, help="Image decoding processes")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--fold-seed", type=int, default=0, help="Keep fixed so runs share folds")
    parser.add_argument("--folds", type=int, nargs="*", help="Subset of folds to run (default: all)")
    parser.add_argument("--model", default="resnet18.a1_in1k",
                        help="Any timm model name with pretrained weights, or raddino / dinov2 (ViT-B/14)")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--resize", choices=RESIZE_MODES, default="stretch",
                        help="stretch = squash whole image; crop = resize + centre crop; pad = letterbox")
    parser.add_argument("--equalize", choices=EQUALIZE_MODES, default="none",
                        help="Histogram equalization (he) or CLAHE before resizing")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4, help="Backbone peak learning rate")
    parser.add_argument("--head-lr-mult", type=float, default=10.0)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-epochs", type=float, default=1.0)
    parser.add_argument("--min-lr-ratio", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--drop-path", type=float, default=0.05)
    parser.add_argument("--ema", type=float, default=0.998, help="EMA decay per step; 0 disables")
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--class-weight-power", type=float, default=0.5, help="0 = unweighted CE")
    parser.add_argument("--focal-gamma", type=float, default=0.0)
    parser.add_argument("--sampler-power", type=float, default=0.0, help="Class-balanced sampling exponent; 0 = shuffle")
    parser.add_argument("--rotate", type=float, default=10.0, help="Degrees")
    parser.add_argument("--scale", type=float, default=0.10)
    parser.add_argument("--translate", type=float, default=0.06, help="Fraction of image size")
    parser.add_argument("--hflip", type=float, default=0.5)
    parser.add_argument("--brightness", type=float, default=0.10)
    parser.add_argument("--contrast", type=float, default=0.15)
    parser.add_argument("--gamma", type=float, default=0.15, help="log-uniform gamma range")
    parser.add_argument("--erase", type=float, default=0.0, help="Probability of one random erasing box")
    parser.add_argument("--tta", action=argparse.BooleanOptionalAction, default=None,
                        help="Horizontal-flip TTA; default on when --hflip > 0")
    parser.add_argument("--amp", choices=["auto", "none", "fp16", "bf16"], default="auto",
                        help="Autocast dtype; auto = bf16 on CUDA, none elsewhere (fp16 uses a gradient scaler)")
    parser.add_argument("--micro-batch", type=int, default=0, help="Gradient accumulation chunk size; 0 = no accumulation")
    parser.add_argument("--layer-decay", type=float, default=0.0, help="Layer-wise LR decay (ViT); 0 disables")
    parser.add_argument("--channels-last", action=argparse.BooleanOptionalAction, default=None,
                        help="Default on for CUDA CNNs")
    parser.add_argument("--raddino-weights", type=Path, default=RADDINO_DEFAULT,
                        help="RAD-DINO backbone_compatible.safetensors (used when --model raddino)")
    parser.add_argument("--folds-file", type=Path, help="Reuse fold assignments from another run's folds.csv")
    parser.add_argument("--gpu-mem-fraction", type=float, default=0.0,
                        help="CUDA only: cap this process's share of GPU memory (0 = no cap)")
    parser.add_argument("--save-checkpoints", action="store_true", help="Save fp16 final weights per fold")
    parser.add_argument("--resume", action="store_true",
                        help="Continue an interrupted run directory: folds with fold<k>_result.npz are not retrained")
    args = parser.parse_args()
    if args.tta is None:
        args.tta = args.hflip > 0

    run = (args.results_dir / args.run_name).resolve()
    resuming = args.resume and (run / "folds.csv").exists()
    run.mkdir(parents=True, exist_ok=resuming)
    device = choose_device(args.device)
    seed_everything(args.seed, args.threads)
    if args.amp == "auto":
        args.amp = "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "none"
    if args.channels_last is None:
        args.channels_last = device.type == "cuda" and args.model not in ("raddino", "dinov2")
    if device.type == "cuda":  # speed over bitwise reproducibility on the GPU server
        if args.gpu_mem_fraction > 0:  # shared GPU: never take memory other users' jobs need
            torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction, torch.cuda.current_device())
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = True, False
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    global GRAY_MEAN, GRAY_STD, EVAL_AMP
    GRAY_MEAN, GRAY_STD = NORMALIZATION.get(args.model, (GRAY_MEAN, GRAY_STD))
    EVAL_AMP = AMP_DTYPES[args.amp] if device.type == "cuda" else None
    images, labels, groups, names, origin, test_images, test_names, data_info = load_data(args)
    if args.folds_file:
        with args.folds_file.open() as handle:
            assigned = {r["new_filename"]: int(r["fold"]) for r in csv.DictReader(handle)}
        if set(assigned) != set(names):
            raise ValueError(f"{args.folds_file} does not cover exactly this labelled pool")
        folds = np.array([assigned[n] for n in names])
        args.k = int(folds.max()) + 1
    else:
        folds = make_folds(labels, groups, args.k, args.fold_seed)
    selected = args.folds if args.folds else list(range(args.k))
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update({"classes": list(CLASSES), "data": data_info, "folds_run": selected,
                   "input": f"grayscale, stretched square resize, in_chans=1, mean {GRAY_MEAN} std {GRAY_STD}",
                   "oof_definition": "final-epoch weights (EMA if enabled); oof_best uses per-fold best epoch"})
    variants = ("", "_best", "_notta", "_raw")
    oofs = {v: np.full((len(labels), len(CLASSES)), np.nan) for v in variants}
    tests = {v: {} for v in variants}
    best_epochs, finished = {}, []
    if resuming:
        with (run / "folds.csv").open() as handle:
            if [int(r["fold"]) for r in csv.DictReader(handle)] != folds.tolist():
                raise ValueError(f"{run}: cannot resume, the stored fold assignment differs")
        for fold in selected:
            path = run / f"fold{fold}_result.npz"
            if not path.exists():
                continue
            saved = np.load(path)
            if not np.array_equal(saved["va"], np.where(folds == fold)[0]):
                raise ValueError(f"{path}: validation indices differ from the fold assignment")
            for v in variants:
                oofs[v][saved["va"]] = saved[f"oof{v}"]
                tests[v][fold] = saved[f"test{v}"]
            best_epochs[fold] = int(saved["best_epoch"])
            finished.append(fold)
        config["resumed_folds"] = finished
        print(f"resuming {args.run_name}: folds {finished} already finished", flush=True)
    save_json(run / "config.json", config)
    save_json(run / "environment.json", {**environment(device), "timm": timm.__version__})
    (run / "source").mkdir(exist_ok=resuming)
    for path in sorted(BASE.glob("*.py")):
        shutil.copy2(path, run / "source" / path.name)
    if not resuming:
        with (run / "folds.csv").open("x", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["new_filename", "origin", "label", "fold"])
            writer.writerows(zip(names, origin, [CLASSES[i] for i in labels], folds))
    save_json(run / "status.json", {"status": "running", "started_at": now(), "resumed_folds": finished})

    images_t = torch.as_tensor(images[:, None], device=device)
    test_t = torch.as_tensor(test_images[:, None], device=device)
    started = time.time()
    try:
        fields = ["fold", "epoch", "train_loss", "val_loss", "val_macro_f1", "val_accuracy",
                  *[f"f1_{c}" for c in CLASSES], "lr", "seconds", "is_best"]
        if resuming and (run / "history.csv").exists():  # keep only rows of finished folds
            with (run / "history.csv").open() as handle:
                kept = [r for r in csv.DictReader(handle) if int(r["fold"]) in finished]
        else:
            kept = []
        with (run / "history.csv").open("w", newline="") as handle:
            history = csv.DictWriter(handle, fieldnames=fields)
            history.writeheader()
            history.writerows(kept)

            class Flushing:
                def writerow(self, row):
                    history.writerow(row)
                    handle.flush()
            for fold in selected:
                if fold in finished:
                    continue
                tr, va = np.where(folds != fold)[0], np.where(folds == fold)[0]
                result = train_fold(fold, tr, va, images_t, labels, test_t, args, device, Flushing())
                np.savez(run / f"fold{fold}_result.npz", va=va, best_epoch=result["best_epoch"],
                         **{f"oof{v}": result[f"oof{v}"] for v in variants},
                         **{f"test{v}": result[f"test{v}"] for v in variants})
                for v in variants:
                    oofs[v][va] = result[f"oof{v}"]
                    tests[v][fold] = result[f"test{v}"]
                    np.save(run / f"oof{v}.npy", oofs[v])
                    np.save(run / f"test{v}.npy", np.stack([tests[v][f] for f in selected if f in tests[v]]))
                best_epochs[fold] = result["best_epoch"]
                state = result["state"]
                if args.save_checkpoints:
                    torch.save({"model": args.model, "image_size": args.image_size, "classes": list(CLASSES),
                                "state_dict": {k: v.half() if v.is_floating_point() else v for k, v in state.items()}},
                               run / f"fold{fold}.pt")
                if device.type == "mps":
                    torch.mps.empty_cache()
    except BaseException as exc:
        save_json(run / "status.json", {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                                       "error": f"{type(exc).__name__}: {exc}", "finished_at": now()})
        raise
    for v in variants:  # also covers a resumed run whose folds had all finished before the interruption
        np.save(run / f"oof{v}.npy", oofs[v])
        np.save(run / f"test{v}.npy", np.stack([tests[v][f] for f in selected]))
    oof = oofs[""]
    done = ~np.isnan(oof).any(1)
    result = {"folds_run": selected, "best_epochs": best_epochs, "minutes": (time.time() - started) / 60,
              "oof": classification_metrics(labels[done], oof[done].argmax(1)),
              "oof_best_epoch_optimistic": classification_metrics(labels[done], oofs["_best"][done].argmax(1)),
              "oof_without_tta": classification_metrics(labels[done], oofs["_notta"][done].argmax(1)),
              "oof_without_ema": classification_metrics(labels[done], oofs["_raw"][done].argmax(1)),
              "oof_cross_entropy": cross_entropy(oof[done], labels[done])}
    save_json(run / "metrics.json", result)
    save_json(run / "status.json", {"status": "complete", "finished_at": now()})
    m = result["oof"]
    print(f"COMPLETE {args.run_name}: OOF macro-F1={m['macro_f1']:.4f} acc={m['accuracy']:.4f} "
          f"per-class={[round(m['per_class'][c]['f1'], 4) for c in CLASSES]} "
          f"(best-epoch optimistic {result['oof_best_epoch_optimistic']['macro_f1']:.4f}) "
          f"in {result['minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main()
