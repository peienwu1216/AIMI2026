"""Frozen RAD-DINO features + logistic-regression probe, in the K-fold output format.

RAD-DINO (Microsoft, MIT licence) is a DINOv2 ViT-B/14 pretrained self-supervised on
chest radiographs. Its `backbone_compatible.safetensors` uses Meta's DINOv2 key names, so it
loads directly into timm's `vit_base_patch14_dinov2`. The backbone is never fine-tuned here:
features (final-norm CLS token concatenated with the mean patch token, averaged over the
image and its horizontal flip) are extracted once, then a multinomial logistic regression
is fitted on the same folds as a reference cv_train.py run. The output directory mirrors
cv_train.py (folds.csv, oof.npy, test.npy), so ensemble.py can combine it with CNN runs.

    python raddino_probe.py extract --size 518 --device cpu
    python raddino_probe.py probe --folds-from results/cv/r18a1-384-e12 --run-name raddino-lr --nested
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

BASE = Path(__file__).resolve().parent
LOCAL_DEPS = BASE.parent / "_env" / "pydeps"
if LOCAL_DEPS.is_dir() and str(LOCAL_DEPS) not in sys.path:
    sys.path.append(str(LOCAL_DEPS))
import timm  # noqa: E402

from cache_images import decode  # noqa: E402
from data import CLASSES, read_labeled, read_test  # noqa: E402
from metrics import classification_metrics, save_json  # noqa: E402
from runtime import choose_device, now  # noqa: E402

WEIGHTS = Path(os.environ.get("RADDINO_WEIGHTS", BASE.parent / "_env" / "hf" / "rad-dino" / "backbone_compatible.safetensors"))
FEATURES = Path(os.environ.get("LAB03_FEATURES", BASE.parent / "_env" / "features"))
# Per-channel normalization of the grayscale image replicated to 3 channels.
NORM = {"raddino": ((0.5307,) * 3, (0.2583,) * 3),  # RAD-DINO preprocessor_config.json
        "dinov2": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))}  # ImageNet statistics used by DINOv2


def feature_file(args):
    suffix = "" if args.equalize == "none" else f"_{args.equalize}"
    return FEATURES / f"{args.backbone}_{args.size}{suffix}.npz"


def extract(args):
    device = choose_device(args.device)
    torch.set_num_threads(args.threads)
    if args.backbone == "raddino":  # DINOv2 ViT-B/14 continued on chest X-rays
        model = timm.create_model("vit_base_patch14_dinov2", pretrained=True, num_classes=0, img_size=args.size,
                                  pretrained_cfg_overlay={"file": str(WEIGHTS)})
    else:  # the same architecture with the natural-image DINOv2 weights (LVD-142M)
        model = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=args.size)
    model = model.to(device).eval()
    mean = torch.tensor(NORM[args.backbone][0], device=device).view(1, 3, 1, 1)
    std = torch.tensor(NORM[args.backbone][1], device=device).view(1, 3, 1, 1)
    root = args.data_root.resolve()
    train = read_labeled(root / "train_images", root / "prepared" / "train_data.csv")
    val = read_labeled(root / "val_images", root / "val_data.csv")
    test = read_test(root / "test_images", args.sample_csv)
    out = {}
    for split, records in (("pool", train + val), ("test", test)):
        images, _ = decode([r.path for r in records], args.size, args.workers, "stretch", args.equalize)
        feats, start = [], time.time()
        with torch.inference_mode():
            for i in range(0, len(images), args.batch_size):
                x = torch.as_tensor(images[i:i + args.batch_size], device=device).float().div(255)
                x = (x[:, None].expand(-1, 3, -1, -1) - mean) / std
                views = []
                for view in (x, x.flip(3)):
                    tokens = model.forward_features(view)  # final norm applied; [CLS, patches...]
                    views.append(torch.cat([tokens[:, 0], tokens[:, 1:].mean(1)], 1))
                feats.append(((views[0] + views[1]) / 2).float().cpu().numpy())
                if i // args.batch_size % 20 == 0:
                    print(f"{split}: {i + len(x)}/{len(images)} images, {time.time() - start:.0f}s", flush=True)
        out[split] = np.concatenate(feats)
        out[f"{split}_names"] = np.array([r.filename for r in records])
        if split == "pool":
            out["pool_labels"] = np.array([r.label for r in records])
    FEATURES.mkdir(parents=True, exist_ok=True)
    np.savez(feature_file(args), **out)
    print(f"Saved {feature_file(args)}", flush=True)


def probe(args):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    import csv
    data = np.load(feature_file(args))
    rows = list(csv.DictReader((args.folds_from / "folds.csv").open()))
    names = [r["new_filename"] for r in rows]
    if names != data["pool_names"].tolist():
        raise ValueError("Feature order differs from the reference run's folds.csv")
    folds = np.array([int(r["fold"]) for r in rows])
    y = data["pool_labels"]
    x, x_test = data["pool"], data["test"]
    run = (args.results_dir / args.run_name).resolve()
    run.mkdir(parents=True, exist_ok=False)
    shutil.copy2(args.folds_from / "folds.csv", run / "folds.csv")
    counts = np.bincount(y, minlength=len(CLASSES)).astype(float)
    weights = counts ** -args.class_weight_power

    def fit_predict(train_mask, c, *targets):
        scaler = StandardScaler().fit(x[train_mask])
        clf = LogisticRegression(C=c, max_iter=3000, class_weight={i: weights[i] for i in range(len(CLASSES))})
        clf.fit(scaler.transform(x[train_mask]), y[train_mask])
        return [clf.predict_proba(scaler.transform(t)) for t in targets]

    oof, tests, chosen = np.zeros((len(y), len(CLASSES))), [], {}
    if args.nested:  # C chosen inside each outer training set by inner CV over its four folds
        for f in np.unique(folds):
            inner = [g for g in np.unique(folds) if g != f]
            scores = {}
            for c in args.c_grid:
                inner_oof = np.zeros((len(y), len(CLASSES)))
                for g in inner:
                    inner_oof[folds == g] = fit_predict((folds != f) & (folds != g), c, x[folds == g])[0]
                m = folds != f
                scores[c] = classification_metrics(y[m], inner_oof[m].argmax(1))["macro_f1"]
            c = max(scores, key=scores.get)
            chosen[int(f)] = c
            oof[folds == f], test_probs = fit_predict(folds != f, c, x[folds == f], x_test)
            tests.append(test_probs)
            print(f"fold {f}: inner-CV C={c:g} ({scores[c]:.4f})", flush=True)
        score = classification_metrics(y, oof.argmax(1))["macro_f1"]
        c = chosen
    else:  # C chosen by OOF macro-F1 (mild selection bias; reported as such)
        best = None
        for c in args.c_grid:
            oof_c = np.zeros((len(y), len(CLASSES)))
            tests_c = []
            for f in np.unique(folds):
                oof_c[folds == f], test_probs = fit_predict(folds != f, c, x[folds == f], x_test)
                tests_c.append(test_probs)
            score = classification_metrics(y, oof_c.argmax(1))["macro_f1"]
            print(f"C={c:g}: OOF macro-F1={score:.4f}", flush=True)
            if best is None or score > best[0]:
                best = (score, c, oof_c, tests_c)
        score, c, oof, tests = best
    tests = np.stack(tests)
    np.save(run / "oof.npy", oof)
    np.save(run / "oof_best.npy", oof)
    np.save(run / "test.npy", tests)
    np.save(run / "test_best.npy", tests)
    save_json(run / "config.json", {"model": f"{args.backbone} ViT-B/14 frozen + logistic regression", "size": args.size,
                                     "equalize": args.equalize, "C": c, "C_grid": args.c_grid,
                                     "C_selection": "nested inner CV per outer fold" if args.nested else "OOF macro-F1",
                                     "class_weight_power": args.class_weight_power,
                                     "features": "final-norm CLS + mean patch token, averaged with hflip view",
                                     "folds_from": str(args.folds_from), "created_at": now()})
    save_json(run / "metrics.json", {"oof": classification_metrics(y, oof.argmax(1))})
    save_json(run / "status.json", {"status": "complete", "finished_at": now()})
    print(f"COMPLETE {args.run_name}: OOF macro-F1={score:.4f} with C={c}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--data-root", type=Path, default=BASE.parent / "_env" / "data")
    e.add_argument("--sample-csv", type=Path, default=BASE / "test_data_sample.csv")
    e.add_argument("--size", type=int, default=518)
    e.add_argument("--device", default="cpu")
    e.add_argument("--threads", type=int, default=4)
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--batch-size", type=int, default=16)
    e.add_argument("--equalize", choices=["none", "he", "clahe"], default="none")
    e.add_argument("--backbone", choices=["raddino", "dinov2"], default="raddino")
    e.set_defaults(func=extract)
    p = sub.add_parser("probe")
    p.add_argument("--size", type=int, default=518)
    p.add_argument("--folds-from", type=Path, required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--results-dir", type=Path, default=BASE / "results" / "cv")
    p.add_argument("--c-grid", type=float, nargs="+", default=[0.01, 0.03, 0.1, 0.3, 1.0])
    p.add_argument("--class-weight-power", type=float, default=0.5)
    p.add_argument("--equalize", choices=["none", "he", "clahe"], default="none", help="Which feature file to use")
    p.add_argument("--nested", action="store_true", help="Choose C by inner CV within each outer training set")
    p.add_argument("--backbone", choices=["raddino", "dinov2"], default="raddino")
    p.set_defaults(func=probe)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
