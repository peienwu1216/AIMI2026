"""Grad-CAM on held-out images: each image is explained by the fold model that never saw it.

    python explain.py --runs results/cv/abl-base results/cv/vit-raddino-518 --names ResNet18 RAD-DINO \
        --images 5280.jpeg 5282.jpeg ... --output ../report_work/results/fig_gradcam.png
    python explain.py --runs ... --auto-from results/cv/vit-raddino-518     # pick a panel automatically

Needs the fold checkpoints written by cv_train.py --save-checkpoints (fold<k>.pt). CNNs use the
last convolutional stage; ViTs use the input of the last block (patch tokens), the usual ViT Grad-CAM
target, because the CLS head ignores the patch tokens after the last block. Rows are models,
columns are images; each title shows that model's prediction for the image.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import cv_train  # noqa: E402
from cache_images import load as load_image  # noqa: E402
from data import CLASSES  # noqa: E402

SHORT = ["normal", "bacteria", "virus", "COVID"]


def target_layer(model, name):
    if name in ("raddino", "dinov2"):
        return model.blocks[-1].norm1, True
    for attr in ("layer4", "stages", "features", "conv_head"):  # ResNet, ConvNeXt, DenseNet, EfficientNet
        if hasattr(model, attr):
            layer = getattr(model, attr)
            return (layer[-1] if attr == "stages" else layer), False
    raise ValueError(f"no Grad-CAM target layer known for {name}")


def gradcam(model, layer, tokens, x, cls):
    store = {}
    handle = layer.register_forward_hook(lambda module, inputs, output: store.__setitem__("a", output))
    logits = model(x)
    handle.remove()
    act = store["a"]
    grad, = torch.autograd.grad(logits[0, cls], act)
    if tokens:
        prefix = getattr(model, "num_prefix_tokens", 1)
        act, grad = act[0, prefix:], grad[0, prefix:]
        side = int(round(len(act) ** 0.5))
        cam = F.relu((grad.mean(0) * act).sum(-1)).reshape(side, side)
    else:
        cam = F.relu((grad[0].mean((1, 2))[:, None, None] * act[0]).sum(0))
    cam = F.interpolate(cam[None, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    return logits.softmax(1)[0].detach().cpu().numpy(), (cam / (cam.max() + 1e-8)).detach().cpu().numpy()


def auto_panel(run):
    """One confident correct image per class, plus the most confident error of each main confusion."""
    rows = list(csv.DictReader((run / "folds.csv").open()))
    oof = np.load(run / "oof.npy")
    y = np.array([CLASSES.index(r["label"]) for r in rows])
    pred = oof.argmax(1)
    picks = []
    for k in range(4):
        idx = np.where((y == k) & (pred == k))[0]
        picks.append(idx[np.argmax(oof[idx, k])])
    for true, wrong in ((1, 2), (2, 1), (1, 3), (2, 3)):
        idx = np.where((y == true) & (pred == wrong))[0]
        if len(idx):
            picks.append(idx[np.argmax(oof[idx, wrong])])
    return [rows[i]["new_filename"] for i in picks]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--names", nargs="+")
    parser.add_argument("--images", nargs="*", default=[])
    parser.add_argument("--auto-from", type=Path, help="Choose the image panel from this run's OOF predictions")
    parser.add_argument("--data-root", type=Path, default=cv_train.BASE.parent / "_env" / "data")
    parser.add_argument("--output", type=Path, default=cv_train.BASE.parent / "report_work" / "results" / "fig_gradcam.png")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    names = args.names or [r.name for r in args.runs]
    images = list(dict.fromkeys(list(args.images) + (auto_panel(args.auto_from) if args.auto_from else [])))
    if not images:
        raise SystemExit("give --images and/or --auto-from")
    device = torch.device(args.device)
    rows = {r["new_filename"]: r for r in csv.DictReader((args.runs[0] / "folds.csv").open())}

    fig, axes = plt.subplots(len(args.runs) + 1, len(images), figsize=(2.2 * len(images), 2.35 * (len(args.runs) + 1)),
                             squeeze=False)
    report = {"images": images, "models": {}}
    for col, name in enumerate(images):
        r = rows[name]
        path = args.data_root / ("train_images" if r["origin"] == "train" else "val_images") / name
        raw, _ = load_image((path, 512, "stretch", "none"))
        axes[0, col].imshow(raw, cmap="gray")
        axes[0, col].set_title(f"{name}\ntrue: {SHORT[CLASSES.index(r['label'])]}", fontsize=7)
    for row, (run, label) in enumerate(zip(args.runs, names), start=1):
        cfg = json.loads((run / "config.json").read_text())
        ns = argparse.Namespace(**cfg)
        cv_train.GRAY_MEAN, cv_train.GRAY_STD = cv_train.NORMALIZATION.get(ns.model, (0.449, 0.226))
        fold_of = {r["new_filename"]: int(r["fold"]) for r in csv.DictReader((run / "folds.csv").open())}
        models = {}
        report["models"][label] = {}
        for col, name in enumerate(images):
            fold = fold_of[name]
            if fold not in models:
                state = torch.load(run / f"fold{fold}.pt", map_location="cpu")["state_dict"]
                model = cv_train.build(ns, pretrained=False)
                model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
                models[fold] = model.to(device).eval()
            model = models[fold]
            r = rows[name]
            path = args.data_root / ("train_images" if r["origin"] == "train" else "val_images") / name
            arr, _ = load_image((path, ns.image_size, ns.resize or "stretch", ns.equalize or "none"))
            x = cv_train.to_input(torch.as_tensor(arr)[None, None].to(device)).requires_grad_(False)
            probs, _ = gradcam(model, *target_layer(model, ns.model), x, 0)
            cls = int(probs.argmax())
            probs, cam = gradcam(model, *target_layer(model, ns.model), x, cls)
            ax = axes[row, col]
            ax.imshow(arr, cmap="gray")
            heat = ax.imshow(cam, cmap="inferno", alpha=0.45, vmin=0, vmax=1)
            ok = cls == CLASSES.index(r["label"])
            ax.set_title(f"{label}: {SHORT[cls]} {probs[cls]:.2f}", fontsize=7, color="black" if ok else "red")
            report["models"][label][name] = {"fold": fold, "pred": CLASSES[cls], "probs": probs.round(4).tolist()}
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Grad-CAM of the predicted class on held-out images (red title = wrong prediction)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 0.97, 1))
    cax = fig.add_axes((0.975, 0.15, 0.008, 0.6))
    fig.colorbar(heat, cax=cax).set_label("relative Grad-CAM", fontsize=7)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
