"""Dataset overview for the report: class counts per split, image size/format per class, examples.

Reads only image headers (plus a few thumbnails); no labels of the test set exist or are used.

    python data_overview.py --output ../report_work/results
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from data import CLASSES, read_labeled, read_test  # noqa: E402

BASE = Path(__file__).resolve().parent
COLORS = ["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=BASE.parent / "_env" / "data")
    parser.add_argument("--output", type=Path, default=BASE.parent / "report_work" / "results")
    args = parser.parse_args()
    root = args.data_root
    splits = {"train (cleaned)": read_labeled(root / "train_images", root / "prepared" / "train_data.csv"),
              "val": read_labeled(root / "val_images", root / "val_data.csv")}
    test = read_test(root / "test_images", BASE / "test_data_sample.csv")
    stats = {"counts": {s: dict(Counter(CLASSES[r.label] for r in recs)) for s, recs in splits.items()}}
    stats["counts"]["test"] = {"total": len(test)}
    pool = splits["train (cleaned)"] + splits["val"]
    sizes = {c: [] for c in CLASSES}
    formats = {c: Counter() for c in CLASSES}
    for r in pool:
        with Image.open(r.path) as im:
            sizes[CLASSES[r.label]].append(im.size)
            formats[CLASSES[r.label]][f"{r.path.suffix.lower()} {im.mode}"] += 1
    stats["image_size"] = {}
    for c in CLASSES:
        wh = np.array(sizes[c])
        stats["image_size"][c] = {"n": len(wh), "median_width": float(np.median(wh[:, 0])),
                                  "median_height": float(np.median(wh[:, 1])),
                                  "median_aspect_w_over_h": float(np.median(wh[:, 0] / wh[:, 1])),
                                  "formats": dict(formats[c])}
    test_formats = Counter(r.path.suffix.lower() for r in test)
    stats["test_formats"] = dict(test_formats)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for i, (split, recs) in enumerate(splits.items()):
        counts = [sum(r.label == k for r in recs) for k in range(4)]
        axes[0].bar(np.arange(4) + i * 0.4 - 0.2, counts, width=0.4, label=split, alpha=0.85)
    axes[0].set_xticks(range(4))
    axes[0].set_xticklabels(CLASSES)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("images (log scale)")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Class distribution", fontsize=10)
    for c, color in zip(CLASSES, COLORS):
        wh = np.array(sizes[c])
        axes[1].scatter(wh[:, 0], wh[:, 1], s=4 if c != "COVID-19" else 18, alpha=0.4 if c != "COVID-19" else 0.9,
                        color=color, label=c)
        axes[2].hist(wh[:, 0] / wh[:, 1], bins=40, range=(0.6, 2.2), alpha=0.5, density=True, color=color, label=c)
    axes[1].set_xlabel("width (px)")
    axes[1].set_ylabel("height (px)")
    axes[1].legend(fontsize=8, markerscale=2)
    axes[1].set_title("Original image size per class", fontsize=10)
    axes[2].set_xlabel("aspect ratio (width / height)")
    axes[2].set_ylabel("density")
    axes[2].legend(fontsize=8)
    axes[2].set_title("Aspect ratio per class", fontsize=10)
    fig.tight_layout()
    args.output.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output / "fig_data_overview.png", dpi=200)
    plt.close(fig)

    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(4, 5, figsize=(10, 8.4))
    for row, k in enumerate(range(4)):
        candidates = [r for r in pool if r.label == k]
        for col, idx in enumerate(rng.choice(len(candidates), 5, replace=False)):
            with Image.open(candidates[idx].path) as im:
                axes[row, col].imshow(im.convert("L"), cmap="gray")
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if col == 0:
                axes[row, col].set_ylabel(CLASSES[k], fontsize=11)
    fig.suptitle("Random training examples per class (original aspect ratio)", fontsize=11)
    fig.tight_layout()
    fig.savefig(args.output / "fig_examples.png", dpi=150)
    plt.close(fig)
    (args.output / "data_overview.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
