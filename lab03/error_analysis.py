"""Error analysis on OOF predictions: confident mistakes, model complementarity, calibration.

    python error_analysis.py --runs results/cv/r18a1-384-e12 results/cv/raddino518-frozen-lr \
        --names "ResNet18" "RAD-DINO probe" --output ../report_work/results
Writes fig_errors_<name>.png (most confident errors per confusion type), fig_calibration.png,
and errors.json (pairwise McNemar tests, error overlap, expected calibration error).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from data import CLASSES  # noqa: E402

BASE = Path(__file__).resolve().parent
SHORT = ["normal", "bacteria", "virus", "COVID"]
PAIRS = [(1, 2), (2, 1), (3, None), (None, 3), (0, None), (None, 0)]  # (true, pred); None = any other class


def load(run: Path):
    rows = list(csv.DictReader((run / "folds.csv").open()))
    return rows, np.load(run / "oof.npy")


def mcnemar(correct_a, correct_b):
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    if b + c == 0:
        return b, c, 1.0
    stat = (abs(b - c) - 1) ** 2 / (b + c)  # continuity-corrected chi-square, 1 dof
    return b, c, float(math.erfc(math.sqrt(stat / 2)))


def ece(probs, y, bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total, curve = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            acc, avg = float((pred[m] == y[m]).mean()), float(conf[m].mean())
            total += m.mean() * abs(acc - avg)
            curve.append((avg, acc, int(m.sum())))
    return float(total), curve


def image_path(data_root, row):
    return data_root / ("train_images" if row["origin"] == "train" else "val_images") / row["new_filename"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument("--data-root", type=Path, default=BASE.parent / "_env" / "data")
    parser.add_argument("--output", type=Path, default=BASE.parent / "report_work" / "results")
    parser.add_argument("--per-type", type=int, default=4)
    args = parser.parse_args()
    if len(args.names) != len(args.runs):
        raise SystemExit("--names must match --runs")
    args.output.mkdir(parents=True, exist_ok=True)
    rows, _ = load(args.runs[0])
    y = np.array([CLASSES.index(r["label"]) for r in rows])
    probs = {}
    for name, run in zip(args.names, args.runs):
        r, p = load(run)
        if [x["new_filename"] for x in r] != [x["new_filename"] for x in rows]:
            raise SystemExit(f"{run}: different image order")
        probs[name] = p
    report = {"models": {}, "pairs": []}

    fig_cal, ax_cal = plt.subplots(figsize=(4.5, 4.2))
    ax_cal.plot([0, 1], [0, 1], "k--", lw=0.8)
    for name, p in probs.items():
        pred = p.argmax(1)
        e, curve = ece(p, y)
        report["models"][name] = {"ece": e, "accuracy": float((pred == y).mean()),
                                  "errors": int((pred != y).sum())}
        ax_cal.plot([c[0] for c in curve], [c[1] for c in curve], marker="o", ms=3, label=f"{name} (ECE {e:.3f})")

        # Most confident mistakes for each confusion type.
        panels = []
        for true, wrong in PAIRS:
            m = pred != y
            if true is not None:
                m &= y == true
            if wrong is not None:
                m &= pred == wrong
            idx = np.where(m)[0]
            idx = idx[np.argsort(-p[idx, pred[idx]])][: args.per_type]
            label = f"{SHORT[true] if true is not None else 'other'} → {SHORT[wrong] if wrong is not None else 'other'}"
            panels.append((label, idx))
        n_cols = args.per_type
        fig, axes = plt.subplots(len(panels), n_cols, figsize=(2.1 * n_cols, 2.25 * len(panels)))
        for row_i, (label, idx) in enumerate(panels):
            for col in range(n_cols):
                ax = axes[row_i, col]
                ax.set_xticks([])
                ax.set_yticks([])
                if col == 0:
                    ax.set_ylabel(label, fontsize=8)
                if col >= len(idx):
                    for side in ax.spines.values():
                        side.set_visible(False)
                    if col == 0:
                        ax.text(0.5, 0.5, "no errors", ha="center", va="center", fontsize=8, transform=ax.transAxes)
                    continue
                i = idx[col]
                with Image.open(image_path(args.data_root, rows[i])) as im:
                    ax.imshow(im.convert("L"), cmap="gray")
                ax.set_title(f"{rows[i]['new_filename']}\ntrue {SHORT[y[i]]}, p({SHORT[pred[i]]})={p[i, pred[i]]:.2f}",
                             fontsize=6)
        fig.suptitle(f"Most confident OOF errors: {name}", fontsize=10)
        fig.tight_layout()
        fig.savefig(args.output / f"fig_errors_{name.replace(' ', '_').replace('/', '-')}.png", dpi=150)
        plt.close(fig)
    ax_cal.set_xlabel("confidence")
    ax_cal.set_ylabel("accuracy")
    ax_cal.legend(fontsize=7)
    ax_cal.set_title("Reliability of OOF probabilities", fontsize=9)
    fig_cal.tight_layout()
    fig_cal.savefig(args.output / "fig_calibration.png", dpi=200)
    plt.close(fig_cal)

    names = list(probs)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ca, cb = probs[names[i]].argmax(1) == y, probs[names[j]].argmax(1) == y
            b, c, pval = mcnemar(ca, cb)
            report["pairs"].append({"a": names[i], "b": names[j], "only_a_correct": b, "only_b_correct": c,
                                    "both_wrong": int(np.sum(~ca & ~cb)), "mcnemar_p": pval,
                                    "error_jaccard": float(np.sum(~ca & ~cb) / max(1, np.sum(~ca | ~cb)))})
    (args.output / "errors.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
