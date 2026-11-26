"""Leakage and shortcut checks that need no training (all on existing OOF predictions and features).

    python shortcut_checks.py      # writes ../report_work/results/shortcut_checks.md, fig_near_duplicates.png

1. Near-duplicates across folds: the folds group exact duplicates only (SHA-256). Images of the same patient
   can still sit in different folds. Cosine similarity of frozen RAD-DINO features finds the closest image
   in another fold; OOF macro-F1 is re-computed without the images that have a near-duplicate elsewhere.
2. Aspect ratio: COVID-19 images are close to square, most others are wide. COVID errors per aspect-ratio bin.
3. A block of consecutive IDs (5270-5289) looks like adult chest X-rays (square, .jpg, large); their predictions.
4. The cross-split exact duplicates removed from the training set.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analyze_results import f1_without_covid, fast_macro_f1, load_runs  # noqa: E402
from data import CLASSES  # noqa: E402

BASE = Path(__file__).resolve().parent
OUT = BASE.parent / "report_work" / "results"
DATA = BASE.parent / "_env" / "data"
FEATURES = BASE.parent / "_env" / "features" / "raddino_518.npz"
MODELS = {"ResNet18-256 (reference)": "abl-base", "ResNet18-512": "abl-res512", "RAD-DINO frozen-518 + LR": "raddino518-frozen-lr",
          "RAD-DINO FT-518": "vit-raddino-518", "DINOv2 FT-518": "vit-dinov2-518", "ConvNeXt-S-512": "cnn-cnxs-512"}
SHORT = ["normal", "bacteria", "virus", "COVID"]


def likely_same_patient(rows, folds, labels, threshold=0.85, max_gap=2):
    """Pairs of images whose IDs differ by at most max_gap and whose frozen RAD-DINO features have cosine >= threshold.
    The renamed IDs keep the original patient order, so such pairs are most likely the same patient.
    Returns (pairs, pairs split across folds, boolean mask of images in a cross-fold pair)."""
    data = np.load(FEATURES)
    names = [r["new_filename"] for r in rows]
    if data["pool_names"].tolist() != names:
        raise SystemExit("feature order differs from folds.csv")
    f = data["pool"].astype(np.float32)
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    ids = [int(n.split(".")[0]) for n in names]
    pos = {v: i for i, v in enumerate(ids)}
    pairs = [(i, pos[v + g]) for i, v in enumerate(ids) for g in range(1, max_gap + 1)
             if v + g in pos and float(f[i] @ f[pos[v + g]]) >= threshold]
    cross = [(i, j) for i, j in pairs if folds[i] != folds[j]]
    mask = np.zeros(len(names), bool)
    for i, j in cross:
        mask[i] = mask[j] = True
    return pairs, cross, mask


def path_of(r):
    return DATA / ("train_images" if r["origin"] == "train" else "val_images") / r["new_filename"]


def main():
    runs, y, folds = load_runs([d for d in (BASE / "results" / "cv", BASE / "results" / "cv_gpu") if d.is_dir()])
    rows = list(csv.DictReader((runs["abl-base"]["dir"] / "folds.csv").open()))
    names = [r["new_filename"] for r in rows]
    models = {label: runs[k]["oof"].argmax(1) for label, k in MODELS.items() if k in runs}
    lines, report = ["### Leakage and shortcut checks (no training; OOF predictions of the listed models)", ""], {}

    # 1. near-duplicates across folds ------------------------------------------------------------
    data = np.load(FEATURES)
    if data["pool_names"].tolist() != names:
        raise SystemExit("feature order differs from folds.csv")
    f = data["pool"].astype(np.float32)
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    sim = f @ f.T
    np.fill_diagonal(sim, -1)
    other = folds[:, None] != folds[None, :]
    cross = np.where(other, sim, -1).max(1)
    partner = np.where(other, sim, -1).argmax(1)
    same = np.where(~other, sim, -1).max(1)
    qs = np.quantile(cross, [0.5, 0.9, 0.99, 0.999])
    lines += ["**Near-duplicates across folds** (cosine similarity of frozen RAD-DINO-518 features, CLS + mean patch token).",
              f"Closest image in another fold: median {qs[0]:.3f}, 90th pct {qs[1]:.3f}, 99th pct {qs[2]:.3f}, 99.9th pct {qs[3]:.3f}.", "",
              "| threshold | images with a cross-fold neighbour above it | same label as that neighbour | OOF macro-F1 without them (reference / RAD-DINO FT-518) |",
              "|---|---|---|---|"]
    report["near_duplicates"] = {"quantiles": qs.tolist(), "thresholds": {}}
    for t in (0.95, 0.97, 0.98, 0.99):
        m = cross >= t
        agree = float((y[m] == y[partner[m]]).mean()) if m.any() else float("nan")
        keep = ~m
        scores = [fast_macro_f1(y[keep], models[k][keep]) for k in ("ResNet18-256 (reference)", "RAD-DINO FT-518") if k in models]
        full = [fast_macro_f1(y, models[k]) for k in ("ResNet18-256 (reference)", "RAD-DINO FT-518") if k in models]
        lines.append(f"| {t:.2f} | {int(m.sum())} ({m.mean():.1%}) | {agree:.0%} | " +
                     " / ".join(f"{s:.4f} ({s - g:+.4f})" for s, g in zip(scores, full)) + " |")
        report["near_duplicates"]["thresholds"][t] = {"n": int(m.sum()), "same_label": agree, "scores_without": scores}
    lines += ["", "The most similar cross-fold pairs have consecutive IDs and look like the same patient "
              "(`fig_near_duplicates.png`), so a similarity threshold alone undercounts them. Proxy for the same patient: "
              "IDs at most 2 apart and cosine ≥ 0.85 (random pairs exceed 0.84 only above the 99.9th percentile).", "",
              "| cosine threshold | likely same-patient pairs (same label) | split across folds | images involved | " +
              " | ".join(f"{k}: OOF without them (Δ); acc on them vs rest" for k in ("ResNet18-256 (reference)", "RAD-DINO FT-518") if k in models) + " |",
              "|---|---|---|---|" + "---|" * sum(k in models for k in ("ResNet18-256 (reference)", "RAD-DINO FT-518"))]
    report["same_patient"] = {}
    for t in (0.85, 0.90):
        pairs_t, cross_t, leak = likely_same_patient(rows, folds, y, t)
        same_lab = np.mean([y[i] == y[j] for i, j in pairs_t]) if pairs_t else float("nan")
        cells = []
        for k in ("ResNet18-256 (reference)", "RAD-DINO FT-518"):
            if k not in models:
                continue
            p = models[k]
            s_keep = fast_macro_f1(y[~leak], p[~leak])
            cells.append(f"{s_keep:.4f} ({s_keep - fast_macro_f1(y, p):+.4f}); {np.mean(p[leak] == y[leak]):.3f} vs {np.mean(p[~leak] == y[~leak]):.3f}")
        lines.append(f"| {t:.2f} | {len(pairs_t)} ({same_lab:.0%}) | {len(cross_t)} | {int(leak.sum())} ({leak.mean():.1%}) | " + " | ".join(cells) + " |")
        report["same_patient"][t] = {"pairs": len(pairs_t), "cross": len(cross_t), "images": int(leak.sum()), "same_label": same_lab}

    # figure: the six most similar cross-fold pairs
    order = np.argsort(-cross)
    pairs, seen = [], set()
    for i in order:
        j = int(partner[i])
        if (j, i) in seen:
            continue
        seen.add((i, j))
        pairs.append((i, j))
        if len(pairs) == 6:
            break
    fig, axes = plt.subplots(2, 6, figsize=(12, 4.4))
    for c, (i, j) in enumerate(pairs):
        for r, k in enumerate((i, j)):
            with Image.open(path_of(rows[k])) as im:
                axes[r, c].imshow(im.convert("L"), cmap="gray")
            axes[r, c].set_title(f"{names[k]} ({SHORT[y[k]]}, fold {folds[k]})", fontsize=6)
            axes[r, c].axis("off")
        axes[0, c].text(0.5, -0.08, f"cos {cross[i]:.3f}", transform=axes[0, c].transAxes, ha="center", fontsize=7)
    fig.suptitle("Most similar image pairs in different folds (frozen RAD-DINO features)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig_near_duplicates.png", dpi=150)
    plt.close(fig)

    # 2. aspect ratio ------------------------------------------------------------------------------
    ar = []
    for r in rows:
        with Image.open(path_of(r)) as im:
            w, h = im.size
        ar.append(w / h)
    ar = np.array(ar)
    bins = [(0, 1.25, "near-square (w/h < 1.25)"), (1.25, 9, "wide (w/h ≥ 1.25)")]
    lines += ["", "**COVID-19 errors by aspect ratio.** FP rate = share of non-COVID images predicted COVID-19; recall = share of COVID-19 found.", "",
              "| model | " + " | ".join(f"{b[2]}: non-COVID n, FP (rate) | COVID n, recall" for b in bins) + " |",
              "|---|" + "---|---|" * len(bins)]
    report["aspect_ratio"] = {}
    for label, p in models.items():
        cells = []
        for lo, hi, title in bins:
            m = (ar >= lo) & (ar < hi)
            neg, pos = m & (y != 3), m & (y == 3)
            fp = int((p[neg] == 3).sum())
            rec = float((p[pos] == 3).mean()) if pos.any() else float("nan")
            cells.append(f"{int(neg.sum())}, {fp} ({fp / max(1, neg.sum()):.2%}) | {int(pos.sum())}, {rec:.2f}")
            report["aspect_ratio"].setdefault(label, {})[title] = {"fp": fp, "neg": int(neg.sum()), "recall": rec, "pos": int(pos.sum())}
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    # 3. the adult-looking ID block ---------------------------------------------------------------
    block = [i for i, n in enumerate(names) if n.split(".")[0].isdigit() and 5270 <= int(n.split(".")[0]) <= 5289]
    lines += ["", f"**Consecutive IDs 5270–5289** ({len(block)} images in train+val; they look like adult chest X-rays, "
              f"median aspect ratio {np.median(ar[block]):.2f} vs {np.median(ar[y != 3]):.2f} for all non-COVID images).", "",
              "| image | label | " + " | ".join(models) + " |", "|---|---|" + "---|" * len(models)]
    for i in sorted(block, key=lambda i: names[i]):
        lines.append(f"| {names[i]} | {SHORT[y[i]]} | " + " | ".join(
            ("**COVID**" if p[i] == 3 and y[i] != 3 else SHORT[p[i]]) for p in models.values()) + " |")
    nonc = [i for i in block if y[i] != 3]
    lines.append(f"| non-COVID predicted COVID | | " + " | ".join(f"{int((p[nonc] == 3).sum())}/{len(nonc)}" for p in models.values()) + " |")
    report["adult_block"] = {label: int((p[nonc] == 3).sum()) for label, p in models.items()}
    allfp = {label: int(((p == 3) & (y != 3)).sum()) for label, p in models.items()}
    lines.append(f"| all non-COVID predicted COVID (whole pool) | | " + " | ".join(str(allfp[k]) for k in models) + " |")

    # 4. cross-split exact duplicates ----------------------------------------------------------------
    prep = DATA / "prepared" / "preparation.json"
    if prep.exists():
        info = json.loads(prep.read_text())
        excluded = info["excluded_training_images"]
        pairs = info["original"]["cross_split_duplicates"]
        kinds = {}
        for q in pairs:
            kinds[f"{q['first_split']}–{q['second_split']}"] = kinds.get(f"{q['first_split']}–{q['second_split']}", 0) + 1
        hashes = {e["sha256"] for e in excluded}
        by_class = ", ".join(f"{c} {sum(e['class'] == c for e in excluded)}" for c in CLASSES)
        groups = ", ".join(f"{k} {v}" for k, v in kinds.items())
        lines += ["", f"**Exact duplicates across the supplied splits** (SHA-256): {len(pairs)} duplicate groups ({groups}). "
                  f"The {len(excluded)} training images in {len(hashes)} groups that also occur in val or test were removed "
                  f"from training (by class: {by_class})."]
        report["exact_duplicates"] = {"groups": kinds, "excluded_training_images": len(excluded), "distinct_hashes": len(hashes)}
    (OUT / "shortcut_checks.md").write_text("\n".join(lines) + "\n")
    (OUT / "shortcut_checks.json").write_text(json.dumps(report, indent=2, default=float))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
