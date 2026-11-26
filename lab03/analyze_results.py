"""Report tables and figures from completed K-fold runs (all comparisons use OOF predictions).

Outputs (default ../report_work/results/):
  runs.csv / runs.md            every completed run: OOF macro-F1, per-class F1, free ablations
  ablations.md                  single-factor ablations vs the ResNet18 reference, paired bootstrap 95% CI
  ensemble.md                   honest (cross-fitted) greedy ensemble selection and post-processing
  fig_*.png                     forest plot, per-class heatmap, confusion matrices, learning curves, ...
  summary.json                  machine-readable numbers quoted in the report

    python analyze_results.py --runs-dirs results/cv results/cv_gpu
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from data import CLASSES  # noqa: E402
from ensemble import assign, tune_bias  # noqa: E402
from metrics import classification_metrics  # noqa: E402

BASE = Path(__file__).resolve().parent
SHORT = ["normal", "bacteria", "virus", "COVID"]
GROUPS = {
    "RQ2 Preprocessing": ["abl-crop", "abl-pad", "abl-he", "abl-clahe", "abl-res224", "abl-res384", "abl-res512",
                          "abl-he-res512"],
    "RQ3 Augmentation": ["abl-noaug", "abl-noflip", "abl-strongaug"],
    "RQ4 Imbalance and loss": ["abl-ce", "abl-wce", "abl-ls", "abl-cw1", "abl-focal", "abl-sampler"],
    "RQ5 Training": ["abl-scratch", "abl-e6", "abl-e24", "abl-lr1e-4", "abl-lr5e-4"],
    "RQ1 Seed variance": ["abl-base-s1", "abl-base-s2", "abl-base-s3", "abl-base-s7", "abl-base-s2026"],
}
BACKBONES = ["abl-base", "abl-res384", "abl-he-res512", "cnn-r50-384", "cnn-dn121-384", "cnn-cnxs-512", "cnn-effv2s-512",
             "raddino518-frozen-lr", "vit-dinov2-518", "vit-raddino-518", "vit-raddino-518-s7"]
# ViT design comparisons, each against the RAD-DINO 518 px fine-tune (vit-raddino-518).
VIT_DESIGN = ["vit-raddino-518-s7", "vit-raddino-518-nolld", "vit-dinov2-518", "vit-raddino-224", "raddino-ft224-e10",
              "raddino518-frozen-lr", "raddino224-frozen-lr", "raddino518he-frozen-lr"]
# RAD-DINO 2x2: (row, column) -> run
TWO_BY_TWO = {("frozen + logistic regression", 224): "raddino224-frozen-lr", ("frozen + logistic regression", 518): "raddino518-frozen-lr",
              ("fine-tuned (same recipe)", 224): "vit-raddino-224", ("fine-tuned (same recipe)", 518): "vit-raddino-518"}
# One-factor sweeps of the ResNet18 reference: (title, x label, [(x, run)])
SWEEPS = [("Learning rate (backbone)", "peak LR", [(1e-4, "abl-lr1e-4"), (2e-4, "abl-base"), (5e-4, "abl-lr5e-4")]),
          ("Training length", "epochs", [(6, "abl-e6"), (12, "abl-base"), (24, "abl-e24")]),
          ("Class-weight exponent", "power p (weight ∝ n^-p)", [(0, "abl-ls"), (0.5, "abl-base"), (1, "abl-cw1")]),
          ("Input resolution", "pixels", [(224, "abl-res224"), (256, "abl-base"), (384, "abl-res384"), (512, "abl-res512")])]
DESCRIPTION = {
    "abl-base": "ResNet18 reference (256 px, aug, weighted CE + LS, EMA, TTA)",
    "abl-crop": "resize + centre crop instead of stretch", "abl-pad": "letterbox padding instead of stretch",
    "abl-he": "global histogram equalization", "abl-clahe": "CLAHE (clip 2, 8x8 tiles)",
    "abl-res224": "224 px", "abl-res384": "384 px", "abl-res512": "512 px",
    "abl-noaug": "no augmentation (and no TTA)", "abl-noflip": "no horizontal flip (and no TTA)",
    "abl-strongaug": "stronger geometry/intensity + random erasing",
    "abl-ce": "plain cross entropy", "abl-wce": "class weights only (no LS)", "abl-ls": "label smoothing only",
    "abl-focal": "focal loss (gamma 2) + class weights", "abl-sampler": "class-balanced sampler (power 0.5)",
    "abl-scratch": "random initialisation (no ImageNet)", "abl-e24": "24 epochs", "abl-e6": "6 epochs",
    "abl-lr1e-4": "backbone LR 1e-4", "abl-lr5e-4": "backbone LR 5e-4",
    "abl-cw1": "class weights ∝ 1/n (full inverse frequency) + LS",
    "abl-base-s7": "reference, seed 7", "abl-base-s2026": "reference, seed 2026",
    "abl-base-s1": "reference, seed 1", "abl-base-s2": "reference, seed 2", "abl-base-s3": "reference, seed 3",
    "r18a1-384-e12": "ResNet18 384 px (Apple GPU)", "cnn-r50-384": "ResNet50 384 px",
    "cnn-dn121-384": "DenseNet121 384 px", "cnn-cnxs-512": "ConvNeXt-Small (IN-12k) 512 px",
    "cnn-effv2s-512": "EfficientNetV2-S (IN-21k) 512 px",
    "raddino518-frozen-lr": "RAD-DINO frozen features (518 px) + logistic regression (nested C)",
    "raddino224-frozen-lr": "RAD-DINO frozen features (224 px) + logistic regression (nested C)",
    "raddino518he-frozen-lr": "RAD-DINO frozen features (518 px, histogram-equalized input) + LR (nested C)",
    "vit-raddino-224": "RAD-DINO fine-tuned 224 px (same recipe as 518 px)",
    "abl-he-res512": "histogram equalization + 512 px (two best single changes combined)",
    "raddino-ft224-e10": "RAD-DINO fine-tuned 224 px, 10 epochs (Apple GPU, fp32)",
    "vit-dinov2-518": "DINOv2 ViT-B/14 (natural images) fine-tuned 518 px",
    "vit-raddino-518": "RAD-DINO ViT-B/14 (chest X-ray) fine-tuned 518 px",
    "vit-raddino-518-s7": "RAD-DINO fine-tuned 518 px, seed 7",
    "vit-raddino-518-nolld": "RAD-DINO 518 px without layer-wise LR decay (uniform LR)",
}


def fast_macro_f1(y, p, idx=None):
    if idx is not None:
        y, p = y[idx], p[idx]
    cm = np.bincount(y * 4 + p, minlength=16).reshape(4, 4)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    return float(np.mean(np.divide(2 * tp, denom, out=np.zeros(4), where=denom > 0)))


def f1_without_covid(y, p, idx=None):
    """Macro-F1 over normal/bacteria/virus only (COVID-19 errors still count as errors of those classes)."""
    if idx is not None:
        y, p = y[idx], p[idx]
    cm = np.bincount(y * 4 + p, minlength=16).reshape(4, 4)
    tp = np.diag(cm)[:3]
    denom = (cm.sum(0) + cm.sum(1))[:3]
    return float(np.mean(np.divide(2 * tp, denom, out=np.zeros(3), where=denom > 0)))


def bootstrap_delta(y, pred_a, pred_b, n=2000, seed=0, metric=None):
    """Paired bootstrap over images: metric(a) - metric(b) (default macro-F1), mean and 95% interval."""
    metric = metric or fast_macro_f1
    rng = np.random.default_rng(seed)
    deltas = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(y), len(y))
        deltas[i] = metric(y, pred_a, idx) - metric(y, pred_b, idx)
    return float(np.mean(deltas)), float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def load_runs(dirs):
    runs, reference = {}, None
    for directory in dirs:
        device = "gpu" if directory.name.endswith("_gpu") else "mac"
        for status in sorted(directory.glob("*/status.json")):
            run = status.parent
            if json.loads(status.read_text()).get("status") != "complete" or not (run / "oof.npy").exists():
                continue
            oof = np.load(run / "oof.npy")
            if np.isnan(oof).any():
                continue
            with (run / "folds.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            names = [r["new_filename"] for r in rows]
            if reference is None:
                reference = (names, np.array([CLASSES.index(r["label"]) for r in rows]),
                             np.array([int(r["fold"]) for r in rows]))
            elif names != reference[0]:
                raise ValueError(f"{run}: different image order")
            entry = {"name": run.name, "device": device, "dir": run, "oof": oof}
            for variant in ("best", "notta", "raw"):
                path = run / f"oof_{variant}.npy"
                entry[variant] = np.load(path) if path.exists() else None
            config = run / "config.json"
            entry["config"] = json.loads(config.read_text()) if config.exists() else {}
            history = run / "history.csv"
            entry["history"] = list(csv.DictReader(history.open())) if history.exists() else []
            key = run.name if run.name not in runs else f"{run.name}@{device}"
            runs[key] = entry
    if reference is None:
        raise SystemExit("No completed runs found")
    return runs, reference[1], reference[2]


def run_row(key, entry, y, folds):
    pred = entry["oof"].argmax(1)
    m = classification_metrics(y, pred)
    per_fold = [fast_macro_f1(y[folds == f], pred[folds == f]) for f in np.unique(folds)]
    row = {"run": key, "device": entry["device"], "description": DESCRIPTION.get(entry["name"], ""),
           "oof_macro_f1": m["macro_f1"], "fold_std": float(np.std(per_fold, ddof=1)),
           "accuracy": m["accuracy"], **{f"f1_{s}": m["per_class"][c]["f1"] for s, c in zip(SHORT, CLASSES)}}
    for variant, label in (("notta", "delta_tta"), ("raw", "delta_ema"), ("best", "best_epoch_optimism")):
        if entry[variant] is not None and not np.allclose(entry[variant], entry["oof"]):
            other = fast_macro_f1(y, entry[variant].argmax(1))
            row[label] = (m["macro_f1"] - other) if variant != "best" else (other - m["macro_f1"])
        else:
            row[label] = None
    return row


def fmt(value, digits=4, signed=False):
    if value is None:
        return "—"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def ensemble_probs(runs, keys):
    return np.mean([runs[k]["oof"] for k in keys], axis=0)


def postprocess_scores(probs, y, folds):
    logp = np.log(np.clip(probs, 1e-7, 1))
    none = fast_macro_f1(y, logp.argmax(1))
    crossfit = np.empty(len(y), dtype=int)
    assigned = np.empty(len(y), dtype=int)
    for f in np.unique(folds):
        bias, _ = tune_bias(logp[folds != f], y[folds != f])
        crossfit[folds == f] = (logp[folds == f] + bias).argmax(1)
        assigned[folds == f] = assign(logp[folds == f], np.bincount(y[folds == f], minlength=4))
    return {"argmax": none, "bias_crossfit": fast_macro_f1(y, crossfit), "prior_assign": fast_macro_f1(y, assigned)}, assigned


def system_score(probs, y, folds, mask, objective):
    """macro-F1 on the masked images; 'assign' applies prior-matched assignment fold by fold."""
    logp = np.log(np.clip(probs, 1e-7, 1))
    if objective == "argmax":
        return fast_macro_f1(y[mask], logp[mask].argmax(1))
    pred = np.empty(len(y), dtype=int)
    for f in np.unique(folds[mask]):
        m = mask & (folds == f)
        pred[m] = assign(logp[m], np.bincount(y[m], minlength=4))
    return fast_macro_f1(y[mask], pred[mask])


def greedy_select(runs, candidates, y, mask, folds=None, objective="argmax", max_models=6):
    """Forward selection (with replacement) maximising the system's macro-F1 on the masked images."""
    chosen, best = [], -1.0
    for _ in range(max_models):
        trial_scores = {}
        for k in candidates:
            probs = ensemble_probs(runs, chosen + [k])
            trial_scores[k] = system_score(probs, y, folds, mask, objective)
        k_best = max(trial_scores, key=trial_scores.get)
        if trial_scores[k_best] <= best + 1e-6:
            break
        chosen.append(k_best)
        best = trial_scores[k_best]
    return chosen, best


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dirs", type=Path, nargs="+", default=[BASE / "results" / "cv", BASE / "results" / "cv_gpu"])
    parser.add_argument("--output", type=Path, default=BASE.parent / "report_work" / "results")
    parser.add_argument("--objective", choices=["assign", "argmax"], default="assign",
                        help="Ensemble selection target: prior-matched assignment (final system) or plain argmax")
    parser.add_argument("--features", type=Path, default=BASE.parent / "_env" / "features" / "raddino_518.npz")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    runs, y, folds = load_runs([d for d in args.runs_dirs if d.is_dir()])
    summary = {"n_images": int(len(y)), "class_counts": np.bincount(y, minlength=4).tolist(), "runs": {}}

    # ---------------------------------------------------------------- all runs
    rows = [run_row(k, e, y, folds) for k, e in runs.items() if not k.startswith("smoke")]
    rows.sort(key=lambda r: r["oof_macro_f1"], reverse=True)
    with (out / "runs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| run | device | macro-F1 | fold SD | acc | normal | bacteria | virus | COVID | ΔTTA | ΔEMA | best-epoch optimism |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['run']} | {r['device']} | **{fmt(r['oof_macro_f1'])}** | {fmt(r['fold_std'], 3)} | {fmt(r['accuracy'])} | "
                     f"{fmt(r['f1_normal'], 3)} | {fmt(r['f1_bacteria'], 3)} | {fmt(r['f1_virus'], 3)} | {fmt(r['f1_COVID'], 3)} | "
                     f"{fmt(r['delta_tta'], 4, True)} | {fmt(r['delta_ema'], 4, True)} | {fmt(r['best_epoch_optimism'], 4, True)} |")
    (out / "runs.md").write_text("\n".join(lines) + "\n")
    summary["runs"] = {r["run"]: r for r in rows}

    # ---------------------------------------------------------------- ablations vs reference
    def reference_for(key):
        device = runs[key]["device"]
        for cand in (f"abl-base@{device}", "abl-base"):
            if cand in runs and runs[cand]["device"] == device:
                return cand
        return "abl-base" if "abl-base" in runs else None

    seeds = [k for k in runs if runs[k]["name"] == "abl-base" or runs[k]["name"].startswith("abl-base-s")]
    seed_scores = [fast_macro_f1(y, runs[k]["oof"].argmax(1)) for k in seeds]
    seed_sd = float(np.std(seed_scores, ddof=1)) if len(seed_scores) >= 2 else None
    summary["seed_scores"] = dict(zip(seeds, seed_scores))
    summary["seed_sd"] = seed_sd
    ablation_lines = [f"Reference: abl-base (ResNet18, 256 px). Seed SD of the reference = {fmt(seed_sd)} "
                      f"over {len(seed_scores)} seeds. Δ = run − reference with paired bootstrap 95% CI (2,000 resamples). "
                      "3-class F1 = macro-F1 over normal/bacteria/virus (less noisy than the 46-image COVID-19 class). "
                      "COVID FN/FP = missed COVID-19 images / non-COVID images predicted as COVID-19.", ""]
    if "abl-base" in runs:
        pr = runs["abl-base"]["oof"].argmax(1)
        mr = classification_metrics(y, pr)
        ablation_lines += [f"abl-base: macro-F1 {mr['macro_f1']:.4f}, 3-class F1 {f1_without_covid(y, pr):.4f}, "
                           f"COVID FN/FP {int(((y == 3) & (pr != 3)).sum())}/{int(((y != 3) & (pr == 3)).sum())}.", ""]
    forest = []
    for group, names in GROUPS.items():
        ablation_lines += [f"### {group}", "",
                           "| run | change | macro-F1 | Δ vs ref [95% CI] | 3-class F1 (no COVID) | Δ 3-class [95% CI] | "
                           "normal | bacteria | virus | COVID | COVID FN/FP |",
                           "|---|---|---|---|---|---|---|---|---|---|---|"]
        for name in names:
            for key in [k for k in runs if runs[k]["name"] == name]:
                ref = reference_for(key)
                if ref is None:
                    continue
                pa, pb = runs[key]["oof"].argmax(1), runs[ref]["oof"].argmax(1)
                mean, lo, hi = bootstrap_delta(y, pa, pb)
                mean3, lo3, hi3 = bootstrap_delta(y, pa, pb, metric=f1_without_covid)
                m = classification_metrics(y, pa)
                fn, fp = int(((y == 3) & (pa != 3)).sum()), int(((y != 3) & (pa == 3)).sum())
                ablation_lines.append(
                    f"| {key} | {DESCRIPTION.get(name, '')} | {fmt(m['macro_f1'])} | {mean:+.4f} [{lo:+.4f}, {hi:+.4f}] | "
                    f"{f1_without_covid(y, pa):.4f} | {mean3:+.4f} [{lo3:+.4f}, {hi3:+.4f}] | "
                    + " | ".join(f"{m['per_class'][c]['f1']:.3f}" for c in CLASSES) + f" | {fn}/{fp} |")
                forest.append((group, key, mean, lo, hi))
                summary.setdefault("ablations", {})[key] = {"reference": ref, "delta": mean, "ci": [lo, hi],
                                                             "macro_f1": m["macro_f1"], "f1_3class": f1_without_covid(y, pa),
                                                             "delta_3class": mean3, "ci_3class": [lo3, hi3],
                                                             "covid_fn": fn, "covid_fp": fp}
        ablation_lines.append("")
    (out / "ablations.md").write_text("\n".join(ablation_lines) + "\n")

    if forest:
        fig, ax = plt.subplots(figsize=(8, 0.38 * len(forest) + 1.2))
        colors = {g: c for g, c in zip(GROUPS, ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#7f7f7f"])}
        for i, (group, key, mean, lo, hi) in enumerate(reversed(forest)):
            ax.errorbar(mean, i, xerr=[[mean - lo], [hi - mean]], fmt="o", color=colors[group], capsize=3)
        ax.set_yticks(range(len(forest)))
        ax.set_yticklabels([f"{DESCRIPTION.get(runs[k]['name'], k)}" for _, k, *_ in reversed(forest)], fontsize=8)
        ax.axvline(0, color="black", lw=0.8)
        if seed_sd:
            ax.axvspan(-2 * seed_sd, 2 * seed_sd, color="grey", alpha=0.15, label="±2 seed SD")
            ax.legend(loc="lower right", fontsize=8)
        ax.set_xlabel("Δ OOF macro-F1 vs ResNet18 reference (95% bootstrap CI)")
        handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=g) for g, c in colors.items()]
        fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=7, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(out / "fig_ablation_forest.png", dpi=200)
        plt.close(fig)

    # ---------------------------------------------------------------- backbones and ViT design
    def compare_table(names, reference, title):
        lines = [title, "", f"| run | model | macro-F1 | fold SD | Δ vs {reference} [95% CI] | prior-matched | normal | bacteria | virus | COVID |",
                 "|---|---|---|---|---|---|---|---|---|---|"]
        for name in names:
            if name not in runs:
                continue
            pa = runs[name]["oof"].argmax(1)
            m = classification_metrics(y, pa)
            per_fold = [fast_macro_f1(y[folds == f], pa[folds == f]) for f in np.unique(folds)]
            pp, _ = postprocess_scores(runs[name]["oof"], y, folds)
            if reference in runs and name != reference:
                mean, lo, hi = bootstrap_delta(y, pa, runs[reference]["oof"].argmax(1))
                delta = f"{mean:+.4f} [{lo:+.4f}, {hi:+.4f}]"
                summary.setdefault("comparisons", {})[f"{name} vs {reference}"] = {"delta": mean, "ci": [lo, hi]}
            else:
                delta = "—"
            lines.append(f"| {name} | {DESCRIPTION.get(name, '')} | **{m['macro_f1']:.4f}** | {np.std(per_fold, ddof=1):.3f} | {delta} | "
                         f"{pp['prior_assign']:.4f} | " + " | ".join(f"{m['per_class'][c]['f1']:.3f}" for c in CLASSES) + " |")
        return lines + [""]

    (out / "backbones.md").write_text("\n".join(compare_table(
        BACKBONES, "abl-base", "### RQ6 Backbones and pretraining (Δ vs the ResNet18 reference, paired bootstrap)")) + "\n")
    (out / "vit_design.md").write_text("\n".join(compare_table(
        ["vit-raddino-518"] + VIT_DESIGN, "vit-raddino-518",
        "### RQ6 ViT design choices (Δ vs RAD-DINO fine-tuned at 518 px)")) + "\n")

    cells = {k: v for k, v in TWO_BY_TWO.items() if v in runs}
    if cells:
        lines = ["### RAD-DINO: frozen vs fine-tuned, 224 vs 518 px (OOF macro-F1 / 3-class F1 without COVID-19)", "",
                 "| | 224 px | 518 px |", "|---|---|---|"]
        for row in dict.fromkeys(r for r, _ in TWO_BY_TWO):
            vals = []
            for col in (224, 518):
                key = TWO_BY_TWO[(row, col)]
                if key in runs:
                    pr = runs[key]["oof"].argmax(1)
                    vals.append(f"{fast_macro_f1(y, pr):.4f} / {f1_without_covid(y, pr):.4f} (`{key}`)")
                else:
                    vals.append("pending")
            lines.append(f"| {row} | {vals[0]} | {vals[1]} |")
        (out / "raddino_2x2.md").write_text("\n".join(lines) + "\n")

    # Same configuration on two machines (Apple GPU fp32 vs CUDA bf16): hardware/precision reproducibility.
    if "r18a1-384-e12" in runs and "abl-res384" in runs:
        pa, pb = runs["r18a1-384-e12"]["oof"].argmax(1), runs["abl-res384"]["oof"].argmax(1)
        mean, lo, hi = bootstrap_delta(y, pa, pb)
        summary["hardware_reproducibility"] = {
            "mac_mps_fp32": fast_macro_f1(y, pa), "cuda_bf16": fast_macro_f1(y, pb), "delta": mean, "ci": [lo, hi],
            "prediction_agreement": float((pa == pb).mean())}

    # One-factor sweeps with the seed band of the reference.
    sweeps = [(t, xl, [(x, k) for x, k in pts if k in runs]) for t, xl, pts in SWEEPS]
    sweeps = [sw for sw in sweeps if len(sw[2]) >= 2]
    if sweeps:
        fig, axes = plt.subplots(1, len(sweeps), figsize=(3.3 * len(sweeps), 3.1), squeeze=False)
        for ax, (title, xlabel, pts) in zip(axes[0], sweeps):
            xs = [x for x, _ in pts]
            ys = [fast_macro_f1(y, runs[k]["oof"].argmax(1)) for _, k in pts]
            ax.plot(range(len(xs)), ys, marker="o")
            ax.set_xticks(range(len(xs)))
            ax.set_xticklabels([f"{x:g}" for x in xs])
            if seed_sd and "abl-base" in runs:
                ref = fast_macro_f1(y, runs["abl-base"]["oof"].argmax(1))
                ax.axhspan(ref - 2 * seed_sd, ref + 2 * seed_sd, color="grey", alpha=0.15)
            ax.set_title(title, fontsize=9)
            ax.set_xlabel(xlabel, fontsize=8)
            ax.grid(alpha=0.3)
        axes[0][0].set_ylabel("OOF macro-F1")
        fig.suptitle("ResNet18 one-factor sweeps (grey: reference ± 2 seed SD)", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "fig_sensitivity.png", dpi=200)
        plt.close(fig)

    # ---------------------------------------------------------------- per-class heatmap
    keys = [r["run"] for r in rows]
    matrix = np.array([[r[f"f1_{s}"] for s in SHORT] + [r["oof_macro_f1"]] for r in rows])
    fig, ax = plt.subplots(figsize=(6.5, 0.32 * len(keys) + 1.2))
    im = ax.imshow(matrix, cmap="viridis", aspect="auto", vmin=max(0.4, matrix.min()), vmax=1.0)
    ax.set_xticks(range(5))
    ax.set_xticklabels(SHORT + ["macro"], fontsize=8)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels(keys, fontsize=7)
    for i in range(len(keys)):
        for j in range(5):
            ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center", fontsize=6,
                    color="white" if matrix[i, j] < 0.8 else "black")
    fig.colorbar(im, ax=ax, fraction=0.04)
    ax.set_title("OOF F1 per class (rows sorted by macro-F1)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_per_class_heatmap.png", dpi=200)
    plt.close(fig)

    # ---------------------------------------------------------------- learning curves
    curve_keys = [k for k in ("abl-base", "abl-noaug", "abl-scratch", "abl-ce", "cnn-cnxs-512", "vit-raddino-518",
                              "vit-dinov2-518", "raddino-ft224-e10") if k in runs and runs[k]["history"]]
    if curve_keys:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for k in curve_keys:
            hist = runs[k]["history"]
            epochs = sorted({int(h["epoch"]) for h in hist})
            mean = [np.mean([float(h["val_macro_f1"]) for h in hist if int(h["epoch"]) == e]) for e in epochs]
            ax.plot(epochs, mean, marker=".", label=DESCRIPTION.get(k, k)[:45])
        ax.set_xlabel("epoch")
        ax.set_ylabel("held-out fold macro-F1 (mean of 5 folds)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "fig_learning_curves.png", dpi=200)
        plt.close(fig)

    # ---------------------------------------------------------------- resolution curve
    res_points = [(224, "abl-res224"), (256, "abl-base"), (384, "abl-res384"), (512, "abl-res512")]
    pts = [(r, fast_macro_f1(y, runs[k]["oof"].argmax(1))) for r, k in res_points if k in runs]
    vit_pts = [(r, fast_macro_f1(y, runs[k]["oof"].argmax(1))) for r, k in ((224, "raddino-ft224-e10"), (518, "vit-raddino-518")) if k in runs]
    if len(pts) >= 2:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.plot(*zip(*pts), marker="o", label="ResNet18")
        if vit_pts:
            ax.plot(*zip(*vit_pts), marker="s", label="RAD-DINO fine-tuned")
        ax.set_xlabel("input resolution (px)")
        ax.set_ylabel("OOF macro-F1")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "fig_resolution.png", dpi=200)
        plt.close(fig)

    # ---------------------------------------------------------------- ensembles and post-processing
    candidates = [k for k in runs if not runs[k]["name"].startswith(("abl-", "smoke"))]
    ens_lines = []
    if candidates:
        # Honest estimate: choose members on four folds, score the fifth, repeat.
        honest = np.empty(len(y), dtype=int)
        honest_assign = np.empty(len(y), dtype=int)
        per_fold_choice = {}
        for f in np.unique(folds):
            chosen, _ = greedy_select(runs, candidates, y, folds != f, folds, args.objective)
            per_fold_choice[int(f)] = chosen
            probs = ensemble_probs(runs, chosen)
            logp = np.log(np.clip(probs[folds == f], 1e-7, 1))
            honest[folds == f] = logp.argmax(1)
            honest_assign[folds == f] = assign(logp, np.bincount(y[folds == f], minlength=4))
        final_members, insample = greedy_select(runs, candidates, y, np.ones(len(y), bool), folds, args.objective)
        final_probs = ensemble_probs(runs, final_members)
        scores, assigned = postprocess_scores(final_probs, y, folds)
        best_single = max(candidates, key=lambda k: fast_macro_f1(y, runs[k]["oof"].argmax(1)))
        single_scores, single_assigned = postprocess_scores(runs[best_single]["oof"], y, folds)
        summary["ensemble"] = {"members": final_members, "in_sample_selection_macro_f1": insample,
                               "honest_crossfit_selection_macro_f1": fast_macro_f1(y, honest),
                               "honest_crossfit_selection_assign_macro_f1": fast_macro_f1(y, honest_assign),
                               "per_fold_members": per_fold_choice, "postprocess": scores,
                               "best_single": best_single, "best_single_postprocess": single_scores}
        ens_lines = [
            f"Candidates: {', '.join(candidates)}. Selection objective: {args.objective}.", "",
            "| system | argmax | cross-fit bias | prior-matched assignment |", "|---|---|---|---|",
            f"| best single model ({best_single}) | {fmt(single_scores['argmax'])} | {fmt(single_scores['bias_crossfit'])} | {fmt(single_scores['prior_assign'])} |",
            f"| greedy ensemble {final_members} (selected on all folds, optimistic) | {fmt(scores['argmax'])} | {fmt(scores['bias_crossfit'])} | {fmt(scores['prior_assign'])} |",
            f"| greedy ensemble, members chosen without the scored fold (honest) | {fmt(fast_macro_f1(y, honest))} | — | {fmt(fast_macro_f1(y, honest_assign))} |",
            "", "Per-fold choices (honest estimate): " + json.dumps(per_fold_choice)]
        (out / "ensemble.md").write_text("\n".join(ens_lines) + "\n")

        # Confusion matrices: reference CNN, best single model, final system.
        panels = [(k, runs[k]["oof"].argmax(1)) for k in ("abl-base",) if k in runs]
        panels += [(f"best single: {best_single}", runs[best_single]["oof"].argmax(1)),
                   ("final ensemble + prior-matched", assigned)]
        fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.8))
        for ax, (title, pred) in zip(np.atleast_1d(axes), panels):
            cm = classification_metrics(y, pred)["confusion_matrix"]
            cm = np.array(cm)
            norm = cm / cm.sum(1, keepdims=True)
            ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
            for i in range(4):
                for j in range(4):
                    ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if norm[i, j] > 0.6 else "black")
            ax.set_xticks(range(4))
            ax.set_xticklabels(SHORT, fontsize=7)
            ax.set_yticks(range(4))
            ax.set_yticklabels(SHORT, fontsize=7)
            ax.set_xlabel("predicted")
            ax.set_ylabel("true")
            ax.set_title(f"{title}\nmacro-F1 {fast_macro_f1(y, pred):.4f}", fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "fig_confusion.png", dpi=200)
        plt.close(fig)

    # ---------------------------------------------------------------- t-SNE of frozen RAD-DINO features
    if args.features.exists() and not (out / "fig_tsne_raddino.png").exists():
        from sklearn.manifold import TSNE
        from sklearn.preprocessing import StandardScaler
        feats = np.load(args.features)
        emb = TSNE(n_components=2, perplexity=40, init="pca", random_state=0).fit_transform(
            StandardScaler().fit_transform(feats["pool"]))
        labels = feats["pool_labels"]
        fig, ax = plt.subplots(figsize=(5.5, 5))
        for c, color in zip(range(4), ["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"]):
            m = labels == c
            ax.scatter(emb[m, 0], emb[m, 1], s=4 if c < 3 else 18, alpha=0.6 if c < 3 else 1, color=color,
                       label=f"{SHORT[c]} ({m.sum()})")
        ax.legend(fontsize=8, markerscale=2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("t-SNE of frozen RAD-DINO features (train+val)", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "fig_tsne_raddino.png", dpi=200)
        plt.close(fig)

    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=lambda o: o if not isinstance(o, np.generic) else o.item()))
    print((out / "runs.md").read_text())
    if ens_lines:
        print("\n".join(ens_lines))
    print(f"Wrote tables and figures to {out}")


if __name__ == "__main__":
    main()
