"""Report-grade tables built on the OOF predictions of every completed run.

    python report_tables.py            # after analyze_results.py; writes into ../report_work/results/

Outputs
  noise_budget.md      sources of variance and of selection bias, incl. re-scoring on the official val images
  table_ablations.md   ResNet18 single-factor ablations: exact changed factors, the right reference, a verdict
                       that combines the paired bootstrap SE with the seed SD, 3-class F1 and COVID errors
  table_models.md      backbones, pretraining and ViT design in one table with readable names
  table_ensemble.md    candidate pool, unselected average, honest greedy ensembles, paired CI, final system
  all_experiments.md   every experiment (incl. Phase 1 and the metadata baseline) for the Discussion appendix
  fig_confusion_final.png, final_system.json, ../project/submissions/LAB3_113511103_final_oof_system.csv
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analyze_results import (DESCRIPTION, GROUPS, bootstrap_delta, ensemble_probs, f1_without_covid,  # noqa: E402
                             fast_macro_f1, greedy_select, load_runs)
from ensemble import assign, spec_test_counts  # noqa: E402
from metrics import classification_metrics  # noqa: E402
from shortcut_checks import likely_same_patient  # noqa: E402

BASE = Path(__file__).resolve().parent
OUT = BASE.parent / "report_work" / "results"
SHORT = ["normal", "bacteria", "virus", "COVID"]
FACTORS = ["model", "image_size", "resize", "equalize", "epochs", "batch_size", "micro_batch", "lr", "head_lr_mult",
           "layer_decay", "weight_decay", "dropout", "drop_path", "ema", "label_smoothing", "class_weight_power",
           "focal_gamma", "sampler_power", "rotate", "scale", "translate", "hflip", "brightness", "contrast", "gamma",
           "erase", "tta", "pretrained", "seed"]
NAME = {  # readable names used in every report table
    "abl-base": "ResNet18-256 (reference)", "r18a1-384-e12": "ResNet18-384, Apple GPU re-run",
    "abl-res384": "ResNet18-384", "abl-res512": "ResNet18-512", "abl-he-res512": "ResNet18-512 + HE",
    "cnn-r50-384": "ResNet50-384", "cnn-dn121-384": "DenseNet121-384", "cnn-cnxs-512": "ConvNeXt-S-512",
    "cnn-effv2s-512": "EfficientNetV2-S-512",
    "raddino224-frozen-lr": "RAD-DINO frozen-224 + LR", "raddino518-frozen-lr": "RAD-DINO frozen-518 + LR",
    "raddino518he-frozen-lr": "RAD-DINO frozen-518 + LR, HE input", "dinov2-518-frozen-lr": "DINOv2 frozen-518 + LR",
    "raddino-ft224-e10": "RAD-DINO FT-224, 10 ep, Apple GPU", "vit-raddino-224": "RAD-DINO FT-224",
    "vit-raddino-518": "RAD-DINO FT-518", "vit-raddino-518-s7": "RAD-DINO FT-518, seed 7",
    "vit-raddino-518-nolld": "RAD-DINO FT-518, no layer decay", "vit-dinov2-518": "DINOv2 FT-518",
}
MODEL_ROWS = ["abl-base", "abl-res512", "cnn-r50-384", "cnn-dn121-384", "cnn-cnxs-512", "cnn-effv2s-512",
              "dinov2-518-frozen-lr", "raddino224-frozen-lr", "raddino518-frozen-lr", "vit-dinov2-518", "vit-raddino-224",
              "vit-raddino-518", "vit-raddino-518-s7", "vit-raddino-518-nolld", "raddino518he-frozen-lr",
              "raddino-ft224-e10", "r18a1-384-e12"]
POOL = ["abl-base", "cnn-r50-384", "cnn-dn121-384", "cnn-cnxs-512", "cnn-effv2s-512", "raddino224-frozen-lr",
        "raddino518-frozen-lr", "dinov2-518-frozen-lr", "vit-raddino-224", "vit-raddino-518", "vit-raddino-518-s7",
        "vit-dinov2-518"]


def name(key):
    return NAME.get(key, DESCRIPTION.get(key, key))


def errors(y, pred):
    return int(((y == 3) & (pred != 3)).sum()), int(((y != 3) & (pred == 3)).sum())


def boot_sd(y, a, b, metric):
    rng = np.random.default_rng(0)
    d = [metric(y, a, i) - metric(y, b, i) for i in (rng.integers(0, len(y), len(y)) for _ in range(2000))]
    return float(np.std(d))


def changed(cfg, ref):
    out = []
    for k in FACTORS:
        a, b = ref.get(k), cfg.get(k)
        if k in ("resize", "equalize"):
            a, b = a or "stretch" if k == "resize" else a or "none", b or ("stretch" if k == "resize" else "none")
        if a != b and not (a in (None, 0, 0.0) and b in (None, 0, 0.0)):
            out.append(f"{k} {a}→{b}")
    return ", ".join(out) or "—"


def verdict(delta, se_boot, sd_seed):
    z = delta / np.sqrt(se_boot ** 2 + 2 * sd_seed ** 2)
    return ("better" if z > 0 else "worse") if abs(z) >= 2 else "within noise", float(z)


def main():
    runs, y, folds = load_runs([d for d in (BASE / "results" / "cv", BASE / "results" / "cv_gpu") if d.is_dir()])
    rows = list(csv.DictReader((runs["abl-base"]["dir"] / "folds.csv").open()))
    is_val = np.array([r["origin"] == "val" for r in rows])
    pred = {k: e["oof"].argmax(1) for k, e in runs.items()}
    summary = {}

    # ------------------------------------------------------------------ seeds and noise budget
    seeds = sorted(k for k in runs if k == "abl-base" or k.startswith("abl-base-s"))
    seed_macro = np.array([fast_macro_f1(y, pred[k]) for k in seeds])
    seed_3 = np.array([f1_without_covid(y, pred[k]) for k in seeds])
    sd_seed, sd_seed3 = float(np.std(seed_macro, ddof=1)), float(np.std(seed_3, ddof=1))
    summary["seeds"] = {"runs": seeds, "macro_f1": seed_macro.round(4).tolist(), "sd": sd_seed,
                        "f1_3class": seed_3.round(4).tolist(), "sd_3class": sd_seed3}

    lines = ["### Noise and selection-bias budget (OOF macro-F1 on 4,707 images unless stated)", "",
             "| source | size | how it was measured |", "|---|---|---|",
             f"| one COVID-19 image on the official val split (7 COVID) | 0.019 | COVID F1 1 → 12/13, divided by 4 classes |",
             f"| one COVID-19 image in the OOF pool (46 COVID) | 0.002–0.003 | one extra FN or FP at the reference's TP 41 / FP 10 / FN 5 |",
             f"| training seed (ResNet18 reference, n = {len(seeds)}) | SD {sd_seed:.4f} (range {seed_macro.min():.4f}–{seed_macro.max():.4f}); 3-class SD {sd_seed3:.4f} | seeds {', '.join(k.replace('abl-base-s', '') if k != 'abl-base' else '42' for k in seeds)} |"]
    if "r18a1-384-e12" in runs and "abl-res384" in runs:
        a, b = pred["r18a1-384-e12"], pred["abl-res384"]
        m, lo, hi = bootstrap_delta(y, a, b)
        lines.append(f"| same configuration re-run (384 px, Apple GPU fp32 vs CUDA bf16) | {m:+.4f} [{lo:+.4f}, {hi:+.4f}]; "
                     f"{(a == b).mean():.1%} identical predictions | paired bootstrap; source code of both runs compared, only numeric precision differs |")
        summary["rerun"] = {"delta": m, "ci": [lo, hi], "agreement": float((a == b).mean())}
    fold_sd = [np.std([fast_macro_f1(y[folds == f], pred[k][folds == f]) for f in range(5)], ddof=1) for k in seeds]
    lines.append(f"| fold-to-fold (same run, 5 folds of ~942 images) | SD {min(fold_sd):.3f}–{max(fold_sd):.3f} | per-fold macro-F1 of the seed runs |")
    half = [(hi - lo) / 2 for k in GROUPS["RQ2 Preprocessing"] if k in runs for _, lo, hi in [bootstrap_delta(y, pred[k], pred["abl-base"])]]
    if half:
        lines.append(f"| paired bootstrap 95% CI half-width of an ablation Δ | {min(half):.3f}–{max(half):.3f} | 2,000 resamples of images |")
    opt = [fast_macro_f1(y, e["best"].argmax(1)) - fast_macro_f1(y, pred[k]) for k, e in runs.items()
           if e.get("best") is not None and not np.allclose(e["best"], e["oof"])]
    lines.append(f"| bias: choosing each fold's best epoch on its own validation data | mean {np.mean(opt):+.4f} "
                 f"({min(opt):+.4f} to {max(opt):+.4f}, {sum(o > 0 for o in opt)}/{len(opt)} runs positive) | `oof_best` vs final epoch |")
    archive = BASE / "results" / "archive"
    for size in (518, 224):
        old, new = archive / f"raddino{size}-frozen-lr-oofC" / "oof.npy", f"raddino{size}-frozen-lr"
        if old.exists() and new in runs:
            d = fast_macro_f1(y, np.load(old).argmax(1)) - fast_macro_f1(y, pred[new])
            lines.append(f"| bias: choosing the probe's C on the same OOF (RAD-DINO frozen-{size}) | {d:+.4f} | OOF-selected C vs nested inner-CV C |")
    summary["best_epoch_optimism"] = {"mean": float(np.mean(opt)), "min": float(min(opt)), "max": float(max(opt)), "n": len(opt)}

    # Re-score every run on the 709 official validation images only (they are part of the OOF pool).
    val_scores = {k: fast_macro_f1(y[is_val], pred[k][is_val]) for k in runs}
    oof_scores = {k: fast_macro_f1(y, pred[k]) for k in runs}
    keys = sorted(runs)
    from scipy.stats import spearmanr
    rho = spearmanr([oof_scores[k] for k in keys], [val_scores[k] for k in keys]).correlation
    abl = [k for k in runs if k.startswith("abl-")]
    seed_val = np.array([val_scores[k] for k in seeds])
    lines += ["", f"Official-val re-scoring: macro-F1 of every run on the 709 official validation images (7 COVID-19), "
              f"taken from the same OOF predictions. Seed SD on val {np.std(seed_val, ddof=1):.4f} vs {sd_seed:.4f} on the "
              f"full pool; Spearman rank correlation between val and OOF scores over {len(keys)} runs = {rho:.2f}; "
              f"best ResNet18 ablation by val: {max(abl, key=val_scores.get)} ({max(val_scores[k] for k in abl):.4f}), "
              f"by OOF: {max(abl, key=oof_scores.get)} ({max(oof_scores[k] for k in abl):.4f}).", ""]
    summary["official_val_rescoring"] = {"spearman": float(rho), "seed_sd_val": float(np.std(seed_val, ddof=1)),
                                         "val": {k: round(v, 4) for k, v in val_scores.items()}}
    (OUT / "noise_budget.md").write_text("\n".join(lines) + "\n")

    # ------------------------------------------------------------------ ablation table
    ref_cfg = runs["abl-base"]["config"]
    base_notta = runs["abl-base"].get("notta")
    lines = [f"### ResNet18 single-factor ablations (reference: ResNet18-256, macro-F1 {oof_scores['abl-base']:.4f}, "
             f"3-class {f1_without_covid(y, pred['abl-base']):.4f}, COVID FN/FP {'/'.join(map(str, errors(y, pred['abl-base'])))})", "",
             f"Verdict: z = Δ / sqrt(SE_boot² + 2·SD_seed²) with SD_seed = {sd_seed:.4f} (macro) / {sd_seed3:.4f} (3-class) "
             f"from {len(seeds)} seeds; |z| ≥ 2 → better/worse, otherwise within noise. Runs without flip TTA are compared "
             "with the reference evaluated without TTA.", "",
             "| group | change | factors changed vs reference | macro-F1 | Δ [95% CI] | verdict (z) | 3-class F1 | Δ 3-class | verdict (z) | COVID FN/FP |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    table = {}
    for group, names in GROUPS.items():
        for k in names:
            if k not in runs:
                continue
            cfg = runs[k]["config"]
            ref_pred, ref_note = pred["abl-base"], ""
            if cfg.get("tta") is False and ref_cfg.get("tta") and base_notta is not None:
                ref_pred, ref_note = base_notta.argmax(1), " (vs reference without TTA)"
            d, lo, hi = bootstrap_delta(y, pred[k], ref_pred)
            d3, lo3, hi3 = bootstrap_delta(y, pred[k], ref_pred, metric=f1_without_covid)
            v, z = verdict(d, boot_sd(y, pred[k], ref_pred, fast_macro_f1), sd_seed)
            v3, z3 = verdict(d3, boot_sd(y, pred[k], ref_pred, f1_without_covid), sd_seed3)
            fn, fp = errors(y, pred[k])
            lines.append(f"| {group.split(' ', 1)[1]} | {DESCRIPTION.get(k, k)}{ref_note} | {changed(cfg, ref_cfg)} | {oof_scores[k]:.4f} | "
                         f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}] | {v} ({z:+.1f}) | {f1_without_covid(y, pred[k]):.4f} | "
                         f"{d3:+.4f} | {v3} ({z3:+.1f}) | {fn}/{fp} |")
            table[k] = {"delta": d, "ci": [lo, hi], "verdict": v, "z": z, "delta_3class": d3, "verdict_3class": v3, "z_3class": z3,
                        "covid_fn_fp": [fn, fp], "reference": "abl-base no-TTA" if ref_note else "abl-base"}
    summary["ablations"] = table
    (OUT / "table_ablations.md").write_text("\n".join(lines) + "\n")

    # ------------------------------------------------------------------ models table
    r18 = [k for k in runs if k.startswith("abl-") or k == "r18a1-384-e12"]
    best_r18 = max(r18, key=lambda k: oof_scores[k])
    _, _, leak = likely_same_patient(rows, folds, y)
    lines = [f"### Backbones, pretraining and ViT design (Δ vs the reference ResNet18-256 and vs the strongest ResNet18 run, "
             f"{name(best_r18)} {oof_scores[best_r18]:.4f})", "",
             "| model | params / input | macro-F1 | 3-class F1 | normal | bacteria | virus | COVID | COVID FN/FP | Δ vs reference [95% CI] | Δ vs strongest ResNet18 [95% CI] | Δ 3-class vs strongest | macro-F1 without likely same-patient pairs |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    params = {"abl-base": "11.2M / 256", "abl-res512": "11.2M / 512", "cnn-r50-384": "23.5M / 384", "cnn-dn121-384": "7.0M / 384",
              "cnn-cnxs-512": "49.5M / 512", "cnn-effv2s-512": "20.2M / 512", "r18a1-384-e12": "11.2M / 384"}
    models = {}
    for k in MODEL_ROWS:
        if k not in runs:
            continue
        m = classification_metrics(y, pred[k])
        fn, fp = errors(y, pred[k])
        p = params.get(k, ("86.3M frozen, ~3K trained" if "frozen" in k else "86.3M") + f" / {224 if '224' in k else 518}")
        d1 = bootstrap_delta(y, pred[k], pred["abl-base"]) if k != "abl-base" else None
        d2 = bootstrap_delta(y, pred[k], pred[best_r18]) if k != best_r18 else None
        d3 = bootstrap_delta(y, pred[k], pred[best_r18], metric=f1_without_covid) if k != best_r18 else None
        f = lambda d: "—" if d is None else f"{d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]"  # noqa: E731
        lines.append(f"| {name(k)} | {p} | **{m['macro_f1']:.4f}** | {f1_without_covid(y, pred[k]):.4f} | "
                     + " | ".join(f"{m['per_class'][c]['f1']:.3f}" for c in m["per_class"]) +
                     f" | {fn}/{fp} | {f(d1)} | {f(d2)} | {f(d3)} | {fast_macro_f1(y[~leak], pred[k][~leak]):.4f} |")
        models[k] = {"macro_f1": m["macro_f1"], "f1_3class": f1_without_covid(y, pred[k]), "covid_fn_fp": [fn, fp],
                     "macro_f1_without_same_patient": fast_macro_f1(y[~leak], pred[k][~leak]),
                     "vs_reference": d1, "vs_strongest_r18": d2, "vs_strongest_r18_3class": d3}
    lines += ["", "Frozen rows train only a logistic regression on the frozen ViT features (C chosen by inner CV inside each "
              "training split). FT = full fine-tuning with the same recipe for every ViT row. CNN rows use each family's "
              "usual recipe (epochs 12–15, LR 1e-4–2e-4, input 256–512), so they are strong baselines, not a controlled "
              "architecture comparison."]
    # Pre-registered domain control (rule R2): same ViT-B/14 architecture and starting point, with or without the
    # continued chest-X-ray self-supervision, at the frozen and at the fine-tuned level.
    lines += ["", "**Domain control (rule R2: 3-class Δ ≥ 0.014 and paired CI excluding 0).**", "",
              "| level | RAD-DINO | DINOv2 | Δ macro-F1 [95% CI] | Δ 3-class F1 [95% CI] | R2 |", "|---|---|---|---|---|---|"]
    summary["domain_control"] = {}
    for level, a, b in (("frozen + LR, 518 px", "raddino518-frozen-lr", "dinov2-518-frozen-lr"),
                        ("fine-tuned, 518 px", "vit-raddino-518", "vit-dinov2-518")):
        if a in runs and b in runs:
            dm = bootstrap_delta(y, pred[a], pred[b])
            d3 = bootstrap_delta(y, pred[a], pred[b], metric=f1_without_covid)
            ok = d3[0] >= 0.014 and d3[1] > 0
            lines.append(f"| {level} | {oof_scores[a]:.4f} | {oof_scores[b]:.4f} | {dm[0]:+.4f} [{dm[1]:+.4f}, {dm[2]:+.4f}] | "
                         f"{d3[0]:+.4f} [{d3[1]:+.4f}, {d3[2]:+.4f}] | {'supported' if ok else 'not supported'} |")
            summary["domain_control"][level] = {"delta": dm, "delta_3class": d3, "supported": ok}
        else:
            lines.append(f"| {level} | {'pending' if a not in runs else f'{oof_scores[a]:.4f}'} | {'pending' if b not in runs else f'{oof_scores[b]:.4f}'} | | | pending |")
    summary["models"] = models
    summary["strongest_r18"] = best_r18
    (OUT / "table_models.md").write_text("\n".join(lines) + "\n")

    # ------------------------------------------------------------------ ensemble and final system
    pool = [k for k in POOL if k in runs]
    best_single = max(pool, key=lambda k: oof_scores[k])
    lines = [f"### Ensembles and post-processing (pool of {len(pool)} models: {', '.join(name(k) for k in pool)})", "",
             "Apple-GPU replicates and ablation-only runs are excluded from the pool. 'Honest' = members chosen on four "
             "folds and scored on the fifth, for every fold. Prior-matched = Hungarian assignment so that each fold's "
             "predicted class counts equal its true counts (on the test set: the spec's 315/556/299/12).", "",
             "| system | argmax | prior-matched | 3-class F1 (argmax) | COVID FN/FP (argmax) |", "|---|---|---|---|---|"]

    def assigned(probs, mask=None):
        logp = np.log(np.clip(probs, 1e-7, 1))
        out = np.empty(len(y), dtype=int)
        for f in range(5):
            m = folds == f
            out[m] = assign(logp[m], np.bincount(y[m], minlength=4))
        return out

    def row(label, probs_or_pred, argmax_pred=None, assign_pred=None):
        a = argmax_pred if argmax_pred is not None else probs_or_pred.argmax(1)
        s = assign_pred if assign_pred is not None else assigned(probs_or_pred)
        fn, fp = errors(y, a)
        lines.append(f"| {label} | {fast_macro_f1(y, a):.4f} | {fast_macro_f1(y, s):.4f} | {f1_without_covid(y, a):.4f} | {fn}/{fp} |")
        return a, s

    for k in pool:
        row(name(k), runs[k]["oof"])
    lines.append("| | | | | |")
    eq_a, eq_s = row(f"equal-weight average of all {len(pool)} (no selection)", ensemble_probs(runs, pool))
    honest = {}
    for objective in ("argmax", "assign"):
        hp_a = np.empty(len(y), dtype=int)
        hp_s = np.empty(len(y), dtype=int)
        choice = {}
        for f in range(5):
            chosen, _ = greedy_select(runs, pool, y, folds != f, folds, objective)
            choice[f] = chosen
            probs = ensemble_probs(runs, chosen)
            logp = np.log(np.clip(probs[folds == f], 1e-7, 1))
            hp_a[folds == f] = logp.argmax(1)
            hp_s[folds == f] = assign(logp, np.bincount(y[folds == f], minlength=4))
        row(f"greedy ensemble chosen for {objective}, honest", None, hp_a, hp_s)
        members, insample = greedy_select(runs, pool, y, np.ones(len(y), bool), folds, objective)
        honest[objective] = {"argmax_pred": hp_a, "assign_pred": hp_s, "per_fold_members": {int(f): c for f, c in choice.items()},
                             "final_members": members, "in_sample_score": insample}
    # Final system: the honest variant with the higher score under the post-processing it was selected for.
    cand = {"argmax": fast_macro_f1(y, honest["argmax"]["argmax_pred"]), "assign": fast_macro_f1(y, honest["assign"]["assign_pred"])}
    objective = max(cand, key=cand.get)
    final_pred = honest[objective]["argmax_pred" if objective == "argmax" else "assign_pred"]
    d = bootstrap_delta(y, final_pred, pred[best_single])
    d3 = bootstrap_delta(y, final_pred, pred[best_single], metric=f1_without_covid)
    members = honest[objective]["final_members"]
    lines += ["", f"Final system: greedy ensemble selected for **{objective}** (members chosen on all folds for the test "
              f"predictions: {', '.join(name(k) for k in members)}; in-sample score {honest[objective]['in_sample_score']:.4f}). "
              f"Honest OOF macro-F1 {cand[objective]:.4f}; vs best single model ({name(best_single)}, {oof_scores[best_single]:.4f}) "
              f"Δ {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}], 3-class Δ {d3[0]:+.4f} [{d3[1]:+.4f}, {d3[2]:+.4f}]. "
              f"Selection bias of the ensemble (in-sample − honest): {honest[objective]['in_sample_score'] - cand[objective]:+.4f}."]
    (OUT / "table_ensemble.md").write_text("\n".join(lines) + "\n")

    # Test-set prediction of the final system: each member averages its 5 fold models (flip TTA inside each run).
    test = np.mean([np.load(runs[k]["dir"] / "test.npy").mean(0) for k in members], axis=0)
    logp = np.log(np.clip(test, 1e-7, 1))
    test_pred = assign(logp, spec_test_counts(len(test))) if objective == "assign" else logp.argmax(1)
    sample = list(csv.DictReader((BASE / "test_data_sample.csv").open()))
    out_csv = BASE / "submissions" / "LAB3_113511103_final_oof_system.csv"
    with out_csv.open("w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["new_filename", "normal", "bacteria", "virus", "COVID-19"])
        for r, p in zip(sample, test_pred):
            w.writerow([r["new_filename"]] + [int(p == c) for c in range(4)])
    summary["final_system"] = {"objective": objective, "members": members, "honest_macro_f1": cand[objective],
                               "honest_both": cand, "vs_best_single": {"model": best_single, "delta": d, "delta_3class": d3},
                               "unselected_average": {"argmax": fast_macro_f1(y, eq_a), "assign": fast_macro_f1(y, eq_s)},
                               "test_argmax_counts": np.bincount(logp.argmax(1), minlength=4).tolist(),
                               "test_submitted_counts": np.bincount(test_pred, minlength=4).tolist(),
                               "spec_test_counts": list(spec_test_counts(len(test))), "csv": str(out_csv)}

    # Confusion matrices: reference CNN, best single model, final system (honest OOF predictions).
    panels = [("ResNet18-256 (reference)", pred["abl-base"]), (f"best single: {name(best_single)}", pred[best_single]),
              (f"final system ({objective}), honest", final_pred)]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9))
    for ax, (title, p) in zip(axes, panels):
        cm = np.array(classification_metrics(y, p)["confusion_matrix"])
        norm = cm / cm.sum(1, keepdims=True)
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.6 else "black")
        ax.set_xticks(range(4), SHORT, fontsize=7)
        ax.set_yticks(range(4), SHORT, fontsize=7)
        ax.set_xlabel("predicted", fontsize=8)
        ax.set_ylabel("true", fontsize=8)
        ax.set_title(f"{title}\nmacro-F1 {fast_macro_f1(y, p):.4f}", fontsize=8)
    fig.colorbar(im, ax=axes, fraction=0.015, label="row-normalized")
    fig.savefig(OUT / "fig_confusion_final.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------ all experiments
    lines = ["### All experiments", "", "Phase 1 (official train/val split, TorchVision ResNet18, 224 px centre crop, 5 epochs; "
             "validation macro-F1 on 709 images with 7 COVID-19): pilot 0.8226 (Kaggle 0.79376, submitted after the "
             "deadline), + light augmentation 0.8335, + weighted CE 0.8684. Metadata-only baseline (no pixels, gradient "
             "boosting on image size/aspect ratio, then + file format and bytes/pixel; same folds): 0.580 / 0.639.", "",
             "| experiment | run ID | factors changed vs reference | macro-F1 | 3-class F1 | COVID FN/FP | official-val subset | ΔTTA | ΔEMA | best-epoch optimism |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(runs, key=lambda k: -oof_scores[k]):
        e = runs[k]
        fn, fp = errors(y, pred[k])
        dt = None if e.get("notta") is None or np.allclose(e["notta"], e["oof"]) else oof_scores[k] - fast_macro_f1(y, e["notta"].argmax(1))
        de = None if e.get("raw") is None or np.allclose(e["raw"], e["oof"]) else oof_scores[k] - fast_macro_f1(y, e["raw"].argmax(1))
        do = None if e.get("best") is None or np.allclose(e["best"], e["oof"]) else fast_macro_f1(y, e["best"].argmax(1)) - oof_scores[k]
        fac = changed(e["config"], ref_cfg) if k.startswith("abl-") else "—"
        g = lambda v: "—" if v is None else f"{v:+.4f}"  # noqa: E731
        lines.append(f"| {name(k)} | `{k}` | {fac} | {oof_scores[k]:.4f} | {f1_without_covid(y, pred[k]):.4f} | {fn}/{fp} | "
                     f"{val_scores[k]:.4f} | {g(dt)} | {g(de)} | {g(do)} |")
    (OUT / "all_experiments.md").write_text("\n".join(lines) + "\n")
    (OUT / "report_tables.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else (o.item() if isinstance(o, np.generic) else str(o))))
    for f in ("noise_budget.md", "table_ablations.md", "table_models.md", "table_ensemble.md"):
        print((OUT / f).read_text())


if __name__ == "__main__":
    main()
