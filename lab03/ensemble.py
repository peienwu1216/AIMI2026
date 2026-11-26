"""Combine K-fold runs, evaluate post-processing on OOF predictions, write a Kaggle CSV.

Post-processing options, each evaluated honestly on out-of-fold (OOF) predictions first:
  none    argmax of the averaged probabilities
  bias    additive log-probability class offsets that maximise macro-F1; scored by
          cross-fitting (offsets tuned on K-1 folds, applied to the held-out fold)
  assign  prior-matched assignment: choose labels maximising total log-probability subject
          to fixed class counts. For OOF, each fold uses its own true counts; for the test set
          the counts come from the course specification's published test distribution.

    python ensemble.py --runs results/cv/r18a1-384-e12 --report-only
    python ensemble.py --runs results/cv/A results/cv/B --postprocess assign \
        --output submissions/LAB3_113511103_ens.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from data import CLASSES, write_submission
from metrics import classification_metrics, save_json, write_predictions
from runtime import now

BASE = Path(__file__).resolve().parent
# Course specification, page "Data": test distribution over 1,182 images.
SPEC_TEST_FRACTIONS = np.array([0.266497, 0.470389, 0.252961, 0.010152])


def macro_f1(y, pred):
    return classification_metrics(np.asarray(y), np.asarray(pred))["macro_f1"]


def load_run(run: Path, variant: str):
    suffix = {"final": "", "best": "_best", "notta": "_notta", "raw": "_raw"}[variant]
    if not (run / f"oof{suffix}.npy").exists():
        raise FileNotFoundError(f"{run}: no '{variant}' predictions (older run format)")
    with (run / "folds.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    names = [r["new_filename"] for r in rows]
    labels = np.array([CLASSES.index(r["label"]) for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])
    oof = np.load(run / f"oof{suffix}.npy")
    test = np.load(run / f"test{suffix}.npy")
    if np.isnan(oof).any():
        raise ValueError(f"{run}: OOF incomplete (run all folds before ensembling)")
    return names, labels, folds, oof, test


def tune_bias(logp, y, grid=np.arange(-3, 3.001, 0.05), rounds=3):
    bias = np.zeros(logp.shape[1])
    best = macro_f1(y, (logp + bias).argmax(1))
    for _ in range(rounds):
        changed = False
        for c in range(1, logp.shape[1]):  # class 0 is the reference
            for value in grid:
                trial = bias.copy()
                trial[c] = value
                score = macro_f1(y, (logp + trial).argmax(1))
                if score > best + 1e-9 or (abs(score - best) <= 1e-9 and abs(value) < abs(bias[c])):
                    best, bias, changed = score, trial, True
        if not changed:
            break
    return bias, best


def assign(logp, counts):
    """Exact-count assignment maximising summed log-probability (transportation problem)."""
    counts = np.asarray(counts, dtype=int)
    if counts.sum() != len(logp):
        raise ValueError("Class counts must sum to the number of samples")
    columns = np.repeat(np.arange(logp.shape[1]), counts)
    rows, cols = linear_sum_assignment(-logp[:, columns])
    out = np.empty(len(logp), dtype=int)
    out[rows] = columns[cols]
    return out


def spec_test_counts(n):
    raw = SPEC_TEST_FRACTIONS * n
    counts = np.floor(raw).astype(int)
    counts[np.argsort(raw - counts)[::-1][: n - counts.sum()]] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--weights", type=float, nargs="*", help="Per-run weights (default equal)")
    parser.add_argument("--variant", choices=["final", "best", "notta", "raw"], default="final",
                        help="final = final weights (EMA, TTA); best = per-fold best epoch (optimistic); "
                             "notta = final without flip TTA; raw = final without EMA")
    parser.add_argument("--combine", choices=["mean", "geomean"], default="mean")
    parser.add_argument("--postprocess", choices=["none", "bias", "assign"], default="none")
    parser.add_argument("--sample-csv", type=Path, default=BASE / "test_data_sample.csv")
    parser.add_argument("--output", type=Path, help="Submission CSV; omit with --report-only")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    weights = np.array(args.weights if args.weights else [1.0] * len(args.runs), dtype=float)
    if len(weights) != len(args.runs):
        raise ValueError("--weights must match --runs")
    weights = weights / weights.sum()

    loaded = [load_run(run, args.variant) for run in args.runs]
    names, labels, folds = loaded[0][:3]
    for other in loaded[1:]:
        if other[0] != names or not (other[2] == folds).all():
            raise ValueError("Runs must share identical folds (same --fold-seed and data)")

    def combine(arrays):
        arrays = np.stack(arrays)
        if args.combine == "mean":
            return np.tensordot(weights, arrays, axes=1)
        logp = np.tensordot(weights, np.log(np.clip(arrays, 1e-7, 1)), axes=1)
        p = np.exp(logp - logp.max(-1, keepdims=True))
        return p / p.sum(-1, keepdims=True)

    report = {"runs": [str(r) for r in args.runs], "weights": weights.tolist(), "variant": args.variant,
              "combine": args.combine, "per_run_oof_macro_f1": {}}
    for run, (_, _, _, oof, _) in zip(args.runs, loaded):
        report["per_run_oof_macro_f1"][run.name] = macro_f1(labels, oof.argmax(1))
    oof = combine([item[3] for item in loaded])
    test = combine([item[4].mean(axis=0) for item in loaded])  # average folds, then runs
    logp_oof, logp_test = np.log(np.clip(oof, 1e-7, 1)), np.log(np.clip(test, 1e-7, 1))

    base = classification_metrics(labels, oof.argmax(1))
    report["oof_none"] = base
    # Cross-fitted bias evaluation.
    crossfit_pred = np.empty(len(labels), dtype=int)
    for f in np.unique(folds):
        bias_f, _ = tune_bias(logp_oof[folds != f], labels[folds != f])
        crossfit_pred[folds == f] = (logp_oof[folds == f] + bias_f).argmax(1)
    full_bias, insample = tune_bias(logp_oof, labels)
    report["oof_bias_crossfit"] = classification_metrics(labels, crossfit_pred)
    report["bias_full_oof"] = {"bias": full_bias.tolist(), "in_sample_macro_f1": insample}
    # Prior-matched assignment within each fold, using that fold's true class counts.
    assign_pred = np.empty(len(labels), dtype=int)
    for f in np.unique(folds):
        m = folds == f
        assign_pred[m] = assign(logp_oof[m], np.bincount(labels[m], minlength=len(CLASSES)))
    report["oof_assign_fold_counts"] = classification_metrics(labels, assign_pred)

    def line(tag, metrics):
        per = " ".join(f"{metrics['per_class'][c]['f1']:.4f}" for c in CLASSES)
        print(f"{tag:28s} macro-F1={metrics['macro_f1']:.4f} acc={metrics['accuracy']:.4f} [{per}]")
    for run, score in report["per_run_oof_macro_f1"].items():
        print(f"run {run:24s} OOF macro-F1={score:.4f}")
    line("ensemble none", base)
    line("ensemble bias (cross-fit)", report["oof_bias_crossfit"])
    line("ensemble assign (fold counts)", report["oof_assign_fold_counts"])
    print(f"full-OOF bias {np.round(full_bias, 2).tolist()} (in-sample {insample:.4f})")

    target = spec_test_counts(len(test))
    if args.postprocess == "none":
        test_pred = logp_test.argmax(1)
    elif args.postprocess == "bias":
        test_pred = (logp_test + full_bias).argmax(1)
    else:
        test_pred = assign(logp_test, target)
    counts = np.bincount(test_pred, minlength=len(CLASSES))
    argmax_counts = np.bincount(logp_test.argmax(1), minlength=len(CLASSES))
    report.update({"postprocess": args.postprocess, "test_predicted_counts": dict(zip(CLASSES, counts.tolist())),
                   "test_argmax_counts": dict(zip(CLASSES, argmax_counts.tolist())),
                   "spec_test_counts": dict(zip(CLASSES, target.tolist())),
                   "test_changed_by_postprocess": int((test_pred != logp_test.argmax(1)).sum())})
    print(f"test counts argmax={argmax_counts.tolist()} final={counts.tolist()} spec={target.tolist()} "
          f"changed={report['test_changed_by_postprocess']}")
    if args.report_only:
        return
    if args.output is None:
        raise ValueError("--output is required unless --report-only")
    test_names = [row["new_filename"] for row in csv.DictReader(args.sample_csv.open(encoding="utf-8-sig"))]
    write_submission(args.sample_csv, test_pred.astype(np.int64), args.output)
    write_predictions(args.output.with_name(args.output.stem + ".probabilities.csv"), test_names, test)
    report.update({"created_at": now(), "output": str(args.output),
                   "sample_csv_sha256": hashlib.sha256(args.sample_csv.read_bytes()).hexdigest(),
                   "kaggle_score": None})
    save_json(args.output.with_name(args.output.stem + ".metadata.json"), report)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
