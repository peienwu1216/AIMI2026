"""Tabulate completed K-fold runs (OOF metrics, timing, key settings) as CSV and Markdown.

    python summarize_cv.py --output results/cv_summary
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from data import CLASSES

BASE = Path(__file__).resolve().parent
SETTINGS = ["model", "image_size", "epochs", "lr", "label_smoothing", "class_weight_power", "focal_gamma",
            "sampler_power", "hflip", "rotate", "erase", "ema", "amp"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=BASE / "results" / "cv")
    parser.add_argument("--output", type=Path, required=True, help="Path stem; writes .csv and .md")
    args = parser.parse_args()
    rows = []
    for metrics_path in sorted(args.runs_dir.glob("*/metrics.json")):
        run = metrics_path.parent
        status = json.loads((run / "status.json").read_text())["status"]
        if status != "complete":
            continue
        config = json.loads((run / "config.json").read_text())
        metrics = json.loads(metrics_path.read_text())
        oof = metrics["oof"]
        row = {"run": run.name, **{k: config.get(k, "") for k in SETTINGS},
               "folds": len(config.get("folds_run", [])) or "all",
               "oof_macro_f1": round(oof["macro_f1"], 4), "oof_accuracy": round(oof["accuracy"], 4),
               **{f"f1_{c}": round(oof["per_class"][c]["f1"], 4) for c in CLASSES},
               "oof_best_epoch_macro_f1": round(metrics.get("oof_best_epoch_optimistic", oof)["macro_f1"], 4),
               "oof_without_tta": round(metrics["oof_without_tta"]["macro_f1"], 4) if "oof_without_tta" in metrics else "",
               "oof_without_ema": round(metrics["oof_without_ema"]["macro_f1"], 4) if "oof_without_ema" in metrics else "",
               "resize": config.get("resize", "stretch"), "equalize": config.get("equalize", "none"),
               "minutes": round(metrics.get("minutes", 0), 1)}
        rows.append(row)
    if not rows:
        raise SystemExit("No completed runs")
    rows.sort(key=lambda r: r["oof_macro_f1"], reverse=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    cols = ["run", "model", "image_size", "epochs", "oof_macro_f1", "oof_accuracy",
            *[f"f1_{c}" for c in CLASSES], "minutes"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
