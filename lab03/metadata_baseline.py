"""Shortcut check: how well do image size, aspect ratio and file format alone predict the class?

No pixels are used. Same 5 folds as every model run. This quantifies dataset bias for the discussion;
none of the submitted models use this metadata.

    python metadata_baseline.py --folds-file results/cv/r18a1-384-e12/folds.csv
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier

from data import CLASSES
from metrics import classification_metrics

BASE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds-file", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=BASE.parent / "_env" / "data")
    parser.add_argument("--output", type=Path, default=BASE.parent / "report_work" / "results" / "metadata_baseline.json")
    args = parser.parse_args()
    rows = list(csv.DictReader(args.folds_file.open()))
    y = np.array([CLASSES.index(r["label"]) for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])
    feats = []
    for r in rows:
        split_dir = "train_images" if r["origin"] == "train" else "val_images"
        path = args.data_root / split_dir / r["new_filename"]
        with Image.open(path) as im:
            w, h = im.size
        suffix = path.suffix.lower()
        feats.append([w, h, w / h, w * h, suffix == ".jpg", suffix == ".png", path.stat().st_size / (w * h)])
    x = np.array(feats, dtype=float)
    results = {}
    for name, cols in {"size+aspect": [0, 1, 2, 3], "size+aspect+format+bytes/pixel": list(range(7))}.items():
        oof = np.zeros((len(y), 4))
        for f in np.unique(folds):
            clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, class_weight="balanced", random_state=0)
            clf.fit(x[folds != f][:, cols], y[folds != f])
            oof[folds == f] = clf.predict_proba(x[folds == f][:, cols])
        m = classification_metrics(y, oof.argmax(1))
        results[name] = {"macro_f1": m["macro_f1"], "accuracy": m["accuracy"],
                         "per_class_f1": {c: m["per_class"][c]["f1"] for c in CLASSES},
                         "confusion_matrix": m["confusion_matrix"]}
        print(f"{name:34s} macro-F1={m['macro_f1']:.4f} acc={m['accuracy']:.4f} "
              + " ".join(f"{c}={m['per_class'][c]['f1']:.3f}" for c in CLASSES))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
