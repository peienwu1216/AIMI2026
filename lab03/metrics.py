"""Four-class macro-F1 and report artifacts; rows=true, columns=predicted."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from data import CLASSES


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def classification_metrics(targets, predictions) -> dict:
    targets = np.asarray(targets)
    predictions = np.asarray(predictions)
    if targets.ndim != 1 or targets.shape != predictions.shape or not len(targets):
        raise ValueError("Expected matching nonempty one-dimensional labels")
    for values in (targets, predictions):
        if values.dtype.kind not in "iu" or np.any((values < 0) | (values >= len(CLASSES))):
            raise ValueError("Labels must be integer class indices in [0, 3]")
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    np.add.at(matrix, (targets, predictions), 1)
    true_positive = matrix.diagonal()
    support = matrix.sum(axis=1)
    predicted_count = matrix.sum(axis=0)
    precision = np.divide(true_positive, predicted_count, out=np.zeros(4), where=predicted_count != 0)
    recall = np.divide(true_positive, support, out=np.zeros(4), where=support != 0)
    f1 = np.divide(2 * true_positive, support + predicted_count, out=np.zeros(4), where=(support + predicted_count) != 0)
    return {
        "accuracy": float(true_positive.sum() / len(targets)),
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(recall.mean()),
        "count": int(len(targets)), "classes": list(CLASSES),
        "zero_division": 0, "confusion_matrix": matrix.tolist(),
        "per_class": {name: {"precision": float(precision[i]), "recall": float(recall[i]),
                              "f1": float(f1[i]), "support": int(support[i])}
                      for i, name in enumerate(CLASSES)},
    }


def write_predictions(path: Path, names, probabilities, targets=None) -> None:
    probabilities = np.asarray(probabilities)
    if probabilities.shape != (len(names), len(CLASSES)) or not np.isfinite(probabilities).all():
        raise ValueError("Expected finite probability matrix with four columns")
    if np.any(probabilities < 0) or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Rows must be class probabilities summing to one")
    if targets is not None and len(targets) != len(names):
        raise ValueError("Prediction/target lengths differ")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["new_filename", *(["true_class"] if targets is not None else []),
                         "predicted_class", *(f"p_{name}" for name in CLASSES)])
        for i, (name, row) in enumerate(zip(names, probabilities)):
            writer.writerow([name, *([CLASSES[int(targets[i])]] if targets is not None else []),
                             CLASSES[int(row.argmax())], *map(float, row)])


def write_evaluation(directory: Path, metrics: dict, names, probabilities, targets) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    save_json(directory / "metrics.json", metrics)
    write_predictions(directory / "predictions.csv", names, probabilities, targets)
    with (directory / "confusion_matrix.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true_class", *CLASSES])
        for name, row in zip(CLASSES, metrics["confusion_matrix"]):
            writer.writerow([name, *row])
