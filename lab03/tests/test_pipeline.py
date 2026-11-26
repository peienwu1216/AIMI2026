import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from modeling import build_model

BASE = Path(__file__).resolve().parents[1]


def run_cli(*args, success=True):
    result = subprocess.run([sys.executable, str(BASE / "main.py"), *map(str, args)],
                            cwd=BASE, text=True, capture_output=True, timeout=180)
    if success:
        assert result.returncode == 0, result.stdout + result.stderr
    else:
        assert result.returncode != 0
    return result


def test_train_reload_evaluate_predict_and_summarize(tiny_data, tmp_path):
    root, sample = tiny_data
    run = tmp_path / "runs" / "synthetic-smoke-s42"
    result = run_cli("check", "--data-root", root, "--sample-csv", sample, "--device", "cpu")
    assert "DATA CHECK PASSED" in result.stdout
    run_cli("train", "--data-root", root, "--run-dir", run,
            "--model", "resnet18", "--no-pretrained", "--epochs", 2,
            "--image-size", 64, "--batch-size", 4, "--threads", 2,
            "--augmentation", "light", "--balance", "weighted_ce", "--equalize", "--device", "cpu")
    assert json.loads((run / "status.json").read_text())["status"] == "complete"
    with (run / "history.csv").open() as handle:
        history = list(csv.DictReader(handle))
    saved = json.loads((run / "best_metrics.json").read_text())
    assert saved["macro_f1"] == max(float(row["val_macro_f1"]) for row in history)
    assert saved["kaggle_score"] is None
    checkpoint = run / "best.pt"
    assert (run / "source" / "engine.py").is_file()
    assert len(json.loads((run / "source_sha256.json").read_text())["engine.py"]) == 64
    evaluation = tmp_path / "evaluation"
    run_cli("evaluate", "--data-root", root, "--checkpoint", checkpoint,
            "--output-dir", evaluation, "--device", "cpu", "--batch-size", 4, "--threads", 2)
    reloaded = json.loads((evaluation / "metrics.json").read_text())
    assert saved["macro_f1"] == reloaded["macro_f1"]
    assert saved["confusion_matrix"] == reloaded["confusion_matrix"]
    assert saved["loss"] == pytest.approx(reloaded["loss"], abs=1e-7)
    output = tmp_path / "predictions" / "submission.csv"
    run_cli("predict", "--data-root", root, "--sample-csv", sample,
            "--checkpoint", checkpoint, "--output", output, "--device", "cpu", "--threads", 2)
    with output.open() as handle:
        rows = list(csv.DictReader(handle))
    assert [row["new_filename"] for row in rows] == ["z.png", "a.png", "m.png"]
    assert all(sum(int(row[c]) for c in ("normal", "bacteria", "virus", "COVID-19")) == 1 for row in rows)
    assert json.loads(output.with_suffix(".metadata.json").read_text())["kaggle_score"] is None
    summary = tmp_path / "summary.csv"
    run_cli("summarize", "--runs-dir", run.parent, "--output", summary)
    assert "synthetic-smoke-s42" in summary.read_text()
    before = (run / "status.json").read_bytes()
    run_cli("train", "--data-root", root, "--run-dir", run, "--no-pretrained", success=False)
    assert (run / "status.json").read_bytes() == before
    run_cli("predict", "--data-root", root, "--sample-csv", sample,
            "--checkpoint", checkpoint, "--output", output, success=False)


def test_resnet50_supports_four_classes_without_downloading_weights():
    torch.set_num_threads(2)
    model = build_model("resnet50", pretrained=False).eval()
    with torch.inference_mode():
        assert model(torch.zeros(2, 3, 64, 64)).shape == (2, 4)


def test_experiment_plan_is_a_preview_until_execute_is_passed(tmp_path):
    result = subprocess.run([sys.executable, str(BASE / "experiments.py"), "--only", "baseline", "weighted_ce",
                             "--seeds", "42", "17", "--results-dir", str(tmp_path / "not-created")],
                            text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert "4 runs; preview only" in result.stdout
    assert not (tmp_path / "not-created").exists()


@pytest.mark.parametrize("option,value", [("--image-size", "16"), ("--epochs", "0"),
                                            ("--batch-size", "0"), ("--label-smoothing", "1.2")])
def test_invalid_training_options_fail_before_creating_a_run(tmp_path, option, value):
    run = tmp_path / "not-created"
    run_cli("train", "--run-dir", run, option, value, success=False)
    assert not run.exists()
