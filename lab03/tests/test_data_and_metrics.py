import csv
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from data import (CLASSES, SUBMISSION_COLUMNS, audit_splits, build_transform, inside,
                  read_labeled, read_template, read_test, write_submission)
from engine import class_weights, make_loader
from metrics import classification_metrics
from prepare_data import prepare


def test_labels_match_submission_order_instead_of_alphabetical_order(tiny_data):
    root, _ = tiny_data
    records = read_labeled(root / "train")
    assert records[0].filename.startswith("COVID-19/")
    for record in records:
        assert record.label == CLASSES.index(Path(record.filename).parts[0])


@pytest.mark.parametrize("one_hot", [False, True])
def test_flat_manifest_has_the_same_class_mapping(tiny_data, tmp_path, one_hot):
    root, _ = tiny_data
    manifest = tmp_path / "labels.csv"
    records = read_labeled(root / "train")
    with manifest.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(SUBMISSION_COLUMNS if one_hot else ["new_filename", "label"])
        for record in records:
            label = [int(i == record.label) for i in range(4)] if one_hot else [CLASSES[record.label]]
            writer.writerow([record.filename, *label])
    assert read_labeled(root / "train", manifest) == records


def test_manifest_rejects_multi_label_targets(tiny_data, tmp_path):
    root, _ = tiny_data
    manifest = tmp_path / "bad.csv"
    manifest.write_text("new_filename,normal,bacteria,virus,COVID-19\nnormal/0.png,1,1,0,0\n")
    with pytest.raises(ValueError, match="one-hot"):
        read_labeled(root / "train", manifest)


@pytest.mark.parametrize("name", ["../outside.png", "/outside.png", "", "normal/../../x.png"])
def test_paths_stay_inside_the_selected_split(tmp_path, name):
    with pytest.raises(ValueError):
        inside(tmp_path, name)


def test_split_audit_detects_content_overlap_even_after_renaming(tiny_data):
    root, sample = tiny_data
    train = read_labeled(root / "train")
    val = read_labeled(root / "val")
    audit = audit_splits(train, val, read_test(root / "test", sample))
    assert audit["splits"]["train"]["count"] == 8
    assert audit["splits"]["val"]["class_counts"] == dict.fromkeys(CLASSES, 2)
    shutil.copyfile(train[0].path, val[-1].path)
    with pytest.raises(ValueError, match="Data overlap"):
        audit_splits(train, val)


def test_conflicting_labels_for_identical_images_are_rejected(tiny_data):
    root, _ = tiny_data
    records = read_labeled(root / "train")
    shutil.copyfile(records[0].path, records[-1].path)
    with pytest.raises(ValueError, match="conflicting labels"):
        audit_splits(read_labeled(root / "train"), read_labeled(root / "val"))


def test_submission_is_one_hot_and_retains_template_order(tiny_data, tmp_path):
    root, sample = tiny_data
    records = read_test(root / "test", sample)
    assert [record.filename for record in records] == ["z.png", "a.png", "m.png"]
    output = tmp_path / "submission.csv"
    write_submission(sample, np.array([3, 0, 2]), output)
    with output.open() as handle:
        rows = list(csv.reader(handle))
    assert rows == [list(SUBMISSION_COLUMNS), ["z.png", "0", "0", "0", "1"],
                    ["a.png", "1", "0", "0", "0"], ["m.png", "0", "0", "1", "0"]]
    with pytest.raises(FileExistsError):
        write_submission(sample, np.array([3, 0, 2]), output)


@pytest.mark.parametrize("predictions", [[0, 1], [0, 1, 4], [0.0, 1.0, 2.0]])
def test_invalid_submissions_are_rejected(tiny_data, tmp_path, predictions):
    _, sample = tiny_data
    with pytest.raises(ValueError):
        write_submission(sample, predictions, tmp_path / "bad.csv")


def test_actual_course_template_has_all_1182_rows():
    sample = Path(__file__).resolve().parents[1] / "test_data_sample.csv"
    assert len(read_template(sample)) == 1182
    assert read_template(sample)[:3] == ["1736.jpeg", "3397.jpeg", "1446.jpeg"]


def test_test_basename_ambiguity_is_rejected(tiny_data):
    root, sample = tiny_data
    first = root / "test" / "one"
    second = root / "test" / "two"
    first.mkdir()
    second.mkdir()
    (root / "test" / "z.png").rename(first / "z.png")
    shutil.copyfile(first / "z.png", second / "z.png")
    with pytest.raises(ValueError, match="2 matches"):
        read_test(root / "test", sample)


def test_macro_f1_weights_all_four_classes_equally():
    metrics = classification_metrics([0, 1, 2, 3], [0, 1, 1, 3])
    assert metrics["macro_f1"] == pytest.approx(2 / 3)
    assert metrics["accuracy"] == 0.75
    assert metrics["confusion_matrix"][2][1] == 1
    assert metrics["per_class"]["virus"]["f1"] == 0
    assert classification_metrics([0, 0], [0, 0])["macro_f1"] == 0.25


def test_class_weights_use_training_counts_and_have_expected_weight_one():
    labels = [0] * 16 + [1] * 4 + [2] * 4 + [3]
    weights = class_weights(labels, power=0.5)
    assert weights[3] / weights[0] == 4
    assert weights[torch.tensor(labels)].mean().item() == pytest.approx(1)


def test_sampler_does_not_change_validation_sampling(tiny_data):
    root, _ = tiny_data
    records = read_labeled(root / "val")
    loader = make_loader(records, build_transform(64), batch_size=4, workers=0,
                         device=torch.device("cpu"), seed=42, training=False, balance="sampler")
    names = [name for _, _, batch in loader for name in batch]
    assert names == [record.filename for record in records]


def test_weighted_sampler_uses_inverse_training_class_frequency(tiny_data):
    root, _ = tiny_data
    records = read_labeled(root / "train")
    records += [record for record in records if record.label == 0] * 3
    loader = make_loader(records, build_transform(64), batch_size=4, workers=0,
                         device=torch.device("cpu"), seed=42, training=True, balance="sampler")
    labels = [record.label for record in records]
    total_weights = [sum(float(w) for label, w in zip(labels, loader.sampler.weights) if label == i)
                     for i in range(4)]
    assert total_weights == pytest.approx([1, 1, 1, 1])


def test_preparation_excludes_train_overlap_and_preserves_heldout_rows(tiny_data, tmp_path):
    root, sample = tiny_data
    course = tmp_path / "course-layout"
    for split in ("train", "val"):
        images = course / f"{split}_images"
        images.mkdir(parents=True)
        with (course / f"{split}_data.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(SUBMISSION_COLUMNS)
            for index, record in enumerate(read_labeled(root / split)):
                name = f"{index}.png"
                shutil.copyfile(record.path, images / name)
                writer.writerow([name, *(int(record.label == i) for i in range(4))])
    shutil.copytree(root / "test", course / "test_images")
    # A differently named test image exactly matches a training image.
    shutil.copyfile(course / "train_images" / "0.png", course / "test_images" / "z.png")
    report = prepare(course, sample, course / "prepared")
    assert len(report["excluded_training_images"]) == 1
    assert report["effective"]["splits"]["train"]["count"] == 7
    assert report["effective"]["splits"]["val"]["count"] == 8
    assert report["effective"]["splits"]["test"]["count"] == 3
    assert (course / "train_images" / "0.png").is_file()
    assert len(read_labeled(course / "train_images", course / "prepared" / "train_data.csv")) == 7


def test_course_layout_is_detected_without_alphabetical_label_inference(tmp_path):
    from main import build_parser, resolve_layout
    for name in ("train_images", "val_images", "test_images"):
        (tmp_path / name).mkdir()
    for name in ("train_data.csv", "val_data.csv"):
        (tmp_path / name).write_text(",".join(SUBMISSION_COLUMNS) + "\n")
    args = build_parser().parse_args(["check", "--data-root", str(tmp_path)])
    resolve_layout(args)
    assert args.train_dir == "train_images"
    assert args.val_dir == "val_images"
    assert args.test_dir == "test_images"
    assert args.train_csv == tmp_path / "train_data.csv"
    assert args.val_csv == tmp_path / "val_data.csv"
