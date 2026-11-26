"""Create a clean training manifest; preserve all original images and held-out rows.

Remove training images whose SHA-256 equals a validation or test image. Test
labels are never loaded or inferred. Exact validation/test overlap is recorded.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

from data import CLASSES, SUBMISSION_COLUMNS, audit_splits, read_labeled, read_test
from metrics import save_json

BASE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def prepare(root: Path, sample_csv: Path, output_dir: Path):
    train = read_labeled(root / "train_images", root / "train_data.csv")
    val = read_labeled(root / "val_images", root / "val_data.csv")
    test = read_test(root / "test_images", sample_csv)
    original = audit_splits(train, val, test, reject_training_overlap=False)
    held_out = {digest(record.path) for record in [*val, *test]}
    excluded, retained = [], []
    for record in train:
        if digest(record.path) in held_out:
            excluded.append({"new_filename": record.filename, "class": CLASSES[record.label],
                             "sha256": digest(record.path)})
        else:
            retained.append(record)
    effective = audit_splits(retained, val, test, verify_images=False)
    output_dir.mkdir(parents=True, exist_ok=False)
    manifest = output_dir / "train_data.csv"
    with manifest.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(SUBMISSION_COLUMNS)
        for record in retained:
            writer.writerow([record.filename, *(int(i == record.label) for i in range(len(CLASSES)))])
    report = {"policy": "exclude exact training duplicates of validation/test; preserve original files and held-out splits",
              "original": original, "effective": effective, "excluded_training_images": excluded,
              "train_manifest": str(manifest.resolve()), "train_manifest_sha256": digest(manifest),
              "patient_level_separation": "not verified: no patient IDs provided"}
    save_json(output_dir / "preparation.json", report)
    print(f"Retained {len(retained)}/{len(train)} training images; excluded {len(excluded)} exact held-out duplicates")
    print(f"Validation unchanged: {len(val)}; test unchanged: {len(test)}")
    print(f"Clean training manifest: {manifest}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=BASE.parent / "_env" / "data")
    parser.add_argument("--sample-csv", type=Path, default=BASE / "test_data_sample.csv")
    parser.add_argument("--output-dir", type=Path, help="New directory; default DATA_ROOT/prepared")
    args = parser.parse_args(argv)
    prepare(args.data_root.resolve(), args.sample_csv.resolve(),
            args.output_dir.resolve() if args.output_dir else args.data_root.resolve() / "prepared")


if __name__ == "__main__":
    main()
