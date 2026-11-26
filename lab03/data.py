"""Course class order, image loading, split auditing and submission format."""
from __future__ import annotations

import csv
import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms as T

CLASSES = ("normal", "bacteria", "virus", "COVID-19")
SUBMISSION_COLUMNS = ("new_filename", *CLASSES)
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
EXPECTED_COUNTS = {"train": 4017, "val": 709, "test": 1182}
ALIASES = {
    "normal": 0, "bacteria": 1, "bacterial": 1, "bacteriapneumonia": 1,
    "virus": 2, "viral": 2, "viruspneumonia": 2, "covid": 3, "covid19": 3,
}


def class_index(name: str) -> int:
    key = "".join(c for c in name.casefold() if c.isalnum())
    if key not in ALIASES:
        raise ValueError(f"Unknown class {name!r}; use one of {CLASSES}")
    return ALIASES[key]


def inside(root: Path, value: str) -> Path:
    """Resolve a relative image path, refusing paths outside its split."""
    relative = Path(value)
    if not value.strip() or relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Expected a relative image path within {root}: {value!r}")
    target = (root / relative).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f"Image escapes its data directory: {value!r}")
    return target


@dataclass(frozen=True)
class Record:
    path: Path
    filename: str
    label: int


def read_labeled(root: Path, manifest: Path | None = None) -> list[Record]:
    """Read class folders or a CSV: new_filename,label OR four one-hot columns.

    CSV labels are class names, never guessed integer-to-class mappings.
    A manifest path is relative to the selected split's image directory.
    """
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Missing image directory: {root}")
    records = []
    if manifest:
        with manifest.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            columns = reader.fieldnames or []
            if "new_filename" not in columns:
                raise ValueError(f"{manifest}: expected new_filename column")
            one_hot = all(c in columns for c in CLASSES)
            if not one_hot and "label" not in columns:
                raise ValueError(f"{manifest}: expected label or {CLASSES} columns")
            for row in reader:
                name = row["new_filename"]
                if one_hot:
                    values = [float(row[c]) for c in CLASSES]
                    if any(v not in (0, 1) for v in values) or sum(values) != 1:
                        raise ValueError(f"{manifest}: invalid one-hot labels for {name}")
                    label = values.index(1)
                else:
                    label = class_index(row["label"])
                records.append(Record(inside(root, name), name, label))
    else:
        found_labels = set()
        for directory in sorted(root.iterdir()):
            if not directory.is_dir() or directory.name.startswith("."):
                continue
            label = class_index(directory.name)
            if label in found_labels:
                raise ValueError(f"Duplicate class directories for {CLASSES[label]} in {root}")
            found_labels.add(label)
            for path in sorted(directory.rglob("*")):
                if path.is_file() and path.suffix.lower() in EXTENSIONS:
                    name = path.relative_to(root).as_posix()
                    records.append(Record(inside(root, name), name, label))
    if not records:
        raise ValueError(f"No labeled images in {root}; use class folders or --train-csv/--val-csv")
    seen = set()
    for record in records:
        if not record.path.is_file():
            raise FileNotFoundError(record.path)
        if record.path in seen:
            raise ValueError(f"Duplicate image in split: {record.filename}")
        seen.add(record.path)
    counts = Counter(record.label for record in records)
    missing = [name for i, name in enumerate(CLASSES) if not counts[i]]
    if missing:
        raise ValueError(f"Classes missing from {root}: {missing}")
    return records


def read_template(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != SUBMISSION_COLUMNS:
            raise ValueError(f"Expected CSV columns, in order: {SUBMISSION_COLUMNS}")
        names = [row["new_filename"] for row in reader]
    if not names or any(not name or not name.strip() for name in names):
        raise ValueError("Sample CSV has no filenames or contains blank filenames")
    if len(set(names)) != len(names):
        raise ValueError("Sample CSV contains duplicate filenames")
    for name in names:
        inside(path.parent, name)  # Validate path syntax without requiring image existence.
    return names


def read_test(root: Path, sample_csv: Path) -> list[Record]:
    if not root.is_dir():
        raise FileNotFoundError(f"Missing test image directory: {root}")
    names = read_template(sample_csv)
    by_name: dict[str, list[Path]] = {}
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            by_name.setdefault(path.name, []).append(path)
    records = []
    resolved_paths = set()
    for name in names:
        path = inside(root, name)
        if not path.is_file():
            candidates = by_name.get(name, []) if Path(name).name == name else []
            if len(candidates) != 1:
                raise ValueError(f"Test filename {name!r}: found {len(candidates)} matches in {root}")
            path = inside(root, candidates[0].relative_to(root).as_posix())
        if path in resolved_paths:
            raise ValueError(f"Multiple template filenames point to {path}")
        resolved_paths.add(path)
        records.append(Record(path, name, -1))
    return records


def audit_splits(train: list[Record], val: list[Record],
                 test: list[Record] | None = None, *, verify_images: bool = True,
                 reject_training_overlap: bool = True) -> dict:
    """Detect exact file overlap using SHA-256; this is not a patient-level audit."""
    splits = {"train": train, "val": val}
    if test is not None:
        splits["test"] = test
    owners: dict[str, tuple[str, str, int]] = {}
    output = {"classes": list(CLASSES), "splits": {}, "warnings": [], "cross_split_duplicates": [],
              "overlap_check": "SHA-256 exact file duplicates; patient IDs unavailable"}
    for split, records in splits.items():
        fingerprint = hashlib.sha256()
        duplicate_count = 0
        for record in records:
            with record.path.open("rb") as handle:
                digest = hashlib.sha256(handle.read()).hexdigest()
            if digest in owners:
                other_split, other_name, other_label = owners[digest]
                if other_split != split:
                    detail = {"sha256": digest, "first_split": other_split, "first_filename": other_name,
                              "second_split": split, "second_filename": record.filename}
                    output["cross_split_duplicates"].append(detail)
                    if "train" in (other_split, split) and reject_training_overlap:
                        raise ValueError(f"Data overlap: {other_split}/{other_name} and {split}/{record.filename}; "
                                         "run prepare_data.py and pass its cleaned --train-csv")
                if other_label >= 0 and record.label >= 0 and other_label != record.label:
                    raise ValueError(f"Identical images have conflicting labels: {other_name} and {record.filename}")
                if other_split == split:
                    duplicate_count += 1
            owners.setdefault(digest, (split, record.filename, record.label))
            fingerprint.update(f"{record.filename}\t{record.label}\t{digest}\n".encode())
            if verify_images:
                with Image.open(record.path) as image:
                    image.verify()
        counts = Counter(r.label for r in records)
        output["splits"][split] = {
            "count": len(records), "fingerprint": fingerprint.hexdigest(),
            "class_counts": {name: counts[i] for i, name in enumerate(CLASSES)} if split != "test" else None,
            "duplicate_files_within_split": duplicate_count,
        }
        if len(records) != EXPECTED_COUNTS[split]:
            output["warnings"].append(f"{split}: {len(records)} images; spec expects {EXPECTED_COUNTS[split]}")
        if duplicate_count:
            output["warnings"].append(f"{split}: {duplicate_count} exact duplicate files within split")
    if output["cross_split_duplicates"]:
        output["warnings"].append(f"{len(output['cross_split_duplicates'])} cross-split duplicate pairs; inspect cross_split_duplicates")
    return output


class EqualizeRGB:
    def __call__(self, image: Image.Image) -> Image.Image:
        return ImageOps.equalize(image.convert("L")).convert("RGB")


def build_transform(size: int, augmentation: str = "none", equalize: bool = False) -> T.Compose:
    if size < 32:
        raise ValueError("image size must be at least 32")
    if augmentation not in {"none", "light"}:
        raise ValueError(f"Unknown augmentation: {augmentation}")
    steps = [EqualizeRGB()] if equalize else []
    steps += [T.Resize(round(size * 256 / 224)), T.CenterCrop(size)]
    if augmentation == "light":
        steps += [T.RandomAffine(degrees=7, translate=(0.04, 0.04), scale=(0.95, 1.05)),
                  T.ColorJitter(brightness=0.1, contrast=0.1)]
    steps += [T.ToTensor(), T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))]
    return T.Compose(steps)


class CXRDataset(Dataset):
    def __init__(self, records: list[Record], transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(record.path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, record.label, record.filename


def write_submission(sample_csv: Path, predictions, output: Path) -> None:
    names = read_template(sample_csv)
    predictions = np.asarray(predictions)
    if predictions.shape != (len(names),) or predictions.dtype.kind not in "iu":
        raise ValueError("Expected one integer class prediction per template row")
    if np.any((predictions < 0) | (predictions >= len(CLASSES))):
        raise ValueError("Class prediction is out of range")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(SUBMISSION_COLUMNS)
        for name, label in zip(names, predictions):
            writer.writerow([name, *(int(i == label) for i in range(len(CLASSES)))])
