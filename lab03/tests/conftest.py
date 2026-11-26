import csv
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import CLASSES, SUBMISSION_COLUMNS


@pytest.fixture
def tiny_data(tmp_path):
    """Synthetic images exercise I/O only; they are not course measurements."""
    rng = np.random.default_rng(113511103)
    root = tmp_path / "synthetic-data"
    for split in ("train", "val"):
        for name in CLASSES:
            folder = root / split / name
            folder.mkdir(parents=True)
            for index in range(2):
                pixels = rng.integers(0, 256, size=(72, 80), dtype=np.uint8)
                Image.fromarray(pixels).save(folder / f"{index}.png")
    test = root / "test"
    test.mkdir()
    names = ["z.png", "a.png", "m.png"]  # Deliberately not alphabetical.
    for name in names:
        Image.fromarray(rng.integers(0, 256, size=(75, 77), dtype=np.uint8)).save(test / name)
    sample = tmp_path / "sample.csv"
    with sample.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(SUBMISSION_COLUMNS)
        for name in names:
            writer.writerow([name, "", "", "", ""])
    return root, sample
