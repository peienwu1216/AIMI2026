"""Decode every image once into a grayscale uint8 square array for fast GPU-side training.

The labelled pool is the cleaned training manifest plus the full validation split.
Exact duplicate files (SHA-256) share a group id so cross-validation keeps them in one fold.
Test images are stored in the sample-CSV row order. No test labels exist or are used.

    python cache_images.py --size 512
"""
from __future__ import annotations

import argparse
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from data import read_labeled, read_test

BASE = Path(__file__).resolve().parent


RESIZE_MODES = ("stretch", "crop", "pad")
EQUALIZE_MODES = ("none", "he", "clahe")


def to_square(gray: Image.Image, size: int, resize: str) -> Image.Image:
    """stretch: whole image squashed to a square (default).
    crop: shorter side to size*256/224, then centre crop (the original TorchVision pipeline).
    pad: longer side to size, centred on a black square (letterbox, no distortion)."""
    if resize == "stretch":
        return gray.resize((size, size), Image.BICUBIC)
    w, h = gray.size
    if resize == "crop":
        short = round(size * 256 / 224)
        scale = short / min(w, h)
        gray = gray.resize((max(short, round(w * scale)), max(short, round(h * scale))), Image.BICUBIC)
        left, top = (gray.width - size) // 2, (gray.height - size) // 2
        return gray.crop((left, top, left + size, top + size))
    if resize == "pad":
        scale = size / max(w, h)
        gray = gray.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BICUBIC)
        canvas = Image.new("L", (size, size), 0)
        canvas.paste(gray, ((size - gray.width) // 2, (size - gray.height) // 2))
        return canvas
    raise ValueError(f"Unknown resize mode {resize!r}; use one of {RESIZE_MODES}")


def equalize_image(gray: Image.Image, mode: str) -> Image.Image:
    """Contrast normalisation at the original resolution, before resizing."""
    if mode == "none":
        return gray
    if mode == "he":
        return ImageOps.equalize(gray)
    if mode == "clahe":
        import cv2
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return Image.fromarray(clahe.apply(np.asarray(gray, dtype=np.uint8)))
    raise ValueError(f"Unknown equalization {mode!r}; use one of {EQUALIZE_MODES}")


def load(args):
    path, size, resize, equalize = args
    raw = Path(path).read_bytes()
    with Image.open(path) as image:
        gray = to_square(equalize_image(image.convert("L"), equalize), size, resize)
    return np.asarray(gray, dtype=np.uint8), hashlib.sha256(raw).hexdigest()


def decode(paths, size, workers, resize="stretch", equalize="none"):
    with Pool(workers) as pool:
        out = pool.map(load, [(str(p), size, resize, equalize) for p in paths], chunksize=16)
    return np.stack([o[0] for o in out]), [o[1] for o in out]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=BASE.parent / "_env" / "data")
    parser.add_argument("--train-csv", type=Path, default=None,
                        help="Default: <data-root>/prepared/train_data.csv")
    parser.add_argument("--sample-csv", type=Path, default=BASE / "test_data_sample.csv")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    root = args.data_root.resolve()
    train_csv = args.train_csv or root / "prepared" / "train_data.csv"
    out_dir = root / "cache"
    out_dir.mkdir(exist_ok=True)

    train = read_labeled(root / "train_images", train_csv)
    val = read_labeled(root / "val_images", root / "val_data.csv")
    test = read_test(root / "test_images", args.sample_csv)
    pool_records = train + val
    images, hashes = decode([r.path for r in pool_records], args.size, args.workers)
    group_of: dict[str, int] = {}
    groups = np.array([group_of.setdefault(h, len(group_of)) for h in hashes])
    np.savez(out_dir / f"pool_{args.size}.npz", images=images,
             labels=np.array([r.label for r in pool_records]),
             filenames=np.array([r.filename for r in pool_records]),
             split=np.array(["train"] * len(train) + ["val"] * len(val)), groups=groups)
    test_images, _ = decode([r.path for r in test], args.size, args.workers)
    np.savez(out_dir / f"test_{args.size}.npz", images=test_images,
             filenames=np.array([r.filename for r in test]))
    info = {"size": args.size, "resize": "grayscale, bicubic stretch to square (no crop)",
            "pool": len(pool_records), "train": len(train), "val": len(val), "test": len(test),
            "duplicate_groups_in_pool": int(len(groups) - len(group_of)),
            "train_manifest": str(train_csv)}
    (out_dir / f"cache_{args.size}.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
