"""Lab03 command line entry point. Run `python main.py --help`."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
os.environ.setdefault("TORCH_HOME", str(BASE.parent / "_env" / "torch"))

from engine import check_data, evaluate_checkpoint, predict, summarize, train


def common(parser):
    parser.add_argument("--data-root", type=Path, default=BASE.parent / "_env" / "data")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)


def labeled(parser):
    parser.add_argument("--train-dir", help="Default: auto-detect train_images or train")
    parser.add_argument("--val-dir", help="Default: auto-detect val_images or val")
    parser.add_argument("--train-csv", type=Path, help="Optional CSV for flat training images")
    parser.add_argument("--val-csv", type=Path, help="Optional CSV for flat validation images")


def test_inputs(parser):
    parser.add_argument("--test-dir", help="Default: auto-detect test_images or test")
    parser.add_argument("--sample-csv", type=Path, default=BASE / "test_data_sample.csv")


def build_parser():
    parser = argparse.ArgumentParser(description="Lab03 four-class CXR classification")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="Verify images, classes, sample CSV and split overlap")
    common(check)
    labeled(check)
    test_inputs(check)
    check.add_argument("--strict-counts", action="store_true")
    check.add_argument("--output", type=Path)
    check.set_defaults(_handler=check_data)

    training = commands.add_parser("train", help="Train and select a checkpoint by validation macro-F1")
    common(training)
    labeled(training)
    training.add_argument("--run-dir", type=Path, required=True, help="New output directory; must not exist")
    training.add_argument("--model", choices=["resnet18", "resnet50"], default="resnet18")
    training.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    training.add_argument("--image-size", type=int, default=224)
    training.add_argument("--epochs", type=int, default=30)
    training.add_argument("--patience", type=int, default=8, help="Epochs without improvement; 0 disables early stopping")
    training.add_argument("--lr", type=float, default=0.001, help="Classifier head learning rate")
    training.add_argument("--backbone-lr-factor", type=float, default=0.1)
    training.add_argument("--weight-decay", type=float, default=0.0001)
    training.add_argument("--grad-clip", type=float, default=5.0)
    training.add_argument("--augmentation", choices=["none", "light"], default="none")
    training.add_argument("--equalize", action=argparse.BooleanOptionalAction, default=False)
    training.add_argument("--balance", choices=["none", "weighted_ce", "sampler"], default="none")
    training.add_argument("--class-weight-power", type=float, default=0.5)
    training.add_argument("--label-smoothing", type=float, default=0.0)
    training.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True, help="Mixed precision on CUDA only")
    training.add_argument("--verify-images", action=argparse.BooleanOptionalAction, default=True)
    training.add_argument("--strict-counts", action="store_true")
    training.set_defaults(_handler=train)

    evaluation = commands.add_parser("evaluate", help="Evaluate a saved checkpoint on labeled validation images")
    common(evaluation)
    evaluation.add_argument("--val-dir", help="Default: auto-detect val_images or val")
    evaluation.add_argument("--val-csv", type=Path)
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--output-dir", type=Path, required=True)
    evaluation.set_defaults(_handler=evaluate_checkpoint)

    prediction = commands.add_parser("predict", help="Export template-ordered, one-hot test predictions")
    common(prediction)
    test_inputs(prediction)
    prediction.add_argument("--checkpoint", type=Path, required=True)
    prediction.add_argument("--output", type=Path, required=True)
    prediction.set_defaults(_handler=predict)

    summary = commands.add_parser("summarize", help="Collect completed runs into a report table")
    summary.add_argument("--runs-dir", type=Path, default=BASE / "results")
    summary.add_argument("--output", type=Path, required=True)
    summary.set_defaults(_handler=summarize)
    return parser


def validate_args(args, parser):
    for key, value in vars(args).items():
        if isinstance(value, float) and not math.isfinite(value):
            parser.error(f"--{key.replace('_', '-')} must be finite")
    for key in ("threads", "batch_size", "epochs"):
        if hasattr(args, key) and getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    for key in ("workers", "patience", "weight_decay", "class_weight_power"):
        if hasattr(args, key) and getattr(args, key) < 0:
            parser.error(f"--{key.replace('_', '-')} must be nonnegative")
    if hasattr(args, "seed") and not 0 <= args.seed < 2**32:
        parser.error("--seed must be in [0, 2**32)")
    if args.command == "train":
        if args.image_size < 64:
            parser.error("--image-size must be at least 64 for training with batch normalization")
        if args.lr <= 0 or args.backbone_lr_factor <= 0 or args.grad_clip <= 0:
            parser.error("Learning rates and gradient clip must be positive")
        if not 0 <= args.label_smoothing < 1:
            parser.error("--label-smoothing must be in [0, 1)")


def resolve_layout(args):
    if not hasattr(args, "data_root"):
        return
    args.data_root = args.data_root.resolve()
    for split in ("train", "val", "test"):
        key = split + "_dir"
        if not hasattr(args, key):
            continue
        inferred = getattr(args, key) is None
        if inferred:
            candidates = (split + "_images", split)
            directory = next((name for name in candidates if (args.data_root / name).is_dir()), candidates[0])
            setattr(args, key, directory)
        manifest_key = split + "_csv"
        if inferred and hasattr(args, manifest_key) and getattr(args, manifest_key) is None:
            manifest = args.data_root / (split + "_data.csv")
            if manifest.is_file():
                setattr(args, manifest_key, manifest)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(args, parser)
    resolve_layout(args)
    args._handler(args)


if __name__ == "__main__":
    main()
