"""Preview or sequentially execute controlled comparisons without a shell."""
from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent


def options_as_args(options):
    values = []
    for key, value in options.items():
        flag = key.replace("_", "-")
        if isinstance(value, bool):
            values.append(f"--{flag}" if value else f"--no-{flag}")
        else:
            values.extend([f"--{flag}", str(value)])
    return values


def build_commands(args):
    plan = json.loads(args.config.read_text())
    available = [experiment["name"] for experiment in plan["experiments"]]
    if len(set(available)) != len(available):
        raise ValueError("Experiment names must be unique")
    if args.only and set(args.only) - set(available):
        raise ValueError(f"Unknown experiments: {set(args.only) - set(available)}")
    reserved = {"command", "run_dir", "data_root", "train_dir", "val_dir", "train_csv", "val_csv", "seed", "device"}
    commands = []
    seeds = args.seeds if args.seeds is not None else plan["seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least one seed, with no duplicates")
    for experiment in plan["experiments"]:
        name = experiment["name"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
            raise ValueError(f"Invalid experiment name: {name!r}")
        if args.only and name not in args.only:
            continue
        options = {**plan["defaults"], **experiment["overrides"]}
        if reserved & options.keys():
            raise ValueError("Plan options cannot replace run directories, data paths, seeds or device")
        if args.epochs is not None:
            options["epochs"] = args.epochs
        if args.no_pretrained:
            options["pretrained"] = False
        for seed in seeds:
            run = args.results_dir.resolve() / f"{name}-s{seed}"
            cli = [sys.executable, str(BASE / "main.py"), "train", "--data-root", str(args.data_root.resolve()),
                   "--run-dir", str(run), "--seed", str(seed), "--device", args.device,
                   "--threads", str(args.threads), "--workers", str(args.workers)]
            for flag in ("train_dir", "val_dir", "train_csv", "val_csv"):
                if getattr(args, flag) is not None:
                    value = getattr(args, flag)
                    cli.extend(["--" + flag.replace("_", "-"), str(value.resolve()) if isinstance(value, Path) else value])
            cli += options_as_args(options)
            commands.append(cli)
    return commands


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=BASE / "configs" / "experiments.json")
    parser.add_argument("--data-root", type=Path, default=BASE.parent / "_env" / "data")
    parser.add_argument("--results-dir", type=Path, default=BASE / "results")
    parser.add_argument("--train-dir")
    parser.add_argument("--val-dir")
    parser.add_argument("--train-csv", type=Path)
    parser.add_argument("--val-csv", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--only", nargs="+", help="Experiment names from the plan")
    parser.add_argument("--epochs", type=int, help="Override epoch budget for every selected experiment")
    parser.add_argument("--no-pretrained", action="store_true", help="For offline pipeline tests")
    parser.add_argument("--execute", action="store_true", help="Execute the printed plan; otherwise preview only")
    args = parser.parse_args(argv)
    commands = build_commands(args)
    # Validate every command before launching any experiment.
    from main import build_parser, validate_args
    training_parser = build_parser()
    for command in commands:
        parsed = training_parser.parse_args(command[2:])
        validate_args(parsed, training_parser)
        if args.execute and parsed.run_dir.exists():
            raise FileExistsError(f"Run directory already exists: {parsed.run_dir}; choose a fresh --results-dir")
        print(shlex.join(command), flush=True)
    print(f"{len(commands)} runs; " + ("execution starting" if args.execute else "preview only (add --execute to train)"), flush=True)
    if args.execute:
        for command in commands:
            subprocess.run(command, check=True, cwd=BASE)


if __name__ == "__main__":
    main()
