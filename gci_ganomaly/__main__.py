"""Prepare, train and evaluate the offline GCI-GANomaly model."""

import argparse
import math
from pathlib import Path
import pickle

from .data import LABELS, SPLITS, prepare
from .pipeline import run_inference, train, write_json


def add_runtime(parser):
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=128)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    manifest = commands.add_parser("prepare", help="Build and validate a data manifest from a selection CSV")
    manifest.add_argument("selection", type=Path)
    manifest.add_argument("--output", type=Path, required=True)

    training = commands.add_parser("train", help="Train the model on the authentic training split")
    training.add_argument("manifest", type=Path)
    training.add_argument("--epochs", type=int, default=100)
    training.add_argument("--lr", type=float, default=0.0002)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--output-root", type=Path, default=Path("model_runs") / "train")
    training.add_argument("--validate", action="store_true",
                          help="Score validation each epoch, save best.pt by ROC AUC and plot curves")
    training.add_argument("--patience", type=int, default=0,
                          help="Stop after this many epochs without meaningful AUC improvement (0 disables early stopping, positive enables validation)")
    training.add_argument("--min-delta", type=float, default=0.005,
                          help="Minimum cumulative AUC gain to reset patience (default: 0.005)")
    add_runtime(training)

    for name in ("score", "evaluate"):
        inference = commands.add_parser(name, help="Score one split" if name == "score" else "Fit the threshold on validation and evaluate test")
        inference.add_argument("manifest", type=Path)
        inference.add_argument("checkpoint", type=Path)
        add_runtime(inference)
        if name == "score":
            inference.add_argument("--split", choices=SPLITS, default="test")
            inference.add_argument("--output", type=Path, required=True)
        else:
            inference.add_argument("--seed", type=int, default=42)
            inference.add_argument("--unbalanced-test", action="store_true", help="Use all test samples instead of matching class counts")
            inference.add_argument("--output-root", type=Path, default=Path("model_runs") / "evaluate")

    args = parser.parse_args()
    if getattr(args, "batch_size", 1) < 1:
        parser.error("--batch-size must be positive.")
    if not 0 <= getattr(args, "seed", 0) < 2**32:
        parser.error("--seed must be between 0 and 4294967295.")
    if args.command == "train" and (args.epochs < 1 or not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("--epochs and --lr must be finite and positive.")
    if args.command == "train":
        if args.patience < 0:
            parser.error("--patience must be zero or positive.")
        if not 0 <= args.min_delta <= 1:
            parser.error("--min-delta must be between 0 and 1.")
        if args.patience:
            args.validate = True

    try:
        if args.command == "prepare":
            data = prepare(args.selection.resolve())
            write_json(args.output, data)
            for split in SPLITS:
                labels = [sample["label"] for sample in data["samples"] if sample["split"] == split]
                counts = ", ".join(f"{labels.count(label)} {label}" for label in LABELS)
                print(f"{split}: {counts}")
            print(f"Manifest: {args.output}")
        elif args.command == "train":
            train(args)
        else:
            run_inference(args)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, pickle.UnpicklingError) as error:
        parser.exit(1, f"{args.command} failed: {error}\n")


if __name__ == "__main__":
    main()
