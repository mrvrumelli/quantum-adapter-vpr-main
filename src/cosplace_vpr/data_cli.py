"""Prepare, audit and inspect shared SF-XL Small data without training."""

import argparse
import json
from pathlib import Path
from zipfile import BadZipFile

from .evaluate import print_summary
from .extractor import sha256_file
from .leakage import audit_splits
from .sf_xl import RADIUS_M
from .train_val import (
    TRAIN_CACHE, TRAIN_ROOT, VAL_CACHE, VAL_RESULTS, VAL_ROOT,
    evaluate_validation, prepare_train, prepare_validation,
)
from .triplets import NEGATIVE_MIN_M, TripletDataset

ERRORS = (OSError, ValueError, KeyError, RuntimeError, BadZipFile, ImportError)


def _prepare_cli(training: bool, argv: list[str] | None) -> None:
    name = "Train" if training else "Validation"
    parser = argparse.ArgumentParser(description=f"Cache frozen SF-XL Small {name} descriptors.")
    parser.add_argument("--root", type=Path, default=TRAIN_ROOT if training else VAL_ROOT)
    parser.add_argument("--cache-dir", "--output", type=Path,
                        default=TRAIN_CACHE if training else VAL_CACHE)
    parser.add_argument("--device", default="cpu", help="cpu, mps, cuda or cuda:N")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)
    prepare = prepare_train if training else prepare_validation
    try:
        prepare(args.root, args.cache_dir, device=args.device, batch_size=args.batch_size,
                report=lambda line: print(line, flush=True))
    except ERRORS as exc:
        parser.error(str(exc))


def prepare_train_main(argv: list[str] | None = None) -> None:
    _prepare_cli(True, argv)


def prepare_val_main(argv: list[str] | None = None) -> None:
    _prepare_cli(False, argv)


def evaluate_val_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate frozen CosPlace on SF-XL Small Validation.")
    parser.add_argument("--cache-dir", "--prepared", type=Path, default=VAL_CACHE)
    parser.add_argument("--output", "--output-dir", type=Path, default=VAL_RESULTS)
    args = parser.parse_args(argv)
    try:
        metrics = evaluate_validation(args.cache_dir, args.output)
    except ERRORS as exc:
        parser.error(str(exc))
    print(f"Positive pairs {metrics['positive_pairs']:,}")
    print_summary(metrics, args.output)


def inspect_train_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Inspect cached training triplets without training.")
    parser.add_argument("--cache-dir", type=Path, default=TRAIN_CACHE)
    parser.add_argument("--positive-radius", type=float, default=RADIUS_M, help="Inclusive meters")
    parser.add_argument("--negative-min-distance", type=float, default=NEGATIVE_MIN_M,
                        help="Inclusive meters")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--examples", type=int, default=3)
    args = parser.parse_args(argv)
    if args.examples < 0:
        parser.error("examples must be nonnegative")
    try:
        dataset = TripletDataset(
            args.cache_dir, positive_radius=args.positive_radius,
            negative_min_distance=args.negative_min_distance, seed=args.seed, return_distances=True,
        )
        examples = []
        for i in range(min(args.examples, len(dataset))):
            sample = dataset[i]
            examples.append({k: sample[k].tolist() for k in ("indices", "distances_m")})
        report = {
            "prepared_manifest_sha256": sha256_file(args.cache_dir.expanduser() / "manifest.json"),
            **dataset.geography.summary(),
            "seed": args.seed,
            "examples": examples,
        }
        print(json.dumps(report, indent=2, allow_nan=False))
    except ERRORS as exc:
        parser.error(str(exc))


def audit_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Check raw Train, Validation and Test V1 JPEGs.")
    parser.add_argument("--root", type=Path, default=TRAIN_ROOT.parent)
    parser.add_argument("--output", type=Path, help="Optional JSON audit report")
    args = parser.parse_args(argv)
    try:
        report = audit_splits(args.root)
        text = json.dumps(report, indent=2, allow_nan=False)
        if args.output is not None:
            if args.output.suffix != ".json":
                parser.error("Choose a JSON file for the audit report")
            args.output.parent.mkdir(exist_ok=True, parents=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        print(text)
        if report["exact_duplicates"]:
            parser.error("Exact duplicate images detected. Review the split report before proceeding.")
    except ERRORS as exc:
        parser.error(str(exc))
