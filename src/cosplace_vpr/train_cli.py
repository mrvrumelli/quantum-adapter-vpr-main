"""Argument parsing for branch-owned training entry points."""

import argparse
import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .train_val import TRAIN_CACHE, VAL_CACHE
from .training import TrainConfig, fit, seed_all


def run_cli(factory, experiment: str, argv=None):
    parser = argparse.ArgumentParser(description=f"Train {experiment} from cached descriptors.")
    parser.add_argument("--train-dir", type=Path, default=TRAIN_CACHE)
    parser.add_argument("--val-dir", type=Path, default=VAL_CACHE)
    parser.add_argument("--output-root", type=Path,
                        default=Path("results/sf_xl/small/classical") / experiment)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true", help="Pause after a full first epoch")
    mode.add_argument("--resume", type=Path, help="Paused run directory, repeat its settings")
    defaults = asdict(TrainConfig())
    for name, value in defaults.items():
        choices = ("random", "semi-hard") if name == "strategy" else None
        parser.add_argument("--" + name.replace("_", "-"), type=type(value), default=value,
                            choices=choices, help=f"Default {value}")
    args = parser.parse_args(argv)
    try:
        cfg = TrainConfig(**{k: vars(args)[k] for k in defaults})
        fingerprint = hashlib.sha256(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest()[:10]
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run = args.resume or args.output_root / f"seed{cfg.seed}-{cfg.strategy}-{fingerprint}-{stamp}"
        seed_all(cfg.seed)
        fit(factory(alpha=cfg.alpha), run, cfg, train_dir=args.train_dir, val_dir=args.val_dir,
            resume=args.resume is not None, pilot=args.pilot)
    except (OSError, ValueError, FloatingPointError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))
