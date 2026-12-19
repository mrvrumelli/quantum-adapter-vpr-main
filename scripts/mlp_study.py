"""Run one pre-specified MLP experiment with the M08-A trainer and M07 caches."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import torch

from cosplace_vpr.extractor import sha256_file
from cosplace_vpr.mlp import MODELS, seeded_mlp
from cosplace_vpr.train_val import TRAIN_CACHE, VAL_CACHE
from cosplace_vpr.training import TrainConfig, fit

ROOT = Path("results/sf_xl/small/mlp_study")
ARCHIVE = Path("results/sf_xl/small/classical/m08a_final")
SEEDS = (42, 123, 456)


def read(path):
    return json.loads(path.read_text())


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def check_protocol(cfg):
    archive = read(ARCHIVE / "provenance.json")
    expected = dict(archive["common"]["training"], seed=cfg.seed)
    if cfg.seed not in SEEDS or any(expected[k] != v for k, v in asdict(cfg).items()):
        raise ValueError("Expected the archived M08-A configuration and seed roster")
    for split, cache in (("train", TRAIN_CACHE), ("val", VAL_CACHE)):
        for name, digest in archive["cache_sha256"][split].items():
            if sha256_file(cache / name) != digest:
                raise ValueError(f"Changed M07 cache {cache / name}")
    return archive


def check_draws(directory, seed, history):
    sampling = read(directory / "sampling_diagnostics.json")["semi-hard"]
    original = next(r for r in table(ARCHIVE / "sampling.csv") if int(r["seed"]) == seed)
    if any(str(sampling[key]) != original[key] for key in sampling):
        raise ValueError("Frozen sampling differs from M08-A")
    orders = {int(r["epoch"]): r for r in table(ARCHIVE / "ordering_digests.csv")
              if int(r["seed"]) == seed}
    for row in history[1:]:
        epoch = int(row["epoch"])
        if epoch in orders and row["triplets_sha256"] != orders[epoch]["triplets_sha256"]:
            raise ValueError(f"Triplets differ from M08-A at epoch {epoch}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("architecture", choices=MODELS)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cfg = TrainConfig(seed=args.seed)
    check_protocol(cfg)
    directory = args.root / "runs" / args.architecture / f"seed{cfg.seed}"
    model = seeded_mlp(args.architecture, cfg.seed)
    start = perf_counter()
    fit(model, directory, cfg)
    seconds = perf_counter() - start
    check_draws(directory, cfg.seed, table(directory / "training_history.csv"))
    record = {"fit_seconds": seconds, **{
        kind + "_sha256": sha256_file(directory / f"{kind}_checkpoint.pt")
        for kind in ("best", "final")}}
    with (directory / "verified.json").open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
