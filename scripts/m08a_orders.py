"""Rebuild M07 draws, checking row identity, batch order and coverage against every run."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from cosplace_vpr.extractor import sha256_file
from cosplace_vpr.mining import FrozenPool, epoch_loader, update_fingerprint
from cosplace_vpr.triplets import TripletDataset

ROOT = Path("results/sf_xl/small/classical")


def replay(runs, output):
    if torch.get_num_threads() != 4:
        raise ValueError("Set OMP_NUM_THREADS=4")
    reference = json.loads((ROOT / "m08a/provenance.json").read_text())
    for split, files in reference["cache_sha256"].items():
        for name, sha in files.items():
            path = Path("cache/sf_xl/small") / split / name
            if sha256_file(path) != sha:
                raise ValueError(f"Changed cache file {path}")
    pool = None
    records = []
    for seed in (42, 123, 456):
        group = [run for run in runs if run["seed"] == seed]
        if sorted(r["architecture"] for r in group) != ["global", "large", "small"]:
            raise ValueError("Incomplete seed group")
        if not all(r["sampling"] == group[0]["sampling"] for r in group):
            raise ValueError("Frozen sampling diagnostics differ")
        dataset = TripletDataset(seed=seed)
        if pool is None:
            pool = FrozenPool.build(dataset, 128, 0.2)
        for epoch in range(1, max(len(r["history"]) for r in group)):
            triplets = hashlib.sha256()
            order = hashlib.sha256()
            anchors = []
            for batch in epoch_loader(dataset, pool, epoch, 256):
                ids = batch["indices"]
                update_fingerprint(triplets, ids)
                update_fingerprint(order, ids[:, 0])
                anchors.append(ids[:, 0].numpy())
            if not np.array_equal(np.sort(np.concatenate(anchors)), dataset.geography.eligible):
                raise ValueError("Missing or repeated anchor")
            replayed = {"triplets_sha256": triplets.hexdigest(), **pool.stats()}
            if epoch == 1 and triplets.hexdigest() != group[0]["sampling"]["semi-hard"]["triplets_sha256"]:
                raise ValueError("Frozen sampling mismatch")
            branches = []
            for run in group:
                if epoch >= len(run["history"]):
                    continue
                row = run["history"][epoch]
                if not all(row[key] == value for key, value in replayed.items()):
                    raise ValueError(f"Replay mismatch for {run['architecture']} {seed} {epoch}")
                branches.append(run["architecture"])
            records.append({"seed": seed, "epoch": epoch, "verified_branches": "+".join(branches),
                            "anchor_order_sha256": order.hexdigest(), **replayed})
        print("Verified ordered draws", seed, "through epoch", epoch, flush=True)
    output.write_text(json.dumps(records, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    folder = parser.parse_args().audit
    runs = [r for name in ("global", "large", "small")
            for r in json.loads((folder / f"{name}.json").read_text())["runs"]]
    replay(runs, folder / "orders.json")
