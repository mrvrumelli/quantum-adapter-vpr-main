"""Reconstruct ordered training draws and trace every change in frozen difficulty."""

import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
import torch

from cosplace_vpr.mining import FrozenPool, epoch_loader
from cosplace_vpr.positive_sampling import (
    ScheduledTriplets, difficulty, fingerprints, frozen_dots, probabilities, resample,
    validate_candidates,
)
from cosplace_vpr.training import TrainConfig
from cosplace_vpr.triplets import TripletDataset
from scripts.m09a_evaluate import check
from scripts.mlp_report import write_csv
from scripts.mlp_study import SEEDS, check_protocol, table
from scripts.positive_audit import ROOT, csv_file, load_pairs
from scripts.positive_study import RecordedPool


def replay(root, seed):
    torch.set_num_threads(4)
    cfg = TrainConfig(seed=seed)
    check_protocol(cfg)
    folder = root / "runs" / f"seed{seed}"
    rows = table(folder/"schedules.csv")
    d = load_pairs(root)
    data = TripletDataset(seed=seed)
    candidates = d["positive"]
    validate_candidates(data.geography, candidates)
    weights = {p: probabilities(p, d["distance"], d["cosine"]) for p in ("B", "C")}
    selector = RecordedPool(FrozenPool.build(data, cfg.pool_size, cfg.margin))
    transitions, cases = [], []
    labels = ("easy", "semi", "hard")
    for epoch in sorted({int(r["epoch"]) for r in rows}):
        original = torch.cat([b["indices"] for b in epoch_loader(
            data, selector, epoch, cfg.batch_size)]).numpy()
        a, old, n = original.T
        mined = np.array(selector.mined)
        neg = frozen_dots(data.descriptors, a, n)
        initial = frozen_dots(data.descriptors, a, old)
        before = difficulty(initial, neg, cfg.margin)
        for r in (r for r in rows if int(r["epoch"]) == epoch):
            p = r["policy"]
            ids = original if p == "A" else resample(original, candidates, weights[p], seed, epoch)
            ScheduledTriplets(data, ids, epoch)
            check(all(r[k] == v for k,v in fingerprints(ids).items()), "Order replay failed")
            if p == "A":
                continue
            pos = frozen_dots(data.descriptors, a, ids[:, 1])
            after = difficulty(pos, neg, cfg.margin)
            for source, mask in (("mined", mined), ("fallback", ~mined)):
                for previous in labels:
                    subset = mask & (before == previous)
                    transitions.append(dict(policy=p, seed=seed, epoch=epoch, source=source,
                                            previous=previous, **{
                                                k: int((subset & (after == k)).sum()) for k in labels}))
                for k in labels:
                    check(int((mask & (after == k)).sum()) == int(r[f"{source}_{k}"]),
                          "Difficulty mismatch")
            for i in np.flatnonzero((before == "semi") & (after != "semi")):
                cases.append((p, seed, epoch, "mined" if mined[i] else "fallback", a[i], old[i],
                              ids[i, 1], n[i], after[i], initial[i], pos[i], neg[i]))
        print("Replayed", seed, epoch, flush=True)
    with gzip.open(folder/"lost_semi.csv.gz", "rt") as f:
        logged = [(r["policy"], int(r["epoch"]), int(r["anchor"]), r["status"])
                  for r in csv.DictReader(f)]
    check(logged == [(r[0], r[2], int(r[4]), r[8]) for r in cases if r[3] == "mined"],
          "Mined case replay failed")
    out = root / "replay"
    out.mkdir(exist_ok=True)
    csv_file(out/f"lost_semi_{seed}.csv.gz",
             ["policy", "seed", "epoch", "source", "anchor", "original_positive", "positive",
              "negative", "status", "original_dot", "positive_dot", "negative_dot"], cases)
    write_csv(out/f"transitions_{seed}.csv", transitions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    args = parser.parse_args()
    replay(args.root, args.seed)
