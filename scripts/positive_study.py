"""Small Linear on matched M08-A schedules with positive-only interventions."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from cosplace_vpr.evaluate import evaluate_descriptors
from cosplace_vpr.extractor import sha256_file
from cosplace_vpr.mining import FrozenPool, epoch_loader
from cosplace_vpr.positive_sampling import (
    ScheduledTriplets, difficulty, fingerprints, frozen_dots, probabilities, resample,
    slots, validate_candidates,
)
from cosplace_vpr.train_val import load_validation
from cosplace_vpr.training import (
    TrainConfig, _save_epoch, describe_run, seed_all, select_epoch, train_epoch,
    validate_adapter, warnings_for,
)
from cosplace_vpr.triplets import TripletDataset
from scripts.m09a_evaluate import METRICS, adapter_source, check, check_architecture, load_plan
from scripts.mlp_report import changes, write_csv
from scripts.mlp_study import ARCHIVE, SEEDS, check_protocol, read, table
from scripts.positive_audit import ROOT, csv_file, load_pairs, save_json


def small_item(seed):
    return next(i for i in load_plan() if i["architecture"] == "small" and i["seed"] == seed)


class RecordedPool:
    """Observe the original fallback decisions without consuming any extra RNG."""

    def __init__(self, pool):
        self.pool = pool
        self.mined = []

    def reset_counts(self):
        self.pool.reset_counts()
        self.mined.clear()

    def __call__(self, *args):
        count = self.pool.available
        result = self.pool(*args)
        self.mined.append(self.pool.available > count)
        return result


def selection_stats(policy, data, epoch, ids, original, d, neg, mined, margin):
    a, p, n = ids.T
    check(np.array_equal(ids[:, ::2], original[:, ::2]), "Unmatched anchor or negative")
    indexes = (a, slots(ids, d["positive"]))
    pos = frozen_dots(data.descriptors, a, p)
    status = difficulty(pos, neg, margin)
    if policy == "A":
        check((status[mined] == "semi").all(), "Original miner criterion differs")
    row = dict(policy=policy, seed=data.seed, epoch=epoch, **fingerprints(ids),
               draws=len(a), changed=int((p != original[:, 1]).sum()),
               mean_frozen_cosine=float(d["cosine"][indexes].mean()),
               mean_distance_m=float(d["distance"][indexes].mean()))
    for name, mask in (("mined", mined), ("fallback", ~mined)):
        for kind in ("semi", "easy", "hard"):
            row[f"{name}_{kind}"] = int((mask & (status == kind)).sum())
    for name, size in (("rank", 9), ("geo_rank", 9), ("decile", 10)):
        counts = np.bincount(d[name][indexes], minlength=size+1)
        row.update({f"{name}_{i}": int(counts[i]) for i in range(1, size+1)})
    lost = mined & (status != "semi")
    cases = [(policy, data.seed, epoch, int(a[i]), int(original[i, 1]), int(p[i]), int(n[i]),
              status[i], float(pos[i]), float(neg[i])) for i in np.flatnonzero(lost)]
    return row, cases


class Run:
    def __init__(self, directory, policy, cfg, archive, audit, val, frozen):
        seed_all(cfg.seed)
        item = small_item(cfg.seed)
        with TemporaryDirectory() as tmp:
            self.model = adapter_source(item, Path(tmp))(alpha=cfg.alpha)
        check_architecture(self.model, item)
        check(all(not torch.count_nonzero(p) for p in self.model.parameters()), "Expected zero weights")
        self.directory = directory / policy
        self.directory.mkdir()
        self.policy = policy
        self.cfg = cfg
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.learning_rate,
                                           weight_decay=cfg.weight_decay)
        meta = describe_run(self.model, cfg, audit["train_sha256"]["manifest.json"],
                            val, torch.device("cpu"))
        meta.update(positive_policy=policy, adapter_commit=item["source_git_commit"],
                    pairs_sha256=audit["pairs_sha256"], negative_schedule="M08-A uniform positive",
                    eligible_anchors=59650, validation_counts=[len(val.database), len(val.queries),
                                                              len(val.truth.indices)])
        for k in ("mining", "train_manifest_sha256", "validation_manifest_sha256",
                  "cosplace_checkpoint_sha256", "eligible_anchors", "validation_counts"):
            check(meta[k] == archive["common"][k], f"Changed {k}")
        check(meta["training"] == item["training"], "Training settings changed")
        self.meta = meta
        save_json(self.directory / "config.json", meta)
        initial, ranks = validate_adapter(self.model, val, cfg)
        check(initial["max_descriptor_change"] <= 1e-6 and np.array_equal(ranks, frozen)
              and all(initial[m] == archive["baseline"][m] for m in METRICS), "Identity failed")
        self.history = [dict(initial, epoch=0, weight_norm=0., corrected=0, broken=0, warnings=[])]
        self.status = "running"
        self.save()

    def save(self):
        print(self.policy, end=" ", flush=True)
        _save_epoch(self.directory, self.model, self.optimizer, self.meta, self.history, self.status)
        if self.status != "running":
            save_json(self.directory / "verified.json", {
                k+"_sha256": sha256_file(self.directory / f"{k}_checkpoint.pt")
                for k in ("best", "final")})

    def step(self, replay, schedule, val, frozen):
        epoch = schedule["epoch"]
        row = train_epoch(self.model, replay, self.optimizer, None, epoch, self.cfg)
        check(row["triplets_sha256"] == schedule["triplets_sha256"], "Trainer replay mismatch")
        metrics, ranks = validate_adapter(self.model, val, self.cfg)
        row.update(epoch=epoch, **metrics, **changes(frozen, ranks))
        row["warnings"] = warnings_for(row, self.history[0])
        self.history.append(row)
        _, stop = select_epoch(self.history, self.cfg.patience)
        if stop:
            self.status = "early_stopped"
        elif epoch == self.cfg.max_epochs:
            self.status = "max_epochs"
        self.save()


def run(root, seed):
    start = perf_counter()
    torch.set_num_threads(4)
    cfg = TrainConfig(seed=seed)
    archive = check_protocol(cfg)
    audit = read(root / "audit/search.json")
    check(audit["train_sha256"] == archive["cache_sha256"]["train"], "Different audit cache")
    d = load_pairs(root)
    cuts = np.quantile(d["cosine"], np.arange(1, 10)/10)
    d["decile"] = np.searchsorted(cuts, d["cosine"]) + 1
    data = TripletDataset(seed=seed)
    validate_candidates(data.geography, d["positive"])
    check(data.geography.summary() == audit["geometry"] and len(data) == 59650, "Unexpected geography")
    orders = {int(r["epoch"]): r for r in table(ARCHIVE/"ordering_digests.csv")
              if int(r["seed"]) == seed}
    last_a = max(int(r["epoch"]) for r in table(ARCHIVE/"epoch_metrics.csv")
                 if r["architecture"] == "small" and int(r["seed"]) == seed)
    directory = root / "runs" / f"seed{seed}"
    directory.mkdir(parents=True, exist_ok=False)
    val = load_validation()
    _, _, truth = evaluate_descriptors(val)
    frozen = truth.first_ranks
    weights = {p: probabilities(p, d["distance"], d["cosine"]) for p in ("B", "C")}
    runs = {p: Run(directory, p, cfg, archive, audit, val, frozen) for p in weights}
    before = perf_counter()
    selector = RecordedPool(FrozenPool.build(data, cfg.pool_size, cfg.margin))
    pool_seconds = perf_counter() - before
    schedules, losses = [], []
    for epoch in range(1, cfg.max_epochs+1):
        active = [p for p, r in runs.items() if r.status == "running"]
        if not active and epoch > last_a:
            break
        before = perf_counter()
        original = torch.cat([b["indices"] for b in epoch_loader(
            data, selector, epoch, cfg.batch_size)]).numpy()
        schedule_seconds = perf_counter() - before
        mined = np.array(selector.mined)
        neg = frozen_dots(data.descriptors, original[:, 0], original[:, 2])
        for p in ["A", *active]:
            before = perf_counter()
            ids = original if p == "A" else resample(original, d["positive"], weights[p], seed, epoch)
            replay = ScheduledTriplets(data, ids, epoch)
            elapsed = perf_counter() - before
            row, cases = selection_stats(p, data, epoch, ids, original, d, neg, mined, cfg.margin)
            row.update(schedule_seconds=schedule_seconds, prepare_policy_seconds=elapsed,
                       archived_order=epoch in orders, trained=p != "A" or epoch <= last_a)
            schedules.append(row)
            losses.extend(cases)
            if p == "A":
                if epoch in orders:
                    keys = ("anchor_order_sha256", "triplets_sha256")
                    check(all(row[k] == orders[epoch][k] for k in keys)
                          and all(str(v) == orders[epoch][k] for k,v in selector.pool.stats().items()),
                          f"M08-A order or miner mismatch at epoch {epoch}")
            else:
                runs[p].step(replay, row, val, frozen)
    write_csv(directory/"schedules.csv", schedules)
    csv_file(directory/"lost_semi.csv.gz",
             ["policy", "seed", "epoch", "anchor", "original_positive", "positive", "negative",
              "status", "positive_dot", "negative_dot"], losses)
    save_json(directory/"timing.json", dict(pool_seconds=pool_seconds, total_seconds=perf_counter()-start,
                                            decile_upper_bounds=cuts.tolist()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    args = parser.parse_args()
    run(args.root, args.seed)
