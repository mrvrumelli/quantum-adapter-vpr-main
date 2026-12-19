"""Isolated static mining experiments on Small Train and Small Validation."""

import argparse
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import resource
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from cosplace_vpr.extractor import sha256_file
from cosplace_vpr.mining import FrozenPool, distribution
from cosplace_vpr.train_val import TRAIN_CACHE, load_validation
from cosplace_vpr.evaluate import evaluate_descriptors
from cosplace_vpr.training import (
    TrainConfig, _save_epoch, _scores, describe_run, load_checkpoint, seed_all, select_epoch,
    train_epoch, validate_adapter, warnings_for,
)
from scripts.m09a_evaluate import adapter_source, check_architecture, load_plan
from cosplace_vpr.triplets import TripletDataset
from cosplace_vpr.static_mining import candidate_masks, policy

ROOT = Path("build/mining-study")
ARCHIVE = Path("results/sf_xl/small/classical/m08a_final")
SEEDS = (42, 123, 456)
DEFAULT = TrainConfig()


def save_json(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def peak_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


def build_pool(root, k):
    """One exact frozen search per requested k, shared across seeds and models."""
    data = TripletDataset()
    if not 0 < k < len(data.descriptors):
        raise ValueError("Pool size must be positive and smaller than the training split")
    folder = root / "pools" / str(k)
    folder.mkdir(exist_ok=False, parents=True)
    start = perf_counter()
    pool = FrozenPool.build(data, k, DEFAULT.margin)
    meta = dict(pool_size=k, margin=pool.margin, train_manifest=sha256_file(TRAIN_CACHE / "manifest.json"),
                build_seconds=perf_counter()-start, peak_process_mib=peak_mib(),
                pool_mib=(pool.indices.nbytes + pool.similarities.nbytes)/2**20)
    for key in ("indices", "similarities"):
        path = folder / f"{key}.npy"
        np.save(path, getattr(pool, key))
        meta[key + "_sha256"] = sha256_file(path)
    save_json(folder / "pool.json", meta)
    print(meta, flush=True)


def load_pool(root, k):
    folder = root / "pools" / str(k)
    meta = json.loads((folder / "pool.json").read_text())
    if (meta["pool_size"] != k or meta["margin"] != DEFAULT.margin
            or meta["train_manifest"] != sha256_file(TRAIN_CACHE / "manifest.json")):
        raise ValueError("Frozen mining pool configuration or training cache changed")
    arrays = []
    for key in ("indices", "similarities"):
        path = folder / f"{key}.npy"
        if sha256_file(path) != meta[key + "_sha256"]:
            raise ValueError(f"Pool digest mismatch for {path}")
        arrays.append(np.load(path, mmap_mode="r"))
    return FrozenPool(*arrays, meta["margin"]), meta


class TracedTriplets(TripletDataset):
    """Trace actual M07 draws in loader order (the archived loader uses zero workers)."""

    def set_epoch(self, epoch):
        super().set_epoch(epoch)
        self.trace = np.empty((len(self), 3), dtype="<i8")
        self.cursor = 0

    def __getitem__(self, item):
        sample = super().__getitem__(item)
        self.trace[self.cursor] = sample["indices"].numpy()
        self.cursor += 1
        return sample

    def audit(self, row):
        if self.cursor != len(self) or not np.array_equal(
                np.sort(self.trace[:, 0]), self.geography.eligible):
            raise ValueError("Incomplete anchor coverage")
        for key, width in (("triplets_sha256", 3), ("anchor_positive_sha256", 2),
                           ("anchor_order_sha256", 1)):
            digest = hashlib.sha256(self.trace[:, :width].tobytes()).hexdigest()
            if key in row and row[key] != digest:
                raise ValueError(f"Trace mismatch for {key}")
            row[key] = digest


def candidate_summary(data, pool):
    """Audit the available classes independently of which negative was drawn."""
    chunks = []
    for start in range(0, len(data), 256):
        a, p = data.trace[start:start+256, :2].T.copy()
        pos = (data.descriptors[a] * data.descriptors[p]).sum(1).numpy()
        scores = pool.similarities[a]
        valid, semi, hard = candidate_masks(scores, pos[:, None], pool.margin)
        best = scores.argmax(1)
        n = pool.indices[a, best]
        dist = np.linalg.norm(data.geography.utms[a] - data.geography.utms[n], axis=1)
        chunks.append(np.column_stack((valid.sum(1), semi.sum(1), hard.sum(1),
                                       a, p, n, pos, scores.max(1), dist)))
    counts = np.concatenate(chunks)
    valid, semi, hard = counts[:, :3].T
    out = {}
    for key, x in (("valid", valid), ("semi", semi), ("hard", hard),
                   ("easy", valid - semi - hard)):
        out.update({f"{key}_total": int(x.sum()), f"{key}_mean": float(x.mean()),
                    f"{key}_anchors": int((x > 0).sum()),
                    f"{key}_median": float(np.median(x)), f"{key}_p95": float(np.percentile(x, 95))})
    rows = counts[hard > 0, 3:]
    out.update(no_valid=int((valid == 0).sum()),
               easy_only=int(((valid > 0) & (semi + hard == 0)).sum()),
               hard_without_semi=int(((hard > 0) & (semi == 0)).sum()),
               both_classes=int(((hard > 0) & (semi > 0)).sum()),
               hardest_within_75m=int((rows[:, 5] < 75).sum()),
               hardest_ge_090=int((rows[:, 4] >= .9).sum()))
    examples = []
    seen = set()
    for a, p, n, pos, neg, dist in rows[np.argsort(-rows[:, 4], kind="stable")]:
        key = tuple(sorted((int(a), int(n))))
        if key not in seen:
            examples.append(dict(anchor=int(a), positive=int(p), negative=int(n),
                                 pos_cos=pos, neg_cos=neg, distance_m=dist))
            seen.add(key)
            if len(examples) == 10:
                break
    return out, examples


def diagnose(root, k, strategy, fractions, label):
    pool, meta = load_pool(root, k)
    selector = policy(pool, strategy, **fractions)
    data = TracedTriplets()
    archive = {int(r["seed"]): r for r in read_csv(ARCHIVE / "sampling.csv")}
    folder = root / "sampling" / label
    folder.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in SEEDS:
        data.seed = seed
        seed_all(seed)
        start = perf_counter()
        stats = distribution(data, selector, DEFAULT.margin, DEFAULT.batch_size)
        seconds = perf_counter() - start
        data.audit(stats)
        ref = archive[seed]
        if stats["anchor_positive_sha256"] != ref["anchor_positive_sha256"]:
            raise ValueError("Ordered positives differ from M08-A")
        if k == 128 and strategy == "semi-hard" and any(
                str(stats[key]) != ref[key] for key in ref if key != "seed"):
            raise ValueError("Failed to reproduce M08-A sampling")
        counts, examples = candidate_summary(data, pool)
        if seed == SEEDS[0]:
            write_csv(folder / "extremes.csv", examples)
        rows.append(dict(variant=label, seed=seed, strategy=strategy, **fractions, **stats,
                         **counts, sampling_seconds=seconds, peak_process_mib=peak_mib()))
        print(label, seed, stats["active_ratio"], stats["fallback_ratio"], counts, flush=True)
    save_json(folder / "config.json", dict(strategy=strategy, fractions=fractions, pool=meta))
    write_csv(folder / "sampling.csv", rows)


def fresh_model(item):
    # Only the source and architecture helpers are used. Training starts from zero.
    with TemporaryDirectory() as tmp:
        factory = adapter_source(item, Path(tmp))
        model = factory(alpha=DEFAULT.alpha).cpu().float()
    check_architecture(model, item)
    if any(torch.count_nonzero(p) for p in model.parameters()):
        raise ValueError("Adapter must be zero initialized")
    return model


def transitions(reference, ranks):
    return dict(corrected=int(((reference != 1) & (ranks == 1)).sum()),
                broken=int(((reference == 1) & (ranks != 1)).sum()))


def train(root, label, architecture, seed):
    sample_dir = root / "sampling" / label
    diagnostic = json.loads((sample_dir / "config.json").read_text())
    first = next(r for r in read_csv(sample_dir / "sampling.csv") if int(r["seed"]) == seed)
    k = diagnostic["pool"]["pool_size"]
    pool, pool_info = load_pool(root, k)
    if pool_info != diagnostic["pool"]:
        raise ValueError("Sampling pool changed after diagnostics")
    strategy = diagnostic["strategy"]
    selector = policy(pool, strategy, **diagnostic["fractions"])
    item = next(i for i in load_plan() if i["architecture"] == architecture and i["seed"] == seed)
    cfg = replace(DEFAULT, seed=seed, pool_size=k)
    seed_all(seed)
    model = fresh_model(item)
    data = TracedTriplets(seed=seed)
    val = load_validation()
    meta = describe_run(model, cfg, pool_info["train_manifest"], val, torch.device("cpu"))
    if (meta["training"] != dict(item["training"], pool_size=k) or
            any(meta[key] != item[key] for key in ("train_manifest_sha256",
                "validation_manifest_sha256", "cosplace_checkpoint_sha256"))):
        raise ValueError("Training settings or data differ from M08-A")
    meta["training"]["strategy"] = strategy
    meta["mining"].update(strategy=strategy, **diagnostic["fractions"])
    meta.update(variant=label, adapter_commit=item["source_git_commit"], pool=pool_info,
                eligible_anchors=len(data), validation_counts=[len(val.database), len(val.queries),
                                                              len(val.truth.indices)])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    directory = root / "runs" / architecture / label / str(seed)
    directory.mkdir(parents=True, exist_ok=False)
    save_json(directory / "config.json", meta)
    reference, _, truth = evaluate_descriptors(val)
    baseline = truth.first_ranks
    orders = {int(r["epoch"]): r["anchor_order_sha256"]
              for r in read_csv(ARCHIVE / "ordering_digests.csv") if int(r["seed"]) == seed}
    history = []
    print(directory, flush=True)
    for epoch in range(cfg.max_epochs + 1):
        if epoch:
            row = train_epoch(model, data, optimizer, selector, epoch, cfg)
            data.audit(row)
            if epoch in orders and row["anchor_order_sha256"] != orders[epoch]:
                raise ValueError("Different anchor permutation from M08-A")
            if epoch == 1 and row["triplets_sha256"] != first["triplets_sha256"]:
                raise ValueError("Training differs from diagnostic")
        else:
            row = dict(weight_norm=0.)
        metrics, ranks = validate_adapter(model, val, cfg)
        if epoch == 0 and (metrics["max_descriptor_change"] > 1e-6 or
                           not np.array_equal(baseline, ranks) or
                           any(metrics[m] != v for m, v in _scores(reference).items())):
            raise ValueError("Epoch zero failed frozen equivalence")
        row.update(epoch=epoch, **metrics, **transitions(baseline, ranks))
        history.append(row)
        row["warnings"] = warnings_for(row, history[0])
        best, stop = select_epoch(history, cfg.patience)
        status = "early_stopped" if stop else "max_epochs" if epoch == cfg.max_epochs else "running"
        _save_epoch(directory, model, optimizer, meta, history, status)
        if status != "running":
            break
    state = load_checkpoint(directory / "best_checkpoint.pt", model)
    replay, ranks = validate_adapter(model, val, cfg)
    if (state["epoch"] != best["epoch"] or any(best[m] != replay[m] for m in _scores(reference))
            or any(best[m] != v for m, v in transitions(baseline, ranks).items())):
        raise ValueError("Selected checkpoint failed validation replay")
    save_json(directory / "verified.json", dict(
        best_sha256=sha256_file(directory / "best_checkpoint.pt"),
        final_sha256=sha256_file(directory / "final_checkpoint.pt"),
        best_epoch=state["epoch"], peak_process_mib=peak_mib()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    commands = parser.add_subparsers(dest="action", required=True)
    build = commands.add_parser("pool")
    build.add_argument("k", type=int)
    sample = commands.add_parser("sample")
    sample.add_argument("k", type=int)
    sample.add_argument("strategy", choices=["semi-hard", "mixed"])
    sample.add_argument("--hard-fraction", type=float)
    sample.add_argument("--random-fraction", type=float)
    run = commands.add_parser("train")
    run.add_argument("architecture", choices=["small", "large", "global"])
    run.add_argument("seed", type=int, choices=SEEDS)
    run.add_argument("labels", nargs="+", help="Variant names printed by sample")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.action == "pool":
        build_pool(args.root, args.k)
    elif args.action == "sample":
        label = f"{args.strategy}-{args.k}"
        fractions = {}
        if args.strategy == "mixed":
            h = .25 if args.hard_fraction is None else args.hard_fraction
            r = 0. if args.random_fraction is None else args.random_fraction
            fractions = dict(hard_fraction=h, random_fraction=r)
            if (h, r) != (.25, 0.):
                label += f"-h{h}-r{r}"
        elif args.hard_fraction is not None or args.random_fraction is not None:
            parser.error("Fractions apply only to mixed mining")
        diagnose(args.root, args.k, args.strategy, fractions, label)
    else:
        for label in args.labels:
            if Path(label).name != label or label in ("", ".."):
                parser.error("Expected a sampling variant name")
            train(args.root, label, args.architecture, args.seed)


if __name__ == "__main__":
    main()
