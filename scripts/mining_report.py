"""Audit matched runs and export validation-only tables. Never select on a test split."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import torch
from scipy.stats import t

from cosplace_vpr.extractor import sha256_file
from cosplace_vpr.mining import epoch_loader
from cosplace_vpr.train_val import load_validation
from cosplace_vpr.training import load_checkpoint, select_epoch, validate_adapter
from scripts.m09a_evaluate import METRICS, adapter_source, load_frozen, load_plan
from scripts.mining_study import (
    ARCHIVE, DEFAULT, ROOT, SEEDS, TracedTriplets, fresh_model, load_pool, read_csv, save_json,
    transitions, write_csv,
)

ARCHIVED = "archived-128"
OBSERVATIONS = (*METRICS, "train_loss", "active_ratio", "corrected", "broken",
                "original_adapted_cosine", "effective_rank", "residual_norm",
                "scaled_residual_norm", "train_seconds", "validation_seconds", "stop_epoch")
SAMPLING = ("active_ratio", "easy_ratio", "semi_hard_ratio", "hard_ratio", "fallback_ratio",
            "mean_loss", "positive_similarity", "negative_similarity", "valid_mean", "easy_mean",
            "semi_mean", "hard_mean", "semi_anchors", "hard_anchors", "hard_without_semi",
            "both_classes", "easy_only", "no_valid", "hardest_ge_090", "hardest_within_75m",
            "sampling_seconds", "peak_process_mib")


def read(path):
    return json.loads(path.read_text())


def replay_draws(root, seed):
    """Recover ordered positive fingerprints missing from the archived later epochs."""
    data = TracedTriplets(seed=seed)
    original, _ = load_pool(root, 128)
    rows = []
    for ref in read_csv(ARCHIVE / "ordering_digests.csv"):
        if int(ref["seed"]) != seed:
            continue
        epoch = int(ref["epoch"])
        for _ in epoch_loader(data, original, epoch, DEFAULT.batch_size):
            pass
        row = dict(seed=seed, epoch=epoch, anchor_order_sha256=ref["anchor_order_sha256"],
                   triplets_sha256=ref["triplets_sha256"])
        data.audit(row)
        rows.append(row)
    write_csv(root / f"replayed-{seed}.csv", rows)
    print(f"Matched {len(rows)} archived epochs for seed {seed}", flush=True)


def aggregate(rows, fields, baseline=None):
    """Use paired training seeds as replicates. Intervals describe seed variation only."""
    group = {int(r["seed"]): r for r in rows}
    if set(group) != set(SEEDS) or len(rows) != len(SEEDS):
        raise ValueError("Expected exactly one row per seed")
    for key in fields:
        values = [float(group[s][key]) for s in SEEDS]
        result = dict(metric=key, mean=mean(values), sd=stdev(values))
        if baseline is not None:
            diffs = [v - float(baseline[s][key]) for v, s in zip(values, SEEDS)]
            delta, sd = mean(diffs), stdev(diffs)
            half = float(t.ppf(.975, len(diffs) - 1)) * sd / len(diffs)**.5
            result.update(delta_mean=delta, delta_sd=sd, delta_low=delta-half, delta_high=delta+half,
                          increased=sum(d > 0 for d in diffs), tied=sum(d == 0 for d in diffs))
        yield result


def qualifies(comparison):
    stats = {r["metric"]: r for r in comparison}
    # Allow roundoff in the mean of percentage differences that cancel exactly.
    return (stats["recall_1"]["delta_mean"] > 1e-10 and stats["recall_1"]["increased"] >= 2
            and all(stats[f"recall_{k}"]["delta_mean"] >= -1e-10 for k in (5, 10)))


def archived_rows():
    epochs = {(r["architecture"], r["seed"], r["epoch"]): r
              for r in read_csv(ARCHIVE / "epoch_metrics.csv")}
    counts = {(r["architecture"], r["seed"]): r
              for r in read_csv(ARCHIVE / "query_level_analysis.csv")}
    rows = {}
    for orig in read_csv(ARCHIVE / "per_seed_results.csv"):
        key = orig["architecture"], orig["seed"]
        epoch = epochs[(*key, orig["epoch"])]
        row = dict(orig, **{k: epoch[k] for k in ("train_loss", "active_ratio")},
                   **{k: counts[key][k] for k in ("corrected", "broken")})
        rows[(key[0], int(key[1]))] = row
    return rows


def replay_archive(item, val):
    # Archives can be shared as CSVs without the local, ignored weights.
    if not Path(item["checkpoint_path"]).is_file():
        return None
    with TemporaryDirectory() as tmp:
        model, _ = load_frozen(item, adapter_source(item, Path(tmp)))
    metrics, ranks = validate_adapter(model, val, DEFAULT)
    if {m: metrics[m] for m in METRICS} != item["best_validation_metrics"]:
        raise ValueError("Archived selection failed validation replay")
    return ranks


def check_run(directory, item, val, ref, pair_hashes, triplet_hashes):
    config = read(directory / "config.json")
    if (config["adapter_commit"] != item["source_git_commit"]
            or config["training"]["seed"] != item["seed"]
            or config["variant"] != directory.parent.name
            or config["validation_manifest_sha256"] != val.manifest_hash):
        raise ValueError(f"Unexpected run identity in {directory}")
    verified = read(directory / "verified.json")
    for kind in ("best", "final"):
        if sha256_file(directory / f"{kind}_checkpoint.pt") != verified[f"{kind}_sha256"]:
            raise ValueError(f"Changed checkpoint in {directory}")
    model = fresh_model(item)
    state = load_checkpoint(directory / "final_checkpoint.pt", model)
    history = state["history"]
    best, stopped = select_epoch(history, DEFAULT.patience)
    if (config != state["metadata"] or state["best_epoch"] != best["epoch"]
            or not (stopped or state["epoch"] == DEFAULT.max_epochs)
            or any(select_epoch(history[:i], DEFAULT.patience)[1] for i in range(1, len(history)))):
        raise ValueError(f"Selection or early stopping mismatch in {directory}")
    checkpoint = load_checkpoint(directory / "best_checkpoint.pt", model)
    if (checkpoint["history"][-1] != best or best["epoch"] != verified["best_epoch"]
            or checkpoint["metadata"] != config):
        raise ValueError("Best checkpoint row mismatch")
    metrics, ranks = validate_adapter(model, val, DEFAULT)
    if any(metrics[k] != best[k] for k in METRICS):
        raise ValueError("Validation replay mismatch")
    for row in history[1:]:
        key = (item["seed"], row["epoch"])
        pair = row["anchor_positive_sha256"]
        triple = row["triplets_sha256"]
        if (pair_hashes.setdefault(key, pair) != pair or
                triplet_hashes.setdefault((config["variant"], *key), triple) != triple):
            raise ValueError(f"Unmatched draws at {key}")
    selected = dict(best, train_seconds=sum(r.get("train_seconds", 0) for r in history),
                    validation_seconds=sum(r["validation_seconds"] for r in history),
                    stop_epoch=state["epoch"])
    if ref is not None:
        selected.update({f"{k}_vs_archive": v for k, v in transitions(ref, ranks).items()})
    return selected, history, dict(config=config, **verified)


def report(root, out):
    torch.set_num_threads(4)
    val = load_validation()
    original = archived_rows()
    entries = {(i["architecture"], i["seed"]): i for i in load_plan()}
    source = read(ARCHIVE / "provenance.json")
    for split in ("train", "val"):
        for name, digest in source["cache_sha256"][split].items():
            if sha256_file(Path("cache/sf_xl/small") / split / name) != digest:
                raise ValueError(f"Changed {split} cache file {name}")
    samples, mining_stats, pools, runs = [], [], {}, []
    for folder in sorted((root / "sampling").iterdir()):
        if not folder.is_dir():
            continue
        config = read(folder / "config.json")
        pools[folder.name] = config
        rows = read_csv(folder / "sampling.csv")
        samples.extend(rows)
        mining_stats.extend(dict(variant=folder.name, **s) for s in aggregate(rows, SAMPLING))
    replayed = []
    for seed in SEEDS:
        path = root / f"replayed-{seed}.csv"
        if not path.exists():
            replay_draws(root, seed)
        replayed.extend(read_csv(path))
    expected = read_csv(ARCHIVE / "ordering_digests.csv")
    keys = ("seed", "epoch", "anchor_order_sha256", "triplets_sha256")
    if (sorted(tuple(r[k] for k in keys) for r in expected) !=
            sorted(tuple(r[k] for k in keys) for r in replayed)):
        raise ValueError("Archived replay is incomplete or inconsistent")
    pair_hashes = {(int(r["seed"]), int(r["epoch"])): r["anchor_positive_sha256"] for r in replayed}
    triplet_hashes = {}
    histories, seeds, stats, decisions = [], [], [], {}
    for arch in ("small", "large", "global"):
        parent = root / "runs" / arch
        if not parent.is_dir():
            continue
        variants = sorted(p.name for p in parent.iterdir() if p.is_dir())
        baseline = {s: original[arch, s] for s in SEEDS}
        refs = {s: replay_archive(entries[arch, s], val) for s in SEEDS}
        for label in [ARCHIVED, *variants]:
            rows = []
            for seed in SEEDS:
                identity = dict(architecture=arch, variant=label, seed=seed)
                if label == ARCHIVED:
                    selected = baseline[seed]
                else:
                    directory = parent / label / str(seed)
                    selected, history, meta = check_run(directory, entries[arch, seed], val,
                                                        refs[seed], pair_hashes, triplet_hashes)
                    histories.extend(dict(**identity, **r) for r in history)
                    runs.append(dict(**identity, **meta))
                row = dict(**identity, epoch=selected["epoch"], **{k: selected[k] for k in OBSERVATIONS})
                if "corrected_vs_archive" in selected:
                    for key in ("corrected_vs_archive", "broken_vs_archive"):
                        row[key] = selected[key]
                if label != ARCHIVED:
                    for m in METRICS:
                        row["delta_" + m] = selected[m] - float(baseline[seed][m])
                rows.append(row)
            seeds.extend(rows)
            comparison = list(aggregate(rows, OBSERVATIONS, None if label == ARCHIVED else baseline))
            stats.extend(dict(architecture=arch, variant=label, **s) for s in comparison)
            if arch == "small" and label != ARCHIVED:
                decisions[label] = qualifies(comparison)
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("archived_draws", replayed), ("sampling", samples), ("sampling_summary", mining_stats),
                       ("per_seed", seeds), ("aggregate", stats), ("epochs", histories)):
        write_csv(out / f"{name}.csv", rows)
    write_csv(out / "extremes.csv", read_csv(root / "sampling" / "semi-hard-128" / "extremes.csv"))
    save_json(out / "provenance.json", dict(
        split="SF-XL Small Validation", frozen=source["baseline"], seeds=SEEDS,
        archive_sha256={p.name: sha256_file(p) for p in sorted(ARCHIVE.glob("*"))
                        if p.suffix in (".csv", ".json")},
        cache_sha256=source["cache_sha256"], sampling=pools,
        small_extension_criteria_met=decisions, runs=runs))
    print("Small extension criteria met", decisions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report(args.root, args.out or args.root / "report")
