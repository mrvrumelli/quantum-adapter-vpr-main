"""Summarize audited M08-A validation runs, without fitting or selecting any new models."""

import argparse
import csv
import hashlib
import itertools
import json
import statistics
from pathlib import Path

import numpy as np

BRANCHES = ("global", "large", "small")
SEEDS = (42, 123, 456)
SCORES = ("recall_1", "recall_5", "recall_10", "recall_20", "mrr_20")
FIELDS = (*SCORES, "epoch", "train_seconds", "validation_seconds",
          "effective_rank", "scaled_residual_norm", "original_adapted_cosine")
ROOT = Path("results/sf_xl/small/classical")
BOOTSTRAP_SEED = 20261217
REPLICATES = 100_000


def read(path):
    return json.loads(path.read_text())


def put(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def table(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def describe(values):
    return {"mean": statistics.mean(values), "std_ddof_1": statistics.stdev(values),
            "median": statistics.median(values), "min": min(values), "max": max(values)}


def counts(values):
    return {"improved": sum(x > 0 for x in values), "tied": sum(x == 0 for x in values),
            "degraded": sum(x < 0 for x in values)}


def paired_query_stats(frozen_ranks, adapter_ranks):
    """The paired empirical difference takes three values, so multinomial draws are exact."""
    a, b = np.asarray(frozen_ranks) == 1, np.asarray(adapter_ranks) == 1
    if a.shape != b.shape or not len(a) or a.ndim != 1:
        raise ValueError("Unaligned retrieval outcomes")
    n = len(a)
    gain, loss = int((~a & b).sum()), int((a & ~b).sum())
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.multinomial(n, [gain/n, loss/n, (n-gain-loss)/n], size=REPLICATES)
    lower, upper = np.quantile((draws[:, 0] - draws[:, 1]) * 100 / n, [.025, .975])
    return {"queries": n, "both_correct": int((a & b).sum()), "both_incorrect": int((~a & ~b).sum()),
            "corrected": gain, "broken": loss, "net_correct": gain - loss,
            "delta_recall_1_pp": (gain-loss)*100/n,
            "exploratory_ci95_low_pp": float(lower), "exploratory_ci95_high_pp": float(upper)}


def summarize(run, kind, baseline, params):
    history = run["history"]
    cp = run["checkpoints"][kind]
    selected = history[cp["epoch"]]
    result = {"architecture": run["architecture"], "seed": run["seed"],
              "parameters": params, "epoch": cp["epoch"], **cp["metrics"]}
    for k in SCORES:
        suffix = "" if k == "mrr_20" else "_pp"
        result[f"delta_{k}{suffix}"] = selected[k] - baseline[k]
    result.update(stop_epoch=history[-1]["epoch"], status=run["status"],
                  train_seconds=sum(r.get("train_seconds", 0) for r in history),
                  validation_seconds=sum(r["validation_seconds"] for r in history))
    for k in ("effective_rank", "scaled_residual_norm", "original_adapted_cosine",
              "descriptor_variance", "residual_norm", "weight_norm"):
        result[k] = selected[k]
    return result


def aggregate(rows):
    results = {}
    for branch in BRANCHES:
        group = [r for r in rows if r["architecture"] == branch]
        if sorted(r["seed"] for r in group) != list(SEEDS):
            raise ValueError("Require one run per seed")
        stats = {k: describe([r[k] for r in group]) for k in FIELDS}
        for key in group[0]:
            if key.startswith("delta_"):
                values = [r[key] for r in group]
                stats[key] = {**describe(values), **counts(values)}
        results[branch] = stats
    return results


def paired(rows):
    index = {(r["architecture"], r["seed"]): r for r in rows}
    pairs = []
    for a, b in itertools.combinations(BRANCHES, 2):
        for metric in SCORES:
            diff = [index[a, s][metric] - index[b, s][metric] for s in SEEDS]
            pairs.append({"first": a, "second": b, "metric": metric,
                          "unit": "fraction" if metric == "mrr_20" else "percentage points",
                          **{f"seed_{s}": x for s, x in zip(SEEDS, diff, strict=True)},
                          **describe(diff), **counts(diff)})
    return pairs


def diagnostics(run, baseline):
    rows = run["history"][1:]
    total = sum(r["triplets"] for r in rows)
    first, last = rows[0], rows[-1]
    result = {"architecture": run["architecture"], "seed": run["seed"],
              "steps": sum(r["steps"] for r in rows),
              "zero_gradient_batches": sum(r["zero_gradient_batches"] for r in rows),
              "zero_update_batches": sum(r["zero_update_batches"] for r in rows),
              "loss_first": first["train_loss"], "loss_last": last["train_loss"],
              "fallback_ratio": sum(r["fallback_count"] for r in rows) / total,
              "below_baseline_r1_epochs": sum(r["recall_1"] < baseline["recall_1"] for r in rows),
              "max_scaled_residual_norm": max(r["scaled_residual_norm"] for r in rows)}
    for k in ("gradient_norm", "parameter_update_norm", "active_ratio",
              "effective_rank", "descriptor_variance", "original_adapted_cosine"):
        result[f"min_{k}"] = min(r[k] for r in rows)
    return result


def write_report(folder, out):
    original = read(ROOT / "m08a/provenance.json")
    reports = [read(folder / f"{b}.json") for b in BRANCHES]
    baseline = reports[0]["baseline"]
    ranks = reports[0]["baseline_first_ranks"]
    if any(r["baseline"] != baseline or r["baseline_first_ranks"] != ranks for r in reports):
        raise ValueError("Baseline ranks differ across sources")
    runs = [r for report in reports for r in report["runs"]]
    if [(r["architecture"], r["seed"]) for r in runs] != list(itertools.product(BRANCHES, SEEDS)):
        raise ValueError("Incomplete or duplicate runs")
    orders = read(folder / "orders.json")
    lookup = {(r["seed"], r["epoch"]): r for r in orders}
    checkpoints, provenance, outcomes, history = [], [], [], []
    for run in runs:
        b, seed = run["architecture"], run["seed"]
        label = {"architecture": b, "seed": seed}
        directory = Path(run["directory"])
        cfg = read(directory / "config.json")
        for file, expected in run["files"].items():
            if hashlib.sha256((directory / file).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Run file changed after audit {file}")
        for cp in run["checkpoints"].values():
            if not cp["verified"] or hashlib.sha256(Path(cp["path"]).read_bytes()).hexdigest() != cp["sha256"]:
                raise ValueError("Unverified checkpoint")
        best = run["checkpoints"]["best"]
        checkpoints.append({**label, "adapter_class": cfg["architecture"],
                            "source_git_commit": cfg["git_commit"],
                            "trainable_parameters": cfg["trainable_parameters"],
                            "checkpoint_path": best["path"], "checkpoint_sha256": best["sha256"],
                            "best_epoch": best["epoch"], "training": cfg["training"],
                            "mining": cfg["mining"], "train_manifest_sha256": cfg["train_manifest_sha256"],
                            "validation_manifest_sha256": cfg["validation_manifest_sha256"],
                            "cosplace_checkpoint_sha256": cfg["cosplace_checkpoint_sha256"],
                            "best_validation_metrics": best["metrics"]})
        outcome = paired_query_stats(ranks, run["best_first_ranks"])
        if abs(outcome["delta_recall_1_pp"] - (best["metrics"]["recall_1"] - baseline["recall_1"])) > 1e-10:
            raise ValueError("Mismatched paired query counts")
        outcomes.append({**label, "best_epoch": best["epoch"], **outcome})
        for row in run["history"]:
            if row["epoch"]:
                entry = lookup[seed, row["epoch"]]
                if (b not in entry["verified_branches"].split("+")
                        or entry["triplets_sha256"] != row["triplets_sha256"]):
                    raise ValueError("Missing ordering verification")
            history.append({**label, **row, "warnings": " | ".join(row["warnings"])})
        provenance.append({k: run[k] for k in ("architecture", "seed", "directory",
                                                "checkpoints", "files", "status")})

    out.mkdir(parents=True, exist_ok=False)
    manifest = {"schema_version": 1, "milestone": "M09-A", "selection_split": "SF-XL Small Validation",
                "selection_rule": "Maximize Recall@1 then MRR@20 then prefer the earliest epoch including zero",
                "scope": "All three seeds for every adapter. Paths relative to the repository root.",
                "checkpoints": checkpoints}
    put(out / "evaluation_manifest.json", manifest)
    common = dict(original["common"])
    common["training"] = {k: v for k, v in common["training"].items() if k != "seed"}
    put(out / "provenance.json", {
        "common": common, "cache_sha256": original["cache_sha256"], "runs": provenance,
        "baseline": baseline, "seeds": SEEDS,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "replicates": REPLICATES, "confidence": .95,
                      "method": "paired query percentile, multinomial on corrected, broken, unchanged"},
        "ordering": "SHA-256 of ordered little-endian int64 training anchor indices per epoch",
        "evaluation_manifest_sha256": hashlib.sha256((out / "evaluation_manifest.json").read_bytes()).hexdigest()})
    table(out / "ordering_digests.csv", orders)
    table(out / "epoch_metrics.csv", history)
    table(out / "query_level_analysis.csv", outcomes)
    table(out / "training_diagnostics.csv", [diagnostics(r, baseline) for r in runs])
    table(out / "sampling.csv", [{"seed": r["seed"], **r["sampling"]["semi-hard"]}
                                for r in runs if r["architecture"] == "global"])
    statistics_by_kind = {}
    comparisons = []
    for kind in ("best", "final"):
        rows = [summarize(r, kind, baseline, original["experiments"][r["architecture"]]["trainable_parameters"])
                for r in runs]
        table(out / ("per_seed_results.csv" if kind == "best" else "final_checkpoint_results.csv"), rows)
        statistics_by_kind[kind] = aggregate(rows)
        comparisons.extend({"checkpoint": kind, **pair} for pair in paired(rows))
    table(out / "paired_seed_comparisons.csv", comparisons)
    put(out / "aggregate_metrics.json", {"baseline": baseline, **statistics_by_kind})
    table(out / "aggregate_metrics.csv", [
        {"checkpoint": kind, "architecture": b, "metric": metric, **values}
        for kind, by_branch in statistics_by_kind.items() for b, stats in by_branch.items()
        for metric, values in stats.items()])
    print("Verified and summarized", len(checkpoints), "runs in", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path, help="New report directory")
    args = parser.parse_args()
    write_report(args.audit, args.output)
