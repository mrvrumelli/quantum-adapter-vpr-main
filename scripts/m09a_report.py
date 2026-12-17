"""Rescore the saved Test V1 predictions and analyze paired differences without model calls."""

import argparse
import csv
from pathlib import Path

import numpy as np

from cosplace_vpr.evaluate import load_evaluation_data
from cosplace_vpr.extractor import sha256_file
from cosplace_vpr.retrieval import CUTOFFS, score_predictions
from scripts.m08a_report import counts, describe, paired, table
from scripts.m09a_evaluate import (
    EPOCHS, METRICS, OUTPUT, PLAN_SHA, ROOT, TEST_SHA, check, deltas, key,
    load_plan, put, read, scores, verify_inputs, verify_test,
)

SEED = 20261217
REPLICATES = 100_000


def rank_metrics(ranks):
    ranks = np.asarray(ranks)
    check(ranks.ndim == 1 and len(ranks) > 0 and ((ranks >= 0) & (ranks <= 20)).all(),
          "Expected first-hit ranks in [0,20], zero for a miss")
    rr = np.divide(1., ranks, out=np.zeros(len(ranks)), where=ranks > 0)
    return {**{f"recall_{k}": 100 * int(((ranks > 0) & (ranks <= k)).sum()) / len(ranks)
               for k in CUTOFFS}, "mrr_20": float(rr.mean())}


def paired_counts(before, after):
    check(before.shape == after.shape and before.ndim == 1, "Unaligned ranks")
    a, b = before == 1, after == 1
    gain, loss = int((~a & b).sum()), int((a & ~b).sum())
    net = int(b.sum()) - int(a.sum())
    check(net == gain-loss, "Paired accounting mismatch")
    # Use 21 only to order misses relative to observed ranks. MRR still assigns misses zero.
    old, new = np.where(before, before, 21), np.where(after, after, 21)
    gained, lost = (before == 0) & (after > 0), (before > 0) & (after == 0)
    return {"both_correct": int((a & b).sum()), "both_incorrect": int((~a & ~b).sum()),
            "corrected": gain, "broken": loss, "net_correct": net,
            "rank_improved": int((new < old).sum()), "rank_worse": int((new > old).sum()),
            "rank_unchanged": int((new == old).sum()),
            "improved_among_both_hits": int(((new < old) & ~gained).sum()),
            "worse_among_both_hits": int(((new > old) & ~lost).sum()),
            "gained_top20": int(gained.sum()), "lost_top20": int(lost.sum())}


def subgroup_rows(label, before, after, empty, near):
    check(before.shape == after.shape == near.shape == empty.shape and near.dtype == bool,
          "Subgroup masks must align to the original query order")
    results = []
    for group, mask in (("near", near), ("far", ~near)):
        reference, row = rank_metrics(before[mask]), rank_metrics(after[mask])
        results.append({**label, "group": group, "queries": int(mask.sum()),
                        "without_positives": int(empty[mask].sum()), **row, **deltas(row, reference)})
    return results


def bootstrap(differences, groups, rng, replicates=REPLICATES):
    """Resample units jointly for every column. Whole-cell draws retain all member queries."""
    _, inverse, sizes = np.unique(groups, axis=0, return_inverse=True, return_counts=True)
    check(len(inverse) == len(differences), "Bootstrap units misaligned")
    totals = np.zeros((len(sizes), differences.shape[1]))
    np.add.at(totals, inverse, differences)
    sums = np.column_stack((sizes, totals))
    draws = np.empty((replicates, differences.shape[1]))
    probabilities = np.full(len(sizes), 1 / len(sizes))
    for i in range(0, replicates, 512):
        n = min(512, replicates-i)
        weights = rng.multinomial(len(sizes), probabilities, size=n)
        # Direct reduction also avoids platform-dependent BLAS floating point flags.
        sample = np.einsum("ij,jk->ik", weights, sums, optimize=False)
        check(np.isfinite(sample).all() and (sample[:, 0] > 0).all(), "Invalid bootstrap draw")
        draws[i:i+n] = sample[:, 1:] / sample[:, :1]
    return np.quantile(draws, (0.025, 0.975), axis=0)


def intervals(baseline, outcomes, labels, cells):
    labels = labels.copy()
    columns = []
    for result in outcomes:
        hit = 100. * (result.successes[1].astype(float) - baseline.successes[1])
        rr = result.reciprocal_ranks - baseline.reciprocal_ranks
        columns.append(np.column_stack((hit, rr)))
    for branch in EPOCHS:
        matched = [x for x, label in zip(columns, labels) if label["architecture"] == branch]
        check(len(matched) == 3, "Incomplete paired comparison")
        columns.append(np.mean(matched, axis=0))
        labels.append({"architecture": branch, "seed": "three_seed_mean"})
    changes = np.column_stack(columns)
    units = {"query": np.arange(len(cells)), "spatial": cells}
    result = [{**label, "delta_recall_1_pp": float(x[:, 0].mean()),
               "delta_mrr_20": float(x[:, 1].mean())} for label, x in zip(labels, columns, strict=True)]
    for (name, groups), stream in zip(units.items(), np.random.SeedSequence(SEED).spawn(2), strict=True):
        low, high = bootstrap(changes, groups, np.random.default_rng(stream))
        for i, row in enumerate(result):
            for j, field in enumerate(("recall_1_pp", "mrr_20")):
                row[name+"_"+field+"_low"] = low[2*i+j]
                row[name+"_"+field+"_high"] = high[2*i+j]
    return result


def aggregate(rows, fields):
    output = {}
    for branch in EPOCHS:
        selected = [r for r in rows if r["architecture"] == branch]
        check(sorted(r["seed"] for r in selected) == [42, 123, 456], "Expected three distinct seeds")
        summary = {}
        for field in fields:
            values = [r[field] for r in selected]
            summary[field] = describe(values)
            if field.startswith("delta_"):
                summary[field].update(counts(values))
        output[branch] = summary
    return output


def load_result(directory, truth, entry):
    metrics = read(directory / "metrics.json")
    source = read(directory / "provenance.json")
    check(source["frozen_plan_sha256"] == PLAN_SHA and source["test_manifest_sha256"] == TEST_SHA
          and source["adapter"] == metrics["adapter"], "Wrong source")
    if entry:
        check(source["adapter"] == entry, "Output does not match the frozen plan")
    else:
        check(source["adapter"]["architecture"] == "frozen", "Baseline required")
    check(sha256_file(directory / "predictions.npz") == source["predictions_sha256"]
          and sha256_file(directory / "per_query.csv") == source["per_query_sha256"],
          "Prediction files changed")
    with np.load(directory / "predictions.npz", allow_pickle=False) as data:
        check(np.array_equal(data["query_indices"], np.arange(len(truth.query_paths))),
              "Prediction order changed")
        ids = data["database_indices"]
        rescored = score_predictions(ids, truth)
    with (directory / "per_query.csv").open(newline="") as stream:
        for i, (row, path) in enumerate(zip(csv.DictReader(stream), truth.query_paths, strict=True)):
            check(row["query_path"] == path and int(row["query_index"]) == i
                  and int(row["top1_database_index"]) == ids[i, 0]
                  and int(row["first_correct_rank_at_20"] or 0) == rescored.first_ranks[i],
                  "Per-query metadata mismatch")
    check(scores(metrics) == rank_metrics(rescored.first_ranks)
          and all(metrics[k] == v for k, v in rescored.summary().items()), "Rescoring failed")
    return metrics, rescored


def report(out):
    entries = load_plan()
    protocol = read(out / "evaluation.json")
    check(protocol["cache_sha256"] == verify_inputs(entries), "Cache mismatch")
    data = load_evaluation_data()
    near, cells = verify_test(data)
    empty = np.diff(data.truth.indptr) == 0
    reference = protocol["test_baseline"]
    validation = protocol["validation_baseline"]
    rows, timings, diagnostics, queries, geog, transfers = [], [], [], [], [], []
    labels, outcomes, artifacts = [], [], {}
    for entry in [None, *entries]:
        folder = key(entry) if entry else "baseline"
        path = out / folder
        metrics, result = load_result(path, data.truth, entry)
        identity = metrics["adapter"]
        label = {k: identity[k] for k in ("architecture", "seed")}
        timing = metrics["timing"]
        timings.append({**label, **timing})
        artifacts[folder] = {name: sha256_file(path / name) for name in (
            "metrics.json", "predictions.npz", "per_query.csv", "descriptor_diagnostics.json",
            "provenance.json")}
        for split, sets in read(path / "descriptor_diagnostics.json").items():
            for kind, values in sets.items():
                diagnostics.append({**label, "split": split, "collection": kind, **values})
        if entry is None:
            baseline = result
            check(scores(metrics) == reference, "Reference mismatch")
        geog.extend(subgroup_rows(label, baseline.first_ranks, result.first_ranks, empty, near))
        if entry is None:
            continue
        row = scores(metrics)
        diff = deltas(row, reference)
        check(diff == metrics["changes"], "Wrong reference")
        paired_row = paired_counts(baseline.first_ranks, result.first_ranks)
        check(abs(diff["delta_recall_1_pp"] - 100 * paired_row["net_correct"] / 1000) < 1e-12,
              "Recall and net change disagree")
        queries.append({**label, **paired_row})
        outcomes.append(result)
        labels.append(label)
        rows.append({**label, "epoch": entry["best_epoch"], "parameters": entry["trainable_parameters"],
                     **row, **diff, **{f"hits_{k}": int(result.successes[k].sum()) for k in CUTOFFS},
                     **timing})
        vdiff = deltas(entry["best_validation_metrics"], validation)
        transfers.append({**label, **{f"{split}_{k}": vals[k] for split, vals in
                          (("validation", vdiff), ("test", diff)) for k in ("delta_recall_1_pp", "delta_mrr_20")}})
    ci = intervals(baseline, outcomes, labels, cells)
    for row, limits in zip(queries, ci[:9], strict=True):
        check(row["architecture"] == limits["architecture"] and row["seed"] == limits["seed"],
              "Paired result alignment failed")
        row.update(limits)
    fields = (*METRICS, *deltas(reference, reference))
    stats = aggregate(rows, (*fields, *timing.keys()))
    subgroups = {g: aggregate([r for r in geog if r["group"] == g], fields) for g in ("near", "far")}
    put(out / "aggregate_metrics.json", {"frozen": reference, "architectures": stats,
        "geographic_baselines": geog[:2], "geographic_architectures": subgroups})
    table(out / "aggregate_metrics.csv", [
        {"group": group, "architecture": b, "metric": k, **summary}
        for group, summaries in {"all": stats, **subgroups}.items()
        for b, measurements in summaries.items() for k, summary in measurements.items()])
    for name, records in (("per_seed_results", rows), ("inference_timing", timings),
                          ("descriptor_diagnostics", diagnostics), ("paired_seed_comparisons", paired(rows)),
                          ("query_level_analysis", queries), ("bootstrap_intervals", ci),
                          ("geographic_subgroup_analysis", geog), ("validation_test_comparison", transfers)):
        table(out / f"{name}.csv", records)
    sizes = np.unique(cells, axis=0, return_counts=True)[1]
    audit = read(ROOT / "split_audit.json")
    overlap = [r for r in audit["comparisons"] if r["left"] == "train" and r["right"].startswith("test/")]
    put(out / "provenance.json", {**protocol, "files": artifacts, "m07_overlap": overlap,
        "reporter_sha256": sha256_file(Path(__file__)), "bootstrap": {
            "replicates": REPLICATES, "seed": SEED, "percentiles": [2.5, 97.5],
            "streams": ["paired query", "paired occupied UTM cells, 250 m floor grid"],
            "cells": len(sizes), "singletons": int((sizes == 1).sum()), "max_size": int(sizes.max())}})
    print("Rescored 10 complete result sets and generated paired intervals.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    report(parser.parse_args().output)
