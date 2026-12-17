import statistics

import pytest

from scripts.m08a_report import (
    BRANCHES, FIELDS, SEEDS, aggregate, paired, paired_query_stats,
)


def test_paired_query_direction_and_misses():
    stats = paired_query_stats([1, 0, 3, 1, 2], [1, 1, 0, 2, 1])
    assert [stats[k] for k in ("both_correct", "both_incorrect", "corrected", "broken")] == [1, 1, 2, 1]
    assert stats["net_correct"] == 1 and stats["delta_recall_1_pp"] == 20
    assert paired_query_stats([1, 0, 3, 1, 2], [1, 1, 0, 2, 1]) == stats
    with pytest.raises(ValueError):
        paired_query_stats([1, 0], [1])


def test_bootstrap_degenerate_cases():
    for original, adapted, expected in (([0, 2], [1, 1], 100), ([1], [1], 0), ([1], [2], -100)):
        row = paired_query_stats(original, adapted)
        assert row["exploratory_ci95_low_pp"] == row["exploratory_ci95_high_pp"] == expected


def test_paired_seed_alignment_ddof_and_counts():
    rows = []
    for i, b in enumerate(BRANCHES):
        for j, seed in enumerate(SEEDS):
            value = (1 + i) * (j - 1)
            rows.append({"architecture": b, "seed": seed, "delta_recall_1_pp": value,
                         **dict.fromkeys(FIELDS, value)})
    # Change row order independently of seed alignment.
    rows = rows[:3] + rows[3:][::-1]
    first = aggregate(rows)["global"]["delta_recall_1_pp"]
    assert first == dict(mean=0, std_ddof_1=1, median=0, min=-1, max=1,
                         improved=1, tied=1, degraded=1)
    comparison = paired(rows)[0]
    assert [comparison[f"seed_{s}"] for s in SEEDS] == [1, 0, -1]
    assert comparison["std_ddof_1"] == statistics.stdev([1, 0, -1])
    with pytest.raises(ValueError):
        aggregate(rows[:-1])


def test_frozen_plan_matches_earliest_validation_optima_and_order_digests():
    import csv
    import hashlib
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "results/sf_xl/small/classical/m08a_final"
    manifest = root / "evaluation_manifest.json"
    provenance = json.loads((root / "provenance.json").read_text())
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == provenance["evaluation_manifest_sha256"]
    selected = json.loads(manifest.read_text())["checkpoints"]
    assert [(r["architecture"], r["seed"]) for r in selected] == [
        (b, s) for b in BRANCHES for s in SEEDS
    ]
    with (root / "epoch_metrics.csv").open() as stream:
        epochs = list(csv.DictReader(stream))
    with (root / "ordering_digests.csv").open() as stream:
        orders = {(r["seed"], r["epoch"]): r for r in csv.DictReader(stream)}
    for entry, run in zip(selected, provenance["runs"], strict=True):
        branch, seed = entry["architecture"], entry["seed"]
        assert (branch, seed) == (run["architecture"], run["seed"])
        assert entry["training"] == {**provenance["common"]["training"], "seed": seed}
        rows = [r for r in epochs if (r["architecture"], int(r["seed"])) == (branch, seed)]
        best = max(rows, key=lambda r: (float(r["recall_1"]), float(r["mrr_20"])))
        assert int(best["epoch"]) == entry["best_epoch"]
        assert all(float(best[key]) == val for key, val in entry["best_validation_metrics"].items())
        assert entry["checkpoint_sha256"] == run["checkpoints"]["best"]["sha256"]
        assert entry["checkpoint_path"] == run["checkpoints"]["best"]["path"]
        for row in rows[1:]:
            order = orders[str(seed), row["epoch"]]
            assert order["triplets_sha256"] == row["triplets_sha256"]
            assert branch in order["verified_branches"].split("+")
