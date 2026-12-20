"""Audit the published validation results without requiring any ignored weights or caches."""

import numpy as np
import pytest

from scripts.contrastive_study import ROOT, table


def test_published_first_ranks_reproduce_selected_and_final_scores():
    folder = ROOT / "comparison"
    ranks = np.genfromtxt(folder / "query_ranks.csv", names=True, delimiter=",", deletechars="", dtype=int)
    np.testing.assert_array_equal(ranks["query_index"], np.arange(7993))
    full, pilots = table(folder / "per_seed.csv"), table(folder / "pilots.csv")
    assert len(full) == 25 and len(pilots) == 6
    for row in full + pilots:
        key = "frozen" if row["model"] == "frozen" else "_".join(
            row[k] for k in ("model", "arm", "seed"))
        if row.get("stage") == "pilot":
            key += "_pilot_" + row["temperature"]
        for ending in (["", "_final"] if row.get("stage") else [""]):
            first = ranks[key + ending]
            prefix = "final_" if ending else ""
            assert np.all((0 <= first) & (first <= 20))
            for k in (1, 5, 10, 20):
                recall = 100 * np.mean((first > 0) & (first <= k))
                assert recall == pytest.approx(float(row[prefix + f"recall_{k}"]), abs=1e-10)
            mrr = (1 / first[first > 0]).sum() / len(first)
            assert mrr == pytest.approx(float(row[prefix + "mrr_20"]), abs=1e-12)
            assert ((first == 1) & (ranks["frozen"] != 1)).sum() == float(row[prefix + "corrected"])
            assert ((first != 1) & (ranks["frozen"] == 1)).sum() == float(row[prefix + "broken"])


def test_published_pilot_repeated_when_full_training_restarted():
    history = table(ROOT / "comparison/epochs.csv")
    ignore = {"stage", "validation_seconds", "train_seconds", "process_peak_mib"}
    for model in ("linear", "mlp"):
        def epoch_rows(stage):
            return [{k: v for k, v in r.items() if k not in ignore} for r in history
                    if r["stage"] == stage and r["model"] == model and r["seed"] == "42"
                    and r["arm"] == "C" and r["temperature"] == "0.07" and int(r["epoch"]) <= 3]
        pilot = epoch_rows("pilot")
        assert len(pilot) == 4 and pilot == epoch_rows("full")
