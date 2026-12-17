"""M09-A uses only cached vectors. Synthetic examples never update weights."""

import csv
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from cosplace_vpr.evaluate import load_evaluation_data
from cosplace_vpr.retrieval import score_predictions
from scripts import m09a_evaluate as ev
from scripts import m09a_report as report


def test_pinned_roster_and_digest(tmp_path):
    entries = ev.load_plan()
    assert len(entries) == 9
    altered = tmp_path / "manifest.json"
    altered.write_bytes(ev.PLAN.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        ev.load_plan(altered)
    for replacement in [entries[1], dict(entries[0], best_epoch=0),
                        dict(entries[0], trainable_parameters=1),
                        dict(entries[0], checkpoint_path="final_checkpoint.pt"),
                        dict(entries[0], training={"alpha": .2})]:
        with pytest.raises(ValueError):
            ev.check_entries([replacement, *entries[1:]])


def test_tampered_checkpoint_rejected_before_loading(tmp_path, monkeypatch):
    file = tmp_path / "best_checkpoint.pt"
    file.write_bytes(b"invalid")
    item = dict(ev.load_plan()[0], checkpoint_path=str(file))
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("unverified checkpoint loaded"))
    with pytest.raises(ValueError, match="Checkpoint SHA-256"):
        ev.load_frozen(item, Mock())


@pytest.mark.parametrize("index", [0, 3, 6])
def test_exact_adapter_shapes_and_counts(tmp_path, index):
    entry = ev.load_plan()[index]
    factory = ev.adapter_source(entry, tmp_path)
    model = factory(alpha=0.1)
    ev.check_architecture(model, entry)
    with pytest.raises(ValueError, match="Parameter count"):
        ev.check_architecture(model, dict(entry, trainable_parameters=0))
    with pytest.raises(ValueError, match="Architecture"):
        ev.check_architecture(factory(alpha=.2), entry)
    with pytest.raises(ValueError, match="Architecture"):
        ev.check_architecture(model, dict(entry, adapter_class="Other"))


def test_frozen_only_no_gradients_no_backbone_no_updates(tmp_path, monkeypatch):
    entry = ev.load_plan()[3]
    model = ev.adapter_source(entry, tmp_path)(alpha=.1)
    source = torch.nn.functional.normalize(torch.randn(259, 512), dim=1)
    original = source.clone()
    with pytest.raises(ValueError, match="frozen"):
        ev.transform(model, source)
    model.requires_grad_(False).eval()
    original_state = {k: v.clone() for k, v in model.state_dict().items()}

    def guard(*args, **kwargs):
        pytest.fail("Unexpected training or backbone call")

    def forward_check(module, args):
        assert torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
        assert not module.training

    model.register_forward_pre_hook(forward_check)
    monkeypatch.setattr(torch.hub, "load", guard)
    monkeypatch.setattr(torch.optim.AdamW, "step", guard)
    monkeypatch.setattr(model, "train", guard)
    y, residual = ev.transform(model, source)
    stats = ev.diagnostics(source, y, residual)
    assert y.shape == source.shape and torch.equal(source, original)
    assert stats["mean_norm"] == pytest.approx(1) and stats["nonfinite"] == 0
    assert stats["max_descriptor_change"] < 1e-6 and not stats["possible_collapse"]
    assert all(torch.equal(value, original_state[k]) for k, value in model.state_dict().items())
    for bad in (y[:, :511], y*2, y*float("nan")):
        with pytest.raises(ValueError):
            ev.diagnostics(source, bad, residual)


def test_paired_ranks_include_misses_and_ties():
    old, new = np.array([1, 0, 3, 1, 2, 0]), np.array([1, 1, 0, 2, 1, 0])
    counts = report.paired_counts(old, new)
    assert [counts[k] for k in ("both_correct", "both_incorrect", "corrected", "broken")] == [1, 2, 2, 1]
    assert counts["net_correct"] == 1
    assert counts["rank_improved"] == counts["rank_worse"] == counts["rank_unchanged"] == 2
    assert counts["gained_top20"] == counts["lost_top20"] == 1
    assert report.rank_metrics(old)["mrr_20"] == pytest.approx((2+1/3+1/2)/6)
    assert report.rank_metrics(new)["recall_1"] == 50
    assert report.rank_metrics(old)["recall_20"] == pytest.approx(400/6)


def test_geography_keeps_query_order_empty_rows_and_inclusive_boundary():
    train = np.array([[0., 0.]])
    q = np.array([[25.001, 0.], [25., 0.], [251., 0.], [5., 0.]])
    near, cells = ev.geography(train, q)
    assert near.tolist() == [False, True, False, True]
    assert cells[:, 0].tolist() == [0, 0, 1, 0]
    groups = report.subgroup_rows({}, np.array([2, 1, 0, 1]), np.array([1, 2, 0, 1]),
                                  np.array([False, False, True, False]), near)
    assert [r["delta_recall_1_pp"] for r in groups] == [-50, 50]
    assert groups[1]["without_positives"] == 1 and groups[1]["queries"] == 2
    with pytest.raises(ValueError):
        report.subgroup_rows({}, np.ones(3), np.ones(4), np.zeros(4), near)


def test_group_bootstrap_resamples_intact_pairs_and_preserves_query_weights():
    changes = np.array([[1., -1], [1., -1], [-2., 2.]])
    one_cell = np.zeros((3, 2))
    bounds = report.bootstrap(changes, one_cell, np.random.default_rng(42), 200)
    np.testing.assert_array_equal(bounds, np.zeros((2, 2)))
    repeat = lambda: report.bootstrap(changes, np.arange(3), np.random.default_rng(42), 1000)
    np.testing.assert_array_equal(repeat(), repeat())
    np.testing.assert_array_equal(repeat(), [[-2, -1], [1, 2]])


def test_seed_statistics_require_three_distinct_seeds():
    rows = [{"architecture": b, "seed": seed, "delta_recall_1_pp": value}
            for b in ev.EPOCHS for seed, value in zip(ev.SEEDS, [-1., 0., 1.])]
    stats = report.aggregate(rows, ["delta_recall_1_pp"])["small"]["delta_recall_1_pp"]
    assert stats == {"mean": 0, "median": 0, "min": -1, "max": 1, "std_ddof_1": 1,
                     "improved": 1, "tied": 1, "degraded": 1}
    with pytest.raises(ValueError):
        report.aggregate(rows[:-1], ["delta_recall_1_pp"])


def test_refuse_overwrite_before_evaluation(tmp_path):
    with pytest.raises(ValueError, match="new output"):
        ev.evaluate(tmp_path)


@pytest.mark.integration
def test_complete_frozen_m04_replay_and_cache_preservation(monkeypatch):
    if not (ev.M04 / "predictions.npz").exists() or not (ev.CACHE / "test_v1/manifest.json").exists():
        pytest.skip("Needs local M04 reference and cache")
    monkeypatch.setattr(torch.hub, "load", lambda *a, **k: pytest.fail("backbone accessed"))
    directory = ev.CACHE / "test_v1"
    before = {p: ev.sha256_file(p) for p in directory.iterdir() if p.is_file()}
    data = load_evaluation_data()
    ev.verify_test(data)
    original = data.database.clone()
    metrics, predictions, result, stats = ev.measure(data, None)
    ev.verify_baseline(metrics, predictions)
    assert torch.equal(original, data.database) and len(result.first_ranks) == 1000
    assert result.without_positives == 34 and stats["queries"]["mean_norm"] == pytest.approx(1.)
    assert all(ev.sha256_file(p) == value for p, value in before.items())


@pytest.mark.integration
def test_saved_nine_checkpoints_are_aligned_and_rescore():
    if not (ev.OUTPUT / "baseline/predictions.npz").exists():
        pytest.skip("Needs local predictions from M09-A")
    data = load_evaluation_data()
    with (ev.OUTPUT / "query_level_analysis.csv").open() as stream:
        counts = list(csv.DictReader(stream))
    baseline, ref = report.load_result(ev.OUTPUT / "baseline", data.truth, None)
    assert ev.scores(baseline)["recall_1"] == 67.7
    for entry, logged in zip(ev.load_plan(), counts, strict=True):
        assert ev.sha256_file(Path(entry["checkpoint_path"])) == entry["checkpoint_sha256"]
        metrics, result = report.load_result(ev.OUTPUT / ev.key(entry), data.truth, entry)
        paired = report.paired_counts(ref.first_ranks, result.first_ranks)
        assert all(int(logged[k]) == v for k, v in paired.items())
        assert ev.scores(metrics)["recall_1"] - 67.7 == pytest.approx(paired["net_correct"]/10)
