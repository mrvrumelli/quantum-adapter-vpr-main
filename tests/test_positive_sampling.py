from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cosplace_vpr.mining import FrozenPool, epoch_loader
from cosplace_vpr.positive_sampling import (
    ScheduledTriplets, difficulty, fingerprints, probabilities, resample, slots, validate_candidates,
)
from cosplace_vpr.training import TrainConfig, select_epoch, train_epoch
from cosplace_vpr.triplets import GeographicIndex, TripletDataset
from scripts.positive_audit import pair_metrics
from scripts.positive_study import RecordedPool


@pytest.fixture
def dataset(monkeypatch):
    x = torch.randn(20, 512, generator=torch.Generator().manual_seed(123))
    x = torch.nn.functional.normalize(x)
    xy = np.column_stack((np.r_[0:10, 59:69], np.zeros(20)))
    train = SimpleNamespace(cache=SimpleNamespace(descriptors=x), image_ids=tuple(range(20)), utms=xy)
    monkeypatch.setattr("cosplace_vpr.triplets.load_train", lambda _: train)
    return TripletDataset(seed=42)


def test_bounded_pair_search_against_brute_force(dataset):
    d = pair_metrics(dataset, block=3)
    x = dataset.descriptors.double()
    xy = dataset.geography.utms
    for a in range(len(x)):
        assert set(d["positive"][a]) == set(np.flatnonzero(
            (np.linalg.norm(xy - xy[a], axis=1) <= 25) & (np.arange(len(x)) != a)))
        allowed = np.linalg.norm(xy - xy[a], axis=1) >= 50
        sim = torch.nn.functional.cosine_similarity(x[a], x).numpy()
        assert d["best_negative"][a] == np.where(allowed, sim, -np.inf).argmax()
        for j, p in enumerate(d["positive"][a]):
            assert d["l2"][a, j] == pytest.approx((x[a]-x[p]).norm().item())
            assert d["cosine"][a, j] == pytest.approx(sim[p])
            assert d["rank"][a, j] == 1 + (sim[d["positive"][a]] > sim[p]).sum()
            assert d["neg_rank"][a, j] == 1 + (sim[allowed] > sim[p]).sum()


@pytest.mark.parametrize("policy", ["A", "B", "C"])
def test_weights_and_coupling(policy):
    scores = np.arange(9)[None, :]
    w = probabilities(policy, scores, scores)
    expected = (1 + (4-np.arange(9))/8) / 9
    np.testing.assert_allclose(w[0], {"A": np.full(9, 1/9), "B": expected, "C": expected[::-1]}[policy])
    n = 90000
    ids = np.column_stack([np.zeros(n, int), np.arange(n)%9 + 1, np.full(n, 10)])
    candidates = scores + 1
    draws = resample(ids, candidates, w, 42, 2)
    np.testing.assert_array_equal(draws, resample(ids, candidates, w, 42, 2))
    np.testing.assert_array_equal(draws[:, ::2], ids[:, ::2])
    np.testing.assert_allclose(np.bincount(draws[:, 1])[1:]/n, w[0], atol=.003)
    assert (draws[:, 1] != ids[:, 1]).mean() == pytest.approx(abs(w-1/9).sum()/2, abs=.003)
    if policy == "A":
        np.testing.assert_array_equal(draws, ids)
    else:
        assert not np.array_equal(draws, resample(ids, candidates, w, 42, 3))


def test_ties_and_single_candidate():
    scores = np.array([[0, 0, 1], [1, 1, 1]])
    np.testing.assert_allclose(probabilities("B", scores, scores), [[5/12, 5/12, 1/6], [1/3]*3])
    np.testing.assert_array_equal(probabilities("C", scores[:, :1], scores[:, :1]), [[1], [1]])
    with pytest.raises(ValueError):
        probabilities("C", scores, scores * np.nan)


def test_reject_duplicate_self_and_forbidden_negative(dataset):
    d = pair_metrics(dataset)
    candidates = d["positive"]
    validate_candidates(dataset.geography, candidates)
    for wrong in (0, candidates[0, 1], 11):
        bad = candidates.copy()
        bad[0, 0] = wrong
        with pytest.raises(ValueError):
            validate_candidates(dataset.geography, bad)
    with pytest.raises(ValueError):
        slots(np.array([[0, 0, 10]]), candidates)
    ids = np.stack([dataset[i]["indices"].numpy() for i in range(len(dataset))])
    for col, value in [(0, 1), (1, 0), (1, 10), (2, 1), (2, -1), (2, 20)]:
        bad = ids.copy()
        bad[0, col] = value
        with pytest.raises(ValueError):
            ScheduledTriplets(dataset, bad, 1)
    xy = np.array([[0., 0.], [25., 0.], [49.99, 0.], [50., 0.]])
    geo = GeographicIndex(xy)
    assert geo.validate(0, 1, 3) == (25, 50)
    with pytest.raises(ValueError):
        geo.validate(0, 1, 2)


def test_matched_epoch_trainer_compatibility_and_fallback(dataset):
    def draw(data, pool):
        return torch.cat([b["indices"] for b in epoch_loader(data, pool, 2, 7)]).numpy()

    selector = RecordedPool(FrozenPool.build(dataset, 1, .2))
    original = draw(dataset, selector)
    assert not any(selector.mined)
    np.testing.assert_array_equal(original, draw(dataset, None))
    d = pair_metrics(dataset)
    for p in ("A", "B", "C"):
        weights = probabilities(p, d["distance"], d["cosine"])
        ids = resample(original, d["positive"], weights, 42, 2)
        replay = ScheduledTriplets(dataset, ids, 2)
        with pytest.raises(ValueError):
            replay.set_epoch(3)
        np.testing.assert_array_equal(draw(replay, None), ids)
        np.testing.assert_array_equal(ids[:, ::2], original[:, ::2])
        for triple in ids:
            dataset.geography.validate(*triple)
        model = torch.nn.Linear(512, 16)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        report = train_epoch(model, replay, optimizer, None, 2, TrainConfig(batch_size=7))
        assert report["triplets_sha256"] == fingerprints(ids)["triplets_sha256"]
        assert report["triplets"] == len(dataset)
        assert np.isfinite(report["train_loss"])


def test_pool_interval_and_checkpoint_tie_breaks():
    pos = np.full(4, .75, dtype=np.float32)
    neg = np.array([.55, .65, .75, .8], dtype=np.float32)
    assert list(difficulty(pos, neg, .2)) == ["easy", "semi", "hard", "hard"]
    history = [dict(epoch=i, recall_1=r, mrr_20=m)
               for i, (r, m) in enumerate([(91, .9), (91, .91), (91, .91), (90, .95)])]
    assert select_epoch(history, 2) == (history[1], True)


def test_mixture_gate_requires_two_wins_and_secondary_metrics():
    from scripts.positive_report import comparisons, mixture_gate

    rows = []
    for p in ("A", "B", "C"):
        for i, seed in enumerate((42, 123, 456)):
            delta = {"A": 0, "B": (2, 0, -1)[i], "C": (2, 1, -1)[i]}[p]
            rows.append(dict(policy=p, seed=seed, recall_1=90+delta, recall_5=95, recall_10=97,
                             mrr_20=.93))
    _, paired = comparisons(rows, {})
    assert mixture_gate(paired) == "C"
    rows[-1]["recall_10"] -= 1
    _, paired = comparisons(rows, {})
    assert mixture_gate(paired) is None
    diff = next(r for r in paired if r["policy"] == "C" and r["metric"] == "recall_1")
    assert diff["mean"] == pytest.approx(2/3)
    assert diff["sd"] == pytest.approx(np.std([2, 1, -1], ddof=1))
    assert diff["low95"] < 0 < diff["high95"]


def test_published_schedules_and_selection():
    """The committed results can be cross-checked without any local cache or weights."""
    import csv
    from pathlib import Path

    from scripts.positive_report import POLICIES, SEEDS, match_schedule, mixture_gate

    folder = Path(__file__).resolve().parents[1] / "results/sf_xl/small/positive_sampling_study/comparison"

    def read_rows(name):
        with (folder / f"{name}.csv").open() as stream:
            return list(csv.DictReader(stream))

    summaries = read_rows("per_seed")
    schedules = read_rows("schedules")
    logs = read_rows("epochs")
    paired = read_rows("paired")
    assert len(summaries) == 10
    for seed in SEEDS:
        histories = {}
        for policy in POLICIES:
            selected = next(r for r in summaries if r["seed"] == str(seed) and r["policy"] == policy)
            history = [dict(r, epoch=int(r["epoch"]), recall_1=float(r["recall_1"]),
                            mrr_20=float(r["mrr_20"])) for r in logs
                       if r["seed"] == str(seed) and r["policy"] == policy]
            best, stop = select_epoch(history, 5)
            assert stop and best["epoch"] == int(selected["epoch"])
            assert best["recall_1"] == float(selected["recall_1"])
            assert history[-1]["epoch"] == int(selected["stop_epoch"])
            histories[policy] = history
        match_schedule([r for r in schedules if r["seed"] == str(seed)], histories, seed)
    for r in paired:
        r["positive_deltas"] = int(r["positive_deltas"])
        r["mean"] = float(r["mean"])
    assert mixture_gate(paired) is None
