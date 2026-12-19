"""Static mining tests. All images, vectors and labels here are synthetic."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cosplace_vpr.mining import FrozenPool, distribution, epoch_loader
from cosplace_vpr.static_mining import candidate_masks, policy
from cosplace_vpr.training import TrainConfig, train_epoch
from scripts import mining_study as study


@pytest.fixture
def train(monkeypatch):
    # For anchor 0, row 1 is the only positive. The best non-self match (row 2)
    # is forbidden. Rows 3 and 4 are hard, rows 5 and 6 semi-hard, row 7 easy.
    x = np.arange(132, dtype=float) * 20 + 200
    x[:8] = [0, 25, 49.999, 50, 70, 90, 110, 130]
    rows = torch.eye(512)[:len(x)].clone()
    for i, score in enumerate([.8, .99, .95, .85, .75, .65, .4], start=1):
        rows[i, 0] = score
        rows[i, i] = np.sqrt(1 - score**2)
    prepared = SimpleNamespace(cache=SimpleNamespace(descriptors=rows), image_ids=tuple(range(len(x))),
                               utms=np.column_stack([x, np.zeros_like(x)]))
    monkeypatch.setattr("cosplace_vpr.triplets.load_train", lambda _: prepared)
    return study.TracedTriplets(seed=123)


def test_hinge_boundaries():
    scores = np.array([-np.inf, .25, .5, .5001, .7499, .75, 1.], dtype=np.float32)
    valid, semi, hard = candidate_masks(scores, .75, .25)
    assert np.flatnonzero(valid).tolist() == [1, 2, 3, 4, 5, 6]
    assert np.flatnonzero(semi).tolist() == [3, 4]
    assert np.flatnonzero(hard).tolist() == [5, 6]


def test_geography_and_mixture(train):
    frozen = FrozenPool.build(train, 128, .2)
    scores = dict(zip(frozen.indices[0], frozen.similarities[0]))
    assert all(scores[i] == -np.inf for i in [0, 1, 2])
    assert scores[3] == pytest.approx(.95)  # Exactly 50 m is allowed.
    for fraction, expected in [(0., {5, 6}), (1., {3, 4}), (.25, {3, 4, 5, 6})]:
        selector = policy(frozen, "mixed", hard_fraction=fraction)
        rng = np.random.default_rng(42)
        samples = [selector(0, 1, train.geography, train.descriptors, rng) for _ in range(500)]
        assert set(samples) == expected
        assert selector.stats()["fallback_count"] == 0
        if fraction == .25:
            assert .18 < selector.hard_draws / selector.draws < .32
    assert frozen.draws == 0


def test_single_class_and_controlled_random_separate_from_fallback(train):
    # Only the two hard rows are active in the top four (self and row 2 excluded).
    pool = FrozenPool.build(train, 4, .2)
    rng = np.random.default_rng(7)
    selector = policy(pool, "mixed")
    assert selector(0, 1, train.geography, train.descriptors, rng) in {3, 4}
    assert selector.stats()["mined_hard_count"] == 1
    selector = policy(pool, "mixed", random_fraction=1.)
    n = selector(0, 1, train.geography, train.descriptors, rng)
    train.geography.validate(0, 1, n)
    assert selector.stats()["controlled_random_count"] == 1
    assert selector.stats()["fallback_count"] == 0
    selector.reset_counts()
    assert selector.random_draws == selector.draws == selector.hard_draws == 0


@pytest.mark.parametrize("fraction", [-.01, 1.1, np.nan])
def test_bad_fractions(train, fraction):
    pool = FrozenPool.build(train, 4, .2)
    for name in ("hard_fraction", "random_fraction"):
        with pytest.raises(ValueError, match="fractions"):
            policy(pool, "mixed", **{name: fraction})


def ordered(train, selector):
    return torch.cat([b["indices"] for b in epoch_loader(train, selector, 1, 16)])


@pytest.mark.parametrize("strategy", ["semi-hard", "mixed"])
def test_empty_pool_matches_m07_exactly(train, strategy):
    selector = policy(FrozenPool.build(train, 1, .2), strategy)
    assert torch.equal(ordered(train, selector), ordered(train, None))
    assert selector.stats()["fallback_count"] == len(train)


def test_exact_original_order_positive_pairing_and_determinism(train):
    original = FrozenPool.build(train, TrainConfig().pool_size, .2)
    before = ordered(train, original)
    assert torch.equal(before, ordered(train, policy(original, "semi-hard")))
    assert TrainConfig().strategy == "semi-hard" and original.indices.shape[1] == 128
    mixed = policy(original, "mixed")
    one = ordered(train, mixed)
    assert torch.equal(one, ordered(train, mixed))
    assert torch.equal(one[:, :2], before[:, :2])
    for a, p, n in one.tolist():
        train.geography.validate(a, p, n)
        assert len({a, p, n}) == 3
    summary, examples = study.candidate_summary(train, mixed)
    assert summary["valid_total"] == sum(summary[f"{c}_total"] for c in ("easy", "semi", "hard"))
    assert summary["easy_only"] + summary["no_valid"] == mixed.stats()["fallback_count"]
    assert examples and all(x["distance_m"] >= 50 for x in examples)


@pytest.mark.parametrize("architecture", ["small", "large", "global"])
@pytest.mark.parametrize("strategy", ["mixed", "semi-hard"])
def test_pinned_adapter_training(train, architecture, strategy):
    item = next(i for i in study.load_plan() if i["architecture"] == architecture)
    model = study.fresh_model(item)
    cfg = replace(TrainConfig(), seed=train.seed, pool_size=130)
    selector = policy(FrozenPool.build(train, cfg.pool_size, cfg.margin), strategy)
    sample = distribution(train, selector, cfg.margin, cfg.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    row = train_epoch(model, train, opt, selector, 1, cfg)
    train.audit(row)
    for key in ("anchor_positive_sha256", "triplets_sha256", "fallback_count"):
        assert row[key] == sample[key]
    assert row["parameter_update_norm"] > 0 and row["gradient_norm"] > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_pools_are_immutable_and_digest_checked(train, tmp_path, monkeypatch):
    monkeypatch.setattr(study, "TRAIN_CACHE", tmp_path)
    (tmp_path / "manifest.json").write_text("{}")
    study.build_pool(tmp_path, 8)
    pool, _ = study.load_pool(tmp_path, 8)
    assert not pool.similarities.flags.writeable
    with pytest.raises(FileExistsError):
        study.build_pool(tmp_path, 8)
    (tmp_path / "pools/8/indices.npy").write_bytes(b"bad")
    with pytest.raises(ValueError, match="digest mismatch"):
        study.load_pool(tmp_path, 8)


def test_paired_extension_rule():
    from scripts.mining_report import aggregate, qualifies
    fields = ("recall_1", "recall_5", "recall_10")
    baseline = {s: dict.fromkeys(fields, v) for s, v in zip(study.SEEDS, [90., 89., 91.])}
    rows = [dict(seed=s, **baseline[s]) for s in reversed(study.SEEDS)]
    rows[0]["recall_1"] += .25
    assert not qualifies(aggregate(rows, fields, baseline))
    rows[1]["recall_1"] += .5
    results = list(aggregate(rows, fields, baseline))
    assert qualifies(results)
    assert results[0]["delta_mean"] == .25 and results[0]["delta_sd"] == .25
    assert results[0]["delta_low"] < 0 < results[0]["delta_high"]
    rows[2]["recall_5"] -= .01
    assert not qualifies(aggregate(rows, fields, baseline))
    with pytest.raises(ValueError, match="one row per seed"):
        list(aggregate(rows[:2], fields, baseline))


def test_corrected_and_broken_include_misses():
    assert study.transitions(np.array([1, 0, 3, 1, 1]), np.array([0, 1, 1, 1, 2])) == {
        "corrected": 2, "broken": 2}
