import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cosplace_vpr.contrastive import (
    contrastive_terms, geographic_masks, grouped_indices, multi_positive_loss, validate_groups,
)
from cosplace_vpr.mining import FrozenPool, cosine_triplet_loss, epoch_loader
from cosplace_vpr.triplets import TripletDataset


def example():
    # 1 and 2 are distinct positive views. 3 is in the exclusion band.
    xy = np.column_stack(([0, 25, 10, 25.01, 50, 80], np.zeros(6)))
    ids = torch.tensor([[0, 0, 1, 2, 1, 3, 4, 4, 5]])
    x = torch.zeros(6, 512, dtype=torch.double)
    x[:, 0] = torch.tensor([1., 0., .6, 1., -.8, 0.], dtype=torch.double)
    x[:, 1] = torch.sqrt(1-x[:, 0].square())
    return x, ids, xy


def test_independent_positive_averaged_reference_and_duplicate_masks():
    x, ids, xy = example()
    p, n = geographic_masks(ids, xy)
    assert p.tolist() == [[False, True, True, False, False, False, False, False]]
    assert n.tolist() == [[False, False, False, False, False, True, False, True]]
    # Row 5 is identical to row 1 in descriptor space, yet geographically distant.
    z = x[ids].requires_grad_()
    loss = multi_positive_loss(z, ids, xy, .2)
    denom = sum(math.exp(s/.2) for s in (0., .6, -.8, 0.))
    expected = -sum(math.log(math.exp(s/.2)/denom) for s in (0., .6))/2
    assert loss.item() == pytest.approx(expected, abs=1e-12)
    loss.backward()
    assert z.grad[0].norm(dim=1).gt(0).tolist() == [True, False, True, True, False, False, True, False, True]


def test_gradients_and_cold_temperature():
    x, ids, xy = example()
    gen = torch.Generator().manual_seed(7)
    short = torch.randn(1, ids.size(1), 3, generator=gen, dtype=torch.double, requires_grad=True)
    def objective(t):
        return multi_positive_loss(torch.nn.functional.pad(t, (0, 509)), ids, xy, .07)
    assert torch.autograd.gradcheck(objective, (short,))
    z = x[ids].requires_grad_()
    loss = multi_positive_loss(z, ids, xy, 1e-8)
    loss.backward()
    assert loss.item() == pytest.approx(3e7) and torch.isfinite(z.grad).all()
    for temp in (-1, 0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            multi_positive_loss(z, ids, xy, temp)
    with pytest.raises(FloatingPointError):
        multi_positive_loss(z * float("inf"), ids, xy, .1)


def test_overlapping_groups_masked_independently():
    x, _, xy = example()
    ids = torch.tensor([[0, 1, 2, 4, 5], [4, 1, 2, 0, 5]])
    p, n = geographic_masks(ids, xy)
    assert p[:, 0].all() and p[0, 1] and not p[1, 1] and not n[1, 1]
    assert n[1, 2] and n[0, 2]
    with pytest.raises(ValueError):
        contrastive_terms(x[ids], p, p, .1)
    with pytest.raises(ValueError):
        contrastive_terms(x[ids], p, torch.zeros_like(n), .1)
    assert multi_positive_loss(x[ids], ids, xy, .1) == pytest.approx(
        sum(multi_positive_loss(x[row], row, xy, .1).item() for row in ids.split(1))/2)


@pytest.fixture
def data(monkeypatch):
    east = np.arange(36) * 5.
    rows = torch.nn.functional.normalize(torch.randn(36, 512, generator=torch.Generator().manual_seed(1)))
    train = SimpleNamespace(cache=SimpleNamespace(descriptors=rows), image_ids=tuple(range(36)),
                            utms=np.column_stack((east, np.zeros(len(east)))))
    monkeypatch.setattr("cosplace_vpr.triplets.load_train", lambda _: train)
    return TripletDataset(seed=42)


@pytest.mark.parametrize("size", [1, 32])
def test_nested_draws_determinism_and_geography(data, size):
    pool = FrozenPool.build(data, size, .2)
    original = torch.cat([b["indices"] for b in epoch_loader(data, pool, 1, 8)])
    groups, mined = grouped_indices(data, pool, 1, 8)
    assert torch.equal(original, groups[:, [0, 1, 5]])
    assert torch.equal(groups, grouped_indices(data, pool, 1, 8)[0])
    assert not torch.equal(groups, grouped_indices(data, pool, 2, 8)[0])
    assert torch.equal(groups[:, :6], grouped_indices(data, pool, 1, 8, 4, 1)[0])
    assert torch.equal(original, grouped_indices(data, pool, 1, 8, 1, 1)[0])
    assert all(len(set(row)) == 9 for row in groups.tolist())
    p, n = geographic_masks(groups, data.geography.utms)
    assert p[:, :4].all() and n[:, 4:].all()
    assert mined == 0 if size == 1 else mined > 0
    groups[0, -1] = groups[0, 1]
    with pytest.raises(ValueError, match="geographic"):
        validate_groups(groups, data.geography, 4)


def test_triplet_loss_unchanged_and_one_one_logistic():
    x, _, xy = example()
    ids = torch.tensor([[0, 2, 5]])
    assert cosine_triplet_loss(*x[ids].unbind(1)).item() == 0.
    assert multi_positive_loss(x[ids], ids, xy, .1).item() == pytest.approx(math.log1p(math.exp(-6)))


@pytest.mark.parametrize("name", ["linear", "mlp"])
def test_identity_training_and_roundtrip(name, data, tmp_path):
    from cosplace_vpr.training import TrainConfig, load_checkpoint
    from scripts.contrastive_study import fresh_model, train_epoch

    model, _ = fresh_model(name, 42)
    original = data.descriptors.clone()
    torch.testing.assert_close(model(original), original, rtol=0, atol=1e-6)
    cfg = TrainConfig(batch_size=8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    ids, _ = grouped_indices(data, FrozenPool.build(data, 12, .2), 1, 8)
    row = train_epoch(model, optimizer, data, ids, 4, .1, cfg, 1)
    assert row["valid_positives"] == row["valid_negatives"] == len(data)*4
    assert row["gradient_norm"] > 0 and row["parameter_update_norm"] > 0
    assert row["nonfinite_steps"] == 0 and torch.equal(data.descriptors, original)
    assert all(p.grad.norm() > 0 for p in model.parameters())
    file = tmp_path / "weights.pt"
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict()), file)
    clone, _ = fresh_model(name, 42)
    load_checkpoint(file, clone, torch.optim.AdamW(clone.parameters()))
    assert torch.equal(model(original), clone(original))
    next(clone.parameters()).register_hook(lambda g: torch.full_like(g, float("nan")))
    with pytest.raises(FloatingPointError, match="gradient"):
        train_epoch(clone, torch.optim.AdamW(clone.parameters()), data, ids, 4, .1, cfg, 1)


def test_exhausted_classes_have_no_extra_weight(data):
    pool = FrozenPool.build(data, 10, .2)
    ids, _ = grouped_indices(data, pool, 2, 8, 12, 35)
    p, n = geographic_masks(ids, data.geography.utms)
    order = ids[:, 0].numpy()
    np.testing.assert_array_equal(p.sum(1).numpy(), data.geography.positive_counts[order])
    np.testing.assert_array_equal(n.sum(1).numpy(), data.geography.negative_counts[order])
    assert torch.isfinite(multi_positive_loss(data.descriptors[ids], ids, data.geography.utms, .2))


def test_repeated_row_across_groups_accumulates_gradients():
    x, _, xy = example()
    ids = torch.tensor([[0, 1, 2, 4], [4, 1, 2, 0]])
    x.requires_grad_()
    joint = torch.autograd.grad(multi_positive_loss(x[ids], ids, xy, .2), x)[0]
    separate = [torch.autograd.grad(multi_positive_loss(x[r], r, xy, .2), x)[0]
                for r in ids.split(1)]
    torch.testing.assert_close(joint, sum(separate) / 2)


def test_pilot_tie_is_deterministic_and_incomplete_pilot_fails(tmp_path):
    from scripts.contrastive_study import MODELS, TEMPS, Spec, save, select_temperature

    for temp in reversed(TEMPS):
        for name in MODELS:
            path = Spec(name, "C", temp, True).path(tmp_path, 42)
            path.mkdir(parents=True)
            save(path / "summary.json", dict(status="pilot_complete", final_epoch=3,
                                              best=dict(recall_1=90., mrr_20=.9)))
    assert select_temperature(tmp_path)["temperature"] == .07
    (path / "summary.json").write_text('{"status":"running"}')
    with pytest.raises(ValueError, match="Incomplete"):
        select_temperature(tmp_path)


def test_paired_contrasts_use_matching_seeds():
    from scripts.contrastive_report import DIAGNOSTICS, METRICS, summarize
    from scripts.contrastive_study import MODELS, SEEDS

    fields = (*METRICS, *DIAGNOSTICS, "corrected", "broken", "train_seconds", "adapter_ms")
    rows = [dict(model=m, arm=a, seed=s, **dict.fromkeys(fields, float(s + j)))
            for m in MODELS for j, a in enumerate("ABCD") for s in SEEDS]
    _, contrasts = summarize(rows[::-1])
    row = next(r for r in contrasts if r["model"] == "linear" and r["comparison"] == "C-B"
               and r["metric"] == "recall_1")
    assert row["mean"] == row["low"] == row["high"] == 1
    assert row["sd"] == 0
    with pytest.raises(ValueError):
        summarize(rows[:-1])
