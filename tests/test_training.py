import csv
import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from cosplace_vpr import training
from cosplace_vpr.cache import DescriptorCache
from cosplace_vpr.evaluate import EvaluationData
from cosplace_vpr.mining import (
    FrozenPool, compare_sampling, cosine_terms, cosine_triplet_loss, epoch_loader,
)
from cosplace_vpr.sf_xl import GroundTruth
from cosplace_vpr.train_val import VAL, PreparedTrain
from cosplace_vpr.training import TrainConfig, fit, load_checkpoint, select_epoch, validate_adapter
from cosplace_vpr.triplets import TripletDataset


def test_cosine_hinge_easy_violating_and_hard():
    anchor = torch.tensor([[1., 0.]]).expand(3, -1)
    positive = torch.tensor([[1., 0.], [1., 0.], [0., 1.]])
    negative = torch.tensor([[0., 1.], [0.96, 0.28], [1., 0.]], requires_grad=True)
    loss, pos, neg = cosine_terms(anchor, positive, negative, 0.2)
    torch.testing.assert_close(pos, torch.tensor([1., 1., 0.]))
    torch.testing.assert_close(neg, torch.tensor([0., .96, 1.]))
    torch.testing.assert_close(loss, torch.tensor([0., .16, 1.2]))
    mean = cosine_triplet_loss(anchor, positive, negative)
    assert mean.item() == pytest.approx(1.36 / 3)
    mean.backward()
    torch.testing.assert_close(negative.grad[:, 0], torch.tensor([0., 1/3, 1/3]))


@pytest.fixture
def caches(tmp_path, monkeypatch):
    east = [0, 5, 50, 55, 100, 105]
    xy = np.column_stack((east, np.zeros(len(east))))
    ids = tuple(map(str, east))
    rows = torch.eye(512)[:6].clone()
    rows[1, :2] = torch.tensor([.8, .6])
    rows[2, :3] = torch.tensor([.7, 0., np.sqrt(.51)])
    cache = DescriptorCache(ids, ids, rows, {})
    prepared = PreparedTrain(cache, ids, xy)
    train = tmp_path / "train"
    train.mkdir()
    (train / "manifest.json").write_text("{}")
    val = tmp_path / "val"
    paths = tuple(f"@{i * 100}@0@.jpg" for i in range(6))
    coords = np.column_stack((np.arange(6) * 100, np.zeros(6)))
    truth = GroundTruth(paths, paths, coords, coords, np.arange(7), np.arange(6))
    validation = EvaluationData(rows.clone(), rows.clone(), truth, "val-hash",
                                {"checkpoint_sha256": "model-hash"}, VAL)

    def only_train(folder):
        assert folder == train
        return prepared

    def only_val(folder):
        assert folder == val
        return validation

    monkeypatch.setattr("cosplace_vpr.triplets.load_train", only_train)
    monkeypatch.setattr(training, "load_validation", only_val)
    monkeypatch.setattr("cosplace_vpr.evaluate.load_evaluation_data",
                        lambda *args: pytest.fail("Test V1 was accessed"))
    return train, val, rows, validation


def ordered(dataset, pool, epoch):
    batches = epoch_loader(dataset, pool, epoch, batch_size=4)
    assert batches.num_workers == 0 and not batches.drop_last
    return torch.cat([batch["indices"] for batch in batches])


def test_frozen_pool_and_complete_epoch_order(caches):
    data = TripletDataset(caches[0], seed=42)
    pool = FrozenPool.build(data, 6, 0.2)
    first = ordered(data, pool, 1)
    assert first[first[:, 0] == 0].tolist() == [[0, 1, 2]]
    assert sorted(first[:, 0].tolist()) == list(range(6))
    for triple in first.tolist():
        data.geography.validate(*triple)
    assert pool.stats()["available"] >= 1
    assert not torch.equal(first, ordered(data, pool, 2))
    assert torch.equal(first, ordered(data, pool, 1))
    stats = compare_sampling(data, pool, 4)
    assert stats["random"]["anchor_positive_sha256"] == stats["semi-hard"]["anchor_positive_sha256"]
    assert stats == compare_sampling(data, pool, 4)


def test_empty_pool_falls_back_to_exact_m07_draws(caches):
    data = TripletDataset(caches[0])
    pool = FrozenPool.build(data, 1, 0.2)  # Only self, excluded geographically.
    assert torch.equal(ordered(data, pool, 1), ordered(data, None, 1))
    assert pool.stats()["fallback_count"] == len(data)


def test_selection_uses_unrounded_mrr_then_earliest_epoch():
    scores = [(90., .90), (89., .99), (90., .900000001), (90., .900000001), (89., .95)]
    history = [dict(epoch=i, recall_1=r, mrr_20=m) for i, (r, m) in enumerate(scores)]
    assert select_epoch(history[:2], 2) == (history[0], False)
    assert select_epoch(history[:4], 2) == (history[2], False)
    assert select_epoch(history, 2) == (history[2], True)


class Stub(torch.nn.Module):
    """Test double for the trainer's normalized output and diagnostic interface."""

    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(512))

    def forward(self, x, *, return_diagnostics=False):
        y = F.normalize(x + 0.1 * self.bias, dim=1)
        if return_diagnostics:
            return y, {"residual": self.bias.expand_as(x)}
        return y


def test_validation_rejects_reserved_data_before_scoring(caches, tmp_path):
    with pytest.raises(ValueError, match="Small Validation"):
        validate_adapter(Stub(), replace(caches[3], dataset="Test V1"), TrainConfig())
    for name in ("train_dir", "val_dir"):
        with pytest.raises(ValueError, match="reserved"):
            fit(Stub(), tmp_path / "run", TrainConfig(), **{name: tmp_path / "test_v1"})
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("strategy", ["random", "semi-hard"])
def test_cache_only_training_resume_and_epoch_zero(caches, tmp_path, strategy):
    train, val, rows, validation = caches
    original = rows.clone()
    cfg = TrainConfig(strategy=strategy, batch_size=4, max_epochs=5, patience=2)
    options = dict(train_dir=train, val_dir=val)
    run = tmp_path / "paused"
    model = Stub()
    pilot = fit(model, run, cfg, pilot=True, **options)
    assert pilot["status"] == "paused"
    assert pilot["final"]["steps"] == 2 and pilot["final"]["triplets"] == 6
    assert pilot["final"]["gradient_norm"] > 0
    assert pilot["final"]["parameter_update_norm"] > 0
    assert not model.training
    resumed = Stub()
    result = fit(resumed, run, cfg, resume=True, **options)
    full = Stub()
    fit(full, tmp_path / "full", cfg, **options)
    assert torch.equal(resumed.bias, full.bias)
    assert result["status"] == "early_stopped"
    assert result["final_epoch"] == 2 and result["best_epoch"] == 0
    assert result["initial"]["recall_1"] == 100
    assert not result["improved_over_epoch_zero"]
    saved = Stub()
    optimizer = torch.optim.AdamW(saved.parameters())
    state = load_checkpoint(run / "final_checkpoint.pt", saved, optimizer)
    assert state["epoch"] == 2 and optimizer.state[saved.bias]["step"] == 4
    assert torch.equal(resumed.bias, saved.bias)
    assert load_checkpoint(run / "best_checkpoint.pt", saved)["epoch"] == 0
    assert torch.count_nonzero(saved.bias) == 0
    assert len(json.loads((run / "validation_metrics.json").read_text())) == 3
    with (run / "training_history.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 3
    for cache in (rows, validation.database, validation.queries):
        assert torch.equal(cache, original) and cache.grad is None
    with pytest.raises(FileExistsError):
        fit(Stub(), run, cfg, **options)
    with pytest.raises(ValueError, match="finished"):
        fit(Stub(), run, cfg, resume=True, **options)


def test_effective_rank_and_warning_flags():
    x = torch.tensor([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
    assert training.descriptor_spread(x) == pytest.approx((.5, 2))
    assert training.descriptor_spread(torch.ones_like(x)) == (0., 0.)
    row = dict(epoch=1, descriptor_variance=0., effective_rank=0., scaled_residual_norm=2.,
               gradient_norm=0., parameter_update_norm=0., active_ratio=0., zero_gradient_batches=1,
               zero_update_batches=1, recall_1=1., mrr_20=.2)
    assert len(training.warnings_for(row, dict(row, recall_1=2.))) == 8
    with pytest.raises(FloatingPointError):
        training.warnings_for(dict(row, gradient_norm=float("nan")), row)


@pytest.mark.parametrize("name", ["global", "small"])
def test_mlp_identity_validation_and_reproducible_resume(name, caches, tmp_path):
    from cosplace_vpr.mlp import seeded_mlp, verify_initialization

    train, val, _, _ = caches
    options = dict(train_dir=train, val_dir=val)
    cfg = TrainConfig(seed=123, batch_size=4, max_epochs=2)
    run = tmp_path / "mlp"
    model = seeded_mlp(name, cfg.seed)
    initial = verify_initialization(model, cfg.seed)
    expected_norm = torch.nn.utils.parameters_to_vector(model.parameters()).norm().item()
    pilot = fit(model, run, cfg, pilot=True, **options)
    assert pilot["initial"]["weight_norm"] == expected_norm > 0
    assert pilot["initial"]["max_descriptor_change"] < 1e-6
    assert pilot["initial"]["corrected"] == pilot["initial"]["broken"] == 0
    assert pilot["final"]["parameter_update_norm"] > 0
    assert json.loads((run / "config.json").read_text())["initialization"]["parameters_sha256"] == initial
    with pytest.raises(ValueError, match="fresh seeded"):
        fit(seeded_mlp(name, 42), run, cfg, resume=True, **options)
    resumed = seeded_mlp(name, cfg.seed)
    result = fit(resumed, run, cfg, resume=True, **options)
    full = seeded_mlp(name, cfg.seed)
    single = fit(full, tmp_path / "single", cfg, **options)
    assert result["final"]["triplets_sha256"] == single["final"]["triplets_sha256"]
    assert result["best_epoch"] == single["best_epoch"]
    assert all(torch.equal(p, q) for p, q in zip(resumed.parameters(), full.parameters(), strict=True))


def test_non_mlp_still_requires_all_zero_parameters(caches, tmp_path):
    model = Stub()
    with torch.no_grad():
        model.bias.fill_(1e-8)
    with pytest.raises(ValueError, match="zero-initialized"):
        fit(model, tmp_path / "bad", TrainConfig(), train_dir=caches[0], val_dir=caches[1])
