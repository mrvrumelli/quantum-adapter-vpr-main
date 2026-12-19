"""The MLPs share the same ranking loss and output contract as the linear adapters."""

import pytest
import torch
from torch.nn import functional as F

from cosplace_vpr.mining import cosine_triplet_loss
from cosplace_vpr.mlp import MODELS, seeded_mlp, verify_initialization


@pytest.mark.parametrize("name,width,hidden,count", [
    ("global", 512, 128, 131712), ("small", 32, 64, 4192),
])
def test_initialization_and_seed(name, width, hidden, count):
    before = torch.random.get_rng_state()
    model = seeded_mlp(name, 123)
    assert torch.equal(before, torch.random.get_rng_state())
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == count
    assert model.fc1.weight.shape == (hidden, width)
    assert model.fc2.weight.shape == (width, hidden)
    assert isinstance(model.activation, torch.nn.GELU)
    assert model.fc1.weight.norm() > 0
    assert all(torch.count_nonzero(p) == 0 for p in model.fc2.parameters())
    sha = verify_initialization(model, 123)
    assert verify_initialization(seeded_mlp(name, 123), 123) == sha
    assert verify_initialization(seeded_mlp(name, 456), 456) != sha
    with pytest.raises(ValueError, match="seed"):
        verify_initialization(model, 456)
    x = F.normalize(torch.randn(7, 512), dim=1)
    original = x.clone()
    y, info = model(x, return_diagnostics=True)
    assert torch.equal(x, original)
    assert y.shape == info["residual"].shape == (7, 512)
    assert torch.count_nonzero(info["residual"]) == 0
    assert torch.equal(info["pre_normalization"], x)
    torch.testing.assert_close(y, x, rtol=0, atol=1e-6)


@pytest.mark.parametrize("name", MODELS)
def test_gradient_is_delayed_exactly_one_step(name):
    model = seeded_mlp(name, 42)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    x = F.normalize(torch.randn(24, 512, generator=torch.Generator().manual_seed(7)), dim=1)
    for step in (0, 1):
        optimizer.zero_grad(set_to_none=True)
        loss = cosine_triplet_loss(*model(x).chunk(3), margin=.2)
        assert torch.isfinite(loss) and loss > 0
        loss.backward()
        for p in model.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()
        assert all(p.grad.norm() > 0 for p in model.fc2.parameters())
        for p in model.fc1.parameters():
            if step == 0:
                assert torch.count_nonzero(p.grad) == 0
            else:
                assert p.grad.norm() > 0
        optimizer.step()
    assert x.grad is None
    with pytest.raises(ValueError, match="fresh seeded"):
        verify_initialization(model, 42)


@pytest.mark.parametrize("name", MODELS)
def test_nonzero_residual_matches_independent_formula(name):
    model = seeded_mlp(name, 123)
    gen = torch.Generator().manual_seed(19)
    with torch.no_grad():
        model.fc2.weight.normal_(std=.03, generator=gen)
        model.fc2.bias.normal_(std=.01, generator=gen)
    # A non-contiguous batch also checks descriptor row isolation.
    x = F.normalize(torch.randn(512, 5, generator=gen), dim=0).T
    blocks = x.split(32 if name == "small" else 512, dim=1)
    outputs = [model.fc2(F.gelu(model.fc1(block))) for block in blocks]
    raw = torch.cat(outputs, dim=1)
    y, info = model(x, return_diagnostics=True)
    assert torch.equal(y, model(x))
    torch.testing.assert_close(info["residual"], raw)
    torch.testing.assert_close(y, F.normalize(x + .1 * raw, dim=1))
    torch.testing.assert_close(y.norm(dim=1), torch.ones(len(x)))
    torch.testing.assert_close(y, torch.cat([model(row) for row in x.split(1)]))


@pytest.mark.parametrize("name", MODELS)
def test_shape_finiteness_and_rejecting_corruption(name):
    model = seeded_mlp(name, 42)
    for shape in ((512,), (2, 511), (1, 16, 32)):
        with pytest.raises(ValueError, match="shape"):
            model(torch.zeros(shape))
    assert torch.isfinite(model(torch.zeros(2, 512))).all()
    assert torch.isfinite(model(torch.full((2, 512), 1e-30))).all()
    for layer in ("fc1", "fc2"):
        for bad in (1., float("nan")):
            model = seeded_mlp(name, 42)
            with torch.no_grad():
                getattr(model, layer).bias[0] = bad
            with pytest.raises(ValueError, match="fresh seeded"):
                verify_initialization(model, 42)


def test_study_checks_original_protocol_and_stopping():
    from cosplace_vpr.training import TrainConfig
    from scripts.mlp_report import verify_schedule
    from scripts.mlp_study import check_protocol

    with pytest.raises(ValueError, match="archived"):
        check_protocol(TrainConfig(pool_size=512))
    cfg = TrainConfig()
    history = [dict(epoch=0, recall_1=90., mrr_20=.9)]
    history.extend(dict(epoch=e, triplets=59650, steps=234, learning_rate=.001,
                        recall_1=90., mrr_20=.91) for e in range(1, 8))
    # Tied R@1, better MRR, then exact ties. Epoch one wins.
    assert verify_schedule(history[:7], cfg)["epoch"] == 1
    with pytest.raises(ValueError, match="after stopping"):
        verify_schedule(history, cfg)
    with pytest.raises(ValueError, match="Incomplete"):
        verify_schedule(history[:5], cfg)


def test_paired_statistics_use_seed_and_include_missed_queries():
    import numpy as np
    from scripts.mlp_report import changes, summarize

    rows = [dict(model="small_linear", seed=k, recall_1=v)
            for k, v in [(42, 91.), (123, 92.), (456, 93.)]]
    rows += [dict(model="small_mlp", seed=k, recall_1=v)
             for k, v in [(456, 94.), (42, 90.), (123, 92.)]]
    result = list(summarize(rows))[-1]
    assert result["mlp_minus_linear"] == 0 and result["paired_sd"] == 1
    assert result["paired_low"] < 0 < result["paired_high"]
    assert changes(np.array([0, 1, 1, 2]), np.array([1, 0, 1, 1])) == {
        "corrected": 2, "broken": 1}
