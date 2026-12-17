import torch
from torch.nn.functional import normalize

from cosplace_vpr import train_adapter
from cosplace_vpr.adapters import GlobalResidualAdapter
from cosplace_vpr.mining import cosine_triplet_loss


def test_branch_training_entry_point(monkeypatch):
    calls = []
    monkeypatch.setattr(train_adapter, "run_cli", lambda *args: calls.append(args))
    train_adapter.main(["--pilot"])
    assert calls == [(GlobalResidualAdapter, "global", ["--pilot"])]


def test_active_cosine_triplet_updates_existing_adapter():
    model = GlobalResidualAdapter()
    params = list(model.parameters())
    assert sum(p.numel() for p in params if p.requires_grad) == 262656
    assert all(torch.count_nonzero(p) == 0 for p in params)
    optimizer = torch.optim.AdamW(params, lr=0.001, weight_decay=0.0001)
    source = normalize(torch.randn(12, 512, generator=torch.Generator().manual_seed(42)), dim=1)
    original = source.clone()
    a, p, n = model(source).chunk(3)
    loss = cosine_triplet_loss(a, p, n)
    assert loss.item() > 0
    loss.backward()
    for param in params:
        assert torch.isfinite(param.grad).all() and param.grad.norm() > 0
    optimizer.step()
    assert all(param.norm() > 0 for param in params)
    assert source.grad is None and torch.equal(source, original)
