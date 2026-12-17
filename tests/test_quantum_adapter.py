import pytest
import torch
from torch.nn.functional import normalize

pytest.importorskip("pennylane")
from cosplace_vpr.mining import cosine_triplet_loss
from cosplace_vpr.quantum import QuantumConfig, QuantumCore
from cosplace_vpr.quantum_adapter import QuantumResidualAdapter


@pytest.mark.parametrize("qubits,count", [(9, 81), (7, 63), (5, 45)])
def test_probability_adapter_active_gradient_and_reference(qubits, count, monkeypatch):
    core = QuantumCore(QuantumConfig(qubits))
    adapter = QuantumResidualAdapter(core)
    assert [p.numel() for p in adapter.parameters() if p.requires_grad] == [count]
    x = normalize(torch.randn(12, 512, generator=torch.Generator().manual_seed(42)))
    before = x.clone()
    cache = adapter.prepare_reference(x, batch_size=5)
    assert not cache.probabilities.requires_grad
    torch.testing.assert_close(cache.probabilities.sum(-1), torch.ones_like(cache.probabilities[..., 0]))
    calls = []
    core.register_forward_hook(lambda *args: calls.append(1))
    monkeypatch.setattr(adapter, "prepare_reference", lambda *a: pytest.fail("Reference rerun"))
    y, details = adapter(x, reference=cache, return_diagnostics=True)
    assert calls == [1] and y.shape == (12, 512)
    assert torch.isfinite(y).all() and torch.equal(x, before)
    torch.testing.assert_close(y.norm(dim=1), torch.ones(12))
    torch.testing.assert_close(details["residual"], torch.zeros_like(details["residual"]),
                               rtol=0, atol=1e-14)
    torch.testing.assert_close(y, x, atol=1e-6, rtol=0)
    loss = cosine_triplet_loss(*y.chunk(3))
    assert loss.item() > 0
    loss.backward()
    assert torch.isfinite(core.theta.grad).all() and core.theta.grad.norm() > 1e-10
    assert core._initial_theta.grad is None and cache.probabilities.grad is None
    with torch.no_grad():
        core.theta[0, 0, 0] += 0.2
        ids = torch.tensor([3, 0, 2])
        rows = x[ids]
        y, details = adapter(rows, reference=cache, indices=ids, return_diagnostics=True)
        out = core(rows)
        expected = out.block_norms[..., None] * (out.states.abs()**2 - cache.probabilities[ids])
        assert expected.norm() > 0
        torch.testing.assert_close(details["residual_blocks"], expected)
        torch.testing.assert_close(y, normalize(rows + 0.1*expected.flatten(1), dim=1).float())
        torch.testing.assert_close(y.norm(dim=1), torch.ones(3))


def test_frozen_reference_after_parameter_change_and_zero_blocks():
    core = QuantumCore(QuantumConfig(5, chunk_size=7))
    adapter = QuantumResidualAdapter(core)
    rows = torch.zeros(2, 512)
    rows[:, :2] = torch.tensor([0.6, -0.8])
    ref = adapter.prepare_reference(rows)
    with torch.no_grad():
        core.theta.add_(0.1)
    recomputed = adapter.prepare_reference(rows)
    torch.testing.assert_close(ref.probabilities, recomputed.probabilities, rtol=0, atol=0)
    y, info = adapter(rows, return_diagnostics=True)
    assert torch.isfinite(y).all()
    assert info["residual_blocks"][:, 0].norm() > 0
    assert torch.count_nonzero(info["residual_blocks"][:, 1:]) == 0
    assert not torch.equal(core.theta, core.initial_theta)


def test_reference_cache_identity():
    model = QuantumResidualAdapter(QuantumCore(QuantumConfig(7)))
    rows = normalize(torch.randn(2, 512))
    ref = model.prepare_reference(rows)
    with pytest.raises(ValueError, match="descriptor"):
        model(rows.flip(0), reference=ref)
    for cfg in (QuantumConfig(7, seed=13), QuantumConfig(5)):
        with pytest.raises(ValueError, match="snapshot"):
            QuantumResidualAdapter(QuantumCore(cfg))(rows, reference=ref)
