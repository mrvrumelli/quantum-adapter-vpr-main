"""Check the large branch's public entry point and classical layout agreement."""

import pytest
import torch

pytest.importorskip("pennylane")
from cosplace_vpr.adapters import LargeResidualAdapter
from cosplace_vpr.quantum_core import LargeQuantumCore
from scripts.m06b1 import TRAIN, objective, synthetic, train_sample


def test_large_quantum_matches_classical_block_order():
    core = LargeQuantumCore()
    assert core.config.num_qubits == 7
    assert core.theta.shape == (3, 7, 3)
    assert [p.numel() for p in core.parameters()] == [63]
    x = synthetic(3)
    with torch.no_grad():
        _, info = LargeResidualAdapter()(x, return_diagnostics=True)
    out = core(x)
    assert out.states.shape == (3, 4, 128)
    assert torch.equal(out.original_blocks, info["input_blocks"])
    reordered = out.original_blocks.flip((0, 1)).flatten(1)
    torch.testing.assert_close(core(reordered).states, out.states.flip((0, 1)))


def test_large_quantum_configuration_and_chunked_gradient():
    x = synthetic(3)
    model = LargeQuantumCore(num_layers=2, seed=19, init_std=0.1, chunk_size=2)
    full = LargeQuantumCore(num_layers=2, seed=19, init_std=0.1)
    assert model.theta.shape == (2, 7, 3)
    assert model.config.seed == 19 and model.config.init_std == 0.1
    assert model.config.chunk_size == 2
    a, b = model(x).states, full(x).states
    torch.testing.assert_close(a, b)
    objective(a).backward()
    objective(b).backward()
    torch.testing.assert_close(model.theta.grad, full.theta.grad)
    assert (model.theta.grad.flatten(1).norm(dim=1) > 0).all()


def test_large_quantum_training_sample():
    if not (TRAIN / "descriptors.npz").exists():
        pytest.skip("Optional M07 training cache is absent")
    x, _ = train_sample()
    model = LargeQuantumCore()
    out = model(x)
    assert out.states.shape == (4, 4, 128)
    assert torch.equal(out.original_descriptors, x)
    torch.testing.assert_close(out.block_norms, x.reshape(4, 4, 128).double().norm(dim=-1))
    torch.testing.assert_close(out.states.norm(dim=-1), torch.ones_like(out.block_norms))
    objective(out.states).backward()
    assert torch.isfinite(model.theta.grad).all() and model.theta.grad.norm() > 0
