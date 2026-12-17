"""Small independent matrix reference and synthetic differentiability checks."""

import io
import math

import numpy as np
import pytest
import torch
from torch.nn.functional import normalize

qml = pytest.importorskip("pennylane")
from cosplace_vpr.quantum import (
    QuantumConfig, QuantumCore, amplitude_encode, split_blocks, state_circuit,
)


def inputs(batch=2):
    return normalize(torch.randn(batch, 512, generator=torch.Generator().manual_seed(17)))


def probe(states):
    # Test-only linear functional, sensitive to phase as well as real components.
    weights = torch.linspace(-1, 1, states.shape[-1], dtype=torch.double)
    return (states.real * weights + states.imag * weights.cos()).sum()


@pytest.mark.parametrize("kwargs", [
    {"num_qubits": 0}, {"num_qubits": 8}, {"num_qubits": 5.0},
    {"num_layers": 0}, {"num_layers": -1}, {"num_layers": 1.5}, {"num_layers": True},
    {"seed": -1}, {"seed": 2**64}, {"seed": False}, {"init_std": -0.1},
    {"init_std": math.inf}, {"init_std": math.nan}, {"chunk_size": 0},
    {"chunk_size": False}, {"chunk_size": 2.5},
])
def test_bad_configuration(kwargs):
    with pytest.raises(ValueError):
        QuantumConfig(**{"num_qubits": 5, **kwargs})


@pytest.mark.parametrize("x", [
    torch.zeros(512), torch.zeros(0, 512), torch.zeros(3, 511), torch.zeros(2, 1, 512),
    torch.ones(1, 512, dtype=torch.long), torch.zeros(1, 512, dtype=torch.complex128),
    torch.full((1, 512), float("nan")), torch.full((1, 512), float("inf")),
    torch.empty(1, 512, device="meta"),
])
def test_bad_descriptors(x):
    with pytest.raises(ValueError):
        QuantumCore(QuantumConfig(5))(x)


@pytest.mark.parametrize("n,blocks,width,parameters,cnots", [
    (9, 1, 512, 81, 24), (7, 4, 128, 63, 18), (5, 16, 32, 45, 12),
])
def test_layout_parameters_and_actual_gate_sequence(n, blocks, width, parameters, cnots):
    cfg = QuantumConfig(n)
    core = QuantumCore(cfg)
    assert (cfg.block_count, cfg.block_size) == (blocks, width)
    assert core.theta.shape == (3, n, 3)
    assert list(core.parameters()) == [core.theta]
    assert sum(p.numel() for p in core.parameters() if p.requires_grad) == parameters
    x = torch.arange(2048, dtype=torch.float32).reshape(2, 1024)[:, ::2]
    parts = split_blocks(x, cfg)
    assert torch.equal(parts, torch.stack(x.split(width, dim=1), dim=1))
    assert torch.equal(parts.flatten(1), x)
    angles = torch.arange(parameters, dtype=torch.double).reshape_as(core.theta)
    tape = qml.workflow.construct_tape(core.circuit)(amplitude_encode(parts)[0][0, 0], angles)
    prep, *ops = tape.operations
    assert prep.name == "StatePrep" and list(prep.wires) == list(range(n))
    assert len(ops) == parameters + cnots
    assert tape.shots.total_shots is None and len(tape.measurements) == 1
    assert isinstance(tape.measurements[0], qml.measurements.StateMP)
    expected = []
    for layer in angles:
        for axis, name in enumerate(("RY", "RZ", "RY")):
            expected.extend((name, [i], [layer[i, axis].item()]) for i in range(n))
        expected.extend(("CNOT", [i, i + 1], []) for i in range(n - 1))
    assert [(op.name, list(op.wires), op.parameters) for op in ops] == expected


@pytest.mark.parametrize("dtype,tiny", [(torch.float32, 1e-35), (torch.float64, 1e-300)])
def test_signed_amplitude_zero_and_tiny(dtype, tiny):
    x = torch.zeros(1, 512, dtype=dtype)
    x[0, :2] = torch.tensor([-3., 4.])
    x[0, 64:66] = torch.tensor([-tiny, tiny], dtype=dtype)
    before = x.clone()
    cfg = QuantumConfig(5)
    amp, norms, valid = amplitude_encode(split_blocks(x, cfg))
    assert valid.nonzero().tolist() == [[0, 0], [0, 2]]
    assert norms[0, 0] == 5 and not norms[~valid].any()
    assert math.isclose(norms[0, 2].item(), math.sqrt(2)*tiny, rel_tol=1e-6)
    assert amp[0, 0, :2].tolist() == pytest.approx([-0.6, 0.8])
    assert amp[0, 2, :2].tolist() == pytest.approx([-2**-0.5, 2**-0.5])
    assert torch.equal(amp[~valid], torch.eye(32, dtype=torch.double)[0].expand(14, -1))
    torch.testing.assert_close(amp.norm(dim=-1), torch.ones_like(norms))
    out = QuantumCore(cfg)(x)
    assert torch.equal(out.valid_block_mask, valid) and torch.equal(out.zero_block_mask, ~valid)
    assert torch.equal(out.block_norms, norms) and torch.isfinite(out.states).all()
    assert torch.equal(out.original_descriptors, before) and torch.equal(x, before)
    assert torch.equal(out.states[0, 1], out.states[0, 3])


def test_snapshot_rng_and_serialization():
    cfg = QuantumConfig(7, num_layers=2, seed=13, init_std=0.07)
    before = torch.random.get_rng_state()
    core = QuantumCore(cfg)
    assert torch.equal(before, torch.random.get_rng_state())
    expected = torch.randn(2, 7, 3, generator=torch.Generator().manual_seed(13),
                           dtype=torch.float64) * 0.07
    assert torch.equal(core.theta, expected) and torch.equal(core.initial_theta, expected)
    assert torch.equal(core.theta, QuantumCore(cfg).theta)
    restored = QuantumCore(QuantumConfig(7, num_layers=2))
    assert not torch.equal(restored.theta, expected)
    snapshot = dict(core.named_buffers())["_initial_theta"]
    assert snapshot.data_ptr() != core.theta.data_ptr() and not snapshot.requires_grad
    core.initial_theta.zero_()
    with torch.no_grad():
        core.theta[0, 0, 0] = 0.3  # distinguish saved angles and snapshot
    x = inputs()
    y = core(x).states
    probe(y).backward()
    assert torch.equal(snapshot, expected) and snapshot.grad is None
    state = io.BytesIO()
    torch.save(core.state_dict(), state)
    state.seek(0)
    restored.load_state_dict(torch.load(state, weights_only=True))
    assert torch.equal(restored.initial_theta, expected)
    assert torch.equal(restored.theta, core.theta)
    torch.testing.assert_close(restored(x).states, y, rtol=0, atol=1e-14)


def dense_reference(amplitudes, theta):
    """Three qubits only. Explicit Kronecker products and basis permutations."""
    assert theta.shape[1] == 3
    state = amplitudes.astype(complex).T
    for layer in theta:
        for axis in range(3):
            gate = np.eye(1)
            for angle in layer[:, axis]:
                c, s = np.cos(angle / 2), np.sin(angle / 2)
                rotation = (np.diag([c - 1j*s, c + 1j*s]) if axis == 1
                            else np.array([[c, -s], [s, c]]))
                gate = np.kron(gate, rotation)
            state = gate @ state
        # Columns are images of |000>, |001>, ..., |111>.
        state = np.eye(8)[:, [0, 1, 2, 3, 6, 7, 4, 5]] @ state
        state = np.eye(8)[:, [0, 1, 3, 2, 4, 5, 7, 6]] @ state
    return state.T


@pytest.mark.parametrize("depth", [1, 3])
def test_independent_matrix_reference(depth):
    rows = np.vstack([np.eye(8), np.ones(8), [-3, 0, 1, 2, 0, -1, 4, 5]])
    amplitudes = rows / np.linalg.norm(rows, axis=1, keepdims=True)
    theta = np.random.default_rng(42).normal(size=(depth, 3, 3))
    result = state_circuit(3)(torch.from_numpy(amplitudes), torch.from_numpy(theta))
    np.testing.assert_allclose(result.numpy(), dense_reference(amplitudes, theta),
                               atol=1e-13, rtol=0)


def test_basis_order_and_zero_angles_still_entangle():
    states = state_circuit(3)(torch.eye(8, dtype=torch.double), torch.zeros(1, 3, 3).double())
    # |100> -> |110> -> |111> under the forward linear CNOT chain.
    expected = torch.eye(8, dtype=torch.complex128)[[0, 1, 3, 2, 7, 6, 4, 5]]
    torch.testing.assert_close(states, expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize("n", [5, 7, 9])
def test_batch_chunk_independence_and_shared_gradients(n):
    cfg = QuantumConfig(n)
    core = QuantumCore(cfg)
    x = inputs(3)
    out = core(x)
    states = out.states
    assert states.shape == (3, cfg.block_count, cfg.block_size)
    assert states.dtype == torch.complex128 and states.device.type == "cpu"
    assert states.requires_grad and states.imag.abs().max() > 0
    assert torch.isfinite(states).all()
    torch.testing.assert_close(states.norm(dim=2), torch.ones_like(out.block_norms))
    torch.testing.assert_close(out.block_norms, out.original_blocks.double().norm(dim=2))
    torch.testing.assert_close(states, core(x).states, atol=1e-14, rtol=0)
    individual = torch.cat([core(row).states for row in x.split(1)])
    torch.testing.assert_close(states, individual, atol=1e-13, rtol=0)
    permuted = out.original_blocks.flip((0, 1)).flatten(1)
    torch.testing.assert_close(core(permuted).states, states.flip((0, 1)), atol=1e-13, rtol=0)
    assert not torch.allclose(states[0], states[1])
    if cfg.block_count > 1:
        assert not torch.allclose(states[0, 0], states[0, 1])
    grad, = torch.autograd.grad(probe(states), core.theta, retain_graph=True)
    chunked = QuantumCore(QuantumConfig(n, chunk_size=cfg.block_count + 1))
    by_chunk = chunked(x).states
    torch.testing.assert_close(states, by_chunk, atol=1e-13, rtol=0)
    grad_chunk, = torch.autograd.grad(probe(by_chunk), chunked.theta)
    torch.testing.assert_close(grad_chunk, grad, atol=1e-12, rtol=0)
    # Independent contributions of two blocks (two examples for global).
    first, second = states.flatten(0, 1)[:2].unbind()
    separate = [torch.autograd.grad(probe(z), core.theta, retain_graph=True)[0]
                for z in (first, second)]
    joint, = torch.autograd.grad(probe(first) + probe(second), core.theta)
    assert all(g.norm() > 0 for g in separate)
    torch.testing.assert_close(joint, sum(separate), rtol=0, atol=1e-12)


@pytest.mark.parametrize("n", [5, 7, 9])
def test_all_layers_and_central_differences(n):
    core = QuantumCore(QuantumConfig(n))
    x = inputs()
    probe(core(x).states).backward()
    grad = core.theta.grad
    assert torch.isfinite(grad).all() and (grad.flatten(1).norm(dim=1) > 0).all()
    step = 1e-5
    with torch.no_grad():
        for index in [(0, 0, 0), (1, n // 2, 1), (2, n - 1, 2)]:
            delta = torch.zeros_like(core.theta)
            delta[index] = step
            plus, minus = [torch.func.functional_call(core, {"theta": core.theta + sign * delta},
                                                      (x,)).states for sign in (1, -1)]
            numeric = (probe(plus) - probe(minus)) / (2 * step)
            torch.testing.assert_close(numeric, grad[index], rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("n", [5, 7, 9])
def test_m07_training_rows(n):
    from scripts.m06b1 import TRAIN, train_sample

    if not (TRAIN / "descriptors.npz").exists():
        pytest.skip("Optional M07 training cache is absent")
    x, metadata = train_sample()
    assert metadata["indices"] == [0, 1, 2, 3]
    before = x.clone()
    core = QuantumCore(QuantumConfig(n))
    out = core(x)
    expected = torch.stack(before.split(2**n, dim=1), dim=1)
    assert torch.equal(out.original_blocks, expected) and torch.equal(x, before)
    torch.testing.assert_close(out.block_norms, expected.double().norm(dim=-1))
    assert out.states.shape == expected.shape and torch.isfinite(out.states).all()
    torch.testing.assert_close(out.states.norm(dim=-1), torch.ones_like(out.block_norms))
    probe(out.states).backward()
    assert torch.isfinite(core.theta.grad).all() and core.theta.grad.norm() > 0
