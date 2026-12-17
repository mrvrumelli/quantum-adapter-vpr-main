"""M06-B.1 analytic CPU state simulation. No measurement or descriptor readout."""

from dataclasses import dataclass
import math

import pennylane as qml
import torch
from torch import nn

from .extractor import DIMENSION


@dataclass(frozen=True)
class QuantumConfig:
    num_qubits: int
    num_layers: int = 3
    seed: int = 42
    init_std: float = 0.01
    chunk_size: int | None = None  # blocks, across the flattened batch

    def __post_init__(self):
        if type(self.num_qubits) is not int or self.num_qubits not in (5, 7, 9):
            raise ValueError("num_qubits must be 5, 7 or 9")
        if type(self.num_layers) is not int or self.num_layers < 1:
            raise ValueError("num_layers must be a positive integer")
        if self.chunk_size is not None and (
            type(self.chunk_size) is not int or self.chunk_size < 1
        ):
            raise ValueError("chunk_size must be a positive integer or None")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")
        if (type(self.init_std) not in (float, int)
                or not math.isfinite(self.init_std) or self.init_std < 0):
            raise ValueError("init_std must be finite and nonnegative")

    @property
    def block_size(self) -> int:
        return 2**self.num_qubits

    @property
    def block_count(self) -> int:
        return DIMENSION // self.block_size


@dataclass(frozen=True)
class QuantumCoreOutput:
    """Simulator states and unchanged real input blocks in descriptor order."""

    states: torch.Tensor
    original_blocks: torch.Tensor
    block_norms: torch.Tensor
    valid_block_mask: torch.Tensor

    @property
    def zero_block_mask(self) -> torch.Tensor:
        return ~self.valid_block_mask

    @property
    def original_descriptors(self) -> torch.Tensor:
        return self.original_blocks.flatten(1)


def split_blocks(descriptors: torch.Tensor, config: QuantumConfig) -> torch.Tensor:
    """Split only the descriptor axis, just as in the classical adapters."""
    if descriptors.ndim != 2 or descriptors.shape[1] != DIMENSION or not len(descriptors):
        raise ValueError(f"Expected nonempty descriptors of shape (N, {DIMENSION})")
    if descriptors.device.type != "cpu" or not descriptors.is_floating_point():
        raise ValueError("Expected real floating point CPU descriptors")
    if not torch.isfinite(descriptors).all():
        raise ValueError("Descriptors must be finite")
    return descriptors.unflatten(1, (config.block_count, config.block_size))


def _validate_unit_norm(values: torch.Tensor) -> None:
    norms = torch.linalg.vector_norm(values, dim=-1)
    if not torch.allclose(norms, torch.ones_like(norms), rtol=0, atol=1e-10):
        raise FloatingPointError("Expected finite unit-norm simulator vectors")


def amplitude_encode(blocks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return signed float64 amplitudes, original norms and a validity mask.

    Scale before computing the norm to avoid squaring tiny values. Only an
    exactly zero block gets the basis-zero placeholder. No epsilon cutoff.
    """
    if not blocks.is_floating_point() or blocks.ndim != 3:
        raise ValueError("Expected real floating point (batch, blocks, dimension) input")
    values = blocks.double()
    scale = values.abs().amax(dim=-1, keepdim=True)
    valid = scale != 0
    scaled = values / torch.where(valid, scale, 1.0)
    lengths = torch.linalg.vector_norm(scaled, dim=-1, keepdim=True)
    norms = scale * lengths
    if not torch.isfinite(norms).all():
        raise ValueError("Block norms must be finite and representable in float64")
    basis_zero = values.new_zeros(values.shape[-1])
    basis_zero[0] = 1
    amplitudes = torch.where(valid, scaled / torch.where(valid, lengths, 1.0), basis_zero)
    _validate_unit_norm(amplitudes)
    return amplitudes, norms.squeeze(-1), valid.squeeze(-1)


def state_circuit(num_qubits: int) -> qml.QNode:
    """Wire 0 is the most significant bit of the computational basis index."""
    wires = range(num_qubits)

    @qml.qnode(qml.device("default.qubit", wires=num_qubits),
               interface="torch", diff_method="backprop")
    def circuit(amplitudes, theta):
        # Direct initialization of ideal simulator memory, outside PQC counts.
        qml.StatePrep(amplitudes, wires=wires, validate_norm=True)
        for layer in theta:
            for axis, rotation in enumerate((qml.RY, qml.RZ, qml.RY)):
                for wire in wires:
                    rotation(layer[wire, axis], wires=wire)
            for control in range(num_qubits - 1):
                qml.CNOT(wires=[control, control + 1])
        return qml.state()

    return circuit


class QuantumCore(nn.Module):
    """Apply one shared PQC to all descriptor blocks on CPU."""

    def __init__(self, config: QuantumConfig):
        super().__init__()
        self.config = config
        generator = torch.Generator(device="cpu").manual_seed(config.seed)
        angles = torch.randn(
            config.num_layers, config.num_qubits, 3,
            generator=generator, dtype=torch.float64, device="cpu",
        ) * config.init_std
        self.theta = nn.Parameter(angles)
        self.register_buffer("_initial_theta", angles.clone())
        self.circuit = state_circuit(config.num_qubits)

    @property
    def initial_theta(self) -> torch.Tensor:
        """Expose a copy so callers cannot mutate the registered snapshot."""
        return self._initial_theta.clone()

    def forward(self, descriptors: torch.Tensor) -> QuantumCoreOutput:
        if self.theta.device.type != "cpu" or self.theta.dtype != torch.float64:
            raise ValueError("QuantumCore requires CPU float64 angles")
        blocks = split_blocks(descriptors, self.config)
        amplitudes, norms, valid = amplitude_encode(blocks)
        flat = amplitudes.flatten(0, 1)
        size = self.config.chunk_size or len(flat)
        # Broadcast independent input states, never the parameter tensor.
        parts = [self.circuit(chunk, self.theta) for chunk in flat.split(size)]
        states = torch.cat(parts).reshape_as(blocks)
        if states.dtype != torch.complex128:
            raise TypeError("Expected complex128 simulator states")
        _validate_unit_norm(states)
        return QuantumCoreOutput(states, blocks, norms, valid)
