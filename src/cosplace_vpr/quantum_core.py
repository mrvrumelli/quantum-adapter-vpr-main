"""Small M06-B.1 state simulator for frozen CosPlace descriptors."""

from .quantum import QuantumConfig, QuantumCore


class SmallQuantumCore(QuantumCore):
    """Apply one 5-qubit circuit to each of 16 contiguous 32-D blocks."""

    def __init__(
        self, *, num_layers: int = 3, seed: int = 42, init_std: float = 0.01,
        chunk_size: int | None = None,
    ):
        super().__init__(QuantumConfig(
            num_qubits=5, num_layers=num_layers, seed=seed,
            init_std=init_std, chunk_size=chunk_size,
        ))
