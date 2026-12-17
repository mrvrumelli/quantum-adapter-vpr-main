"""Global M06-B.1 state simulator for frozen CosPlace descriptors."""

from .quantum import QuantumConfig, QuantumCore


class GlobalQuantumCore(QuantumCore):
    """Apply one 9-qubit circuit to the whole 512-D descriptor."""

    def __init__(
        self, *, num_layers: int = 3, seed: int = 42, init_std: float = 0.01,
        chunk_size: int | None = None,
    ):
        super().__init__(QuantumConfig(
            num_qubits=9, num_layers=num_layers, seed=seed,
            init_std=init_std, chunk_size=chunk_size,
        ))
