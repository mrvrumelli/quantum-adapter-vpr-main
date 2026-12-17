"""Computational-basis residuals over the unchanged M06-B.1 state simulator."""

from dataclasses import dataclass
import hashlib

import torch
from torch import nn
from torch.nn.functional import normalize

from .quantum import QuantumCore


def basis_probabilities(states: torch.Tensor) -> torch.Tensor:
    """Full computational basis in the core's existing wire order."""
    return states.abs().square()


def reference_key(core: QuantumCore) -> tuple:
    cfg = core.config
    snapshot = hashlib.sha256(core.initial_theta.numpy().tobytes()).hexdigest()
    return (type(core).__name__, cfg.num_layers, cfg.num_qubits, cfg.block_count,
            cfg.block_size, "contiguous/wire-0-msb", snapshot)


@dataclass(frozen=True)
class ProbabilityCache:
    """In-memory reference bank. Each probability row belongs to one exact input."""

    key: tuple
    descriptors: torch.Tensor
    probabilities: torch.Tensor

    def lookup(self, core, x, indices):
        if self.key != reference_key(core):
            raise ValueError("Reference architecture or initial snapshot mismatch")
        if not torch.equal(self.descriptors[indices], x):
            raise ValueError("Reference descriptor or row order mismatch")
        return self.probabilities[indices]


class QuantumResidualAdapter(nn.Module):
    """Wrap one branch core. Its shared rotation angles are the only parameters."""

    alpha = 0.1

    def __init__(self, core: QuantumCore):
        super().__init__()
        self.core = core

    @torch.no_grad()
    def prepare_reference(self, x, batch_size=256):
        rows = x.detach().clone()
        params = {"theta": self.core.initial_theta}
        parts = []
        for batch in rows.split(batch_size):
            frozen = torch.func.functional_call(self.core, params, (batch,))
            parts.append(basis_probabilities(frozen.states))
        return ProbabilityCache(reference_key(self.core), rows, torch.cat(parts))

    def forward(self, x, *, reference=None, indices=None, return_diagnostics=False):
        if reference is None:
            if indices is not None:
                raise ValueError("Indices require a reference cache")
            reference = self.prepare_reference(x)
        ref = reference.lookup(self.core, x, slice(None) if indices is None else indices)
        output = self.core(x)
        delta = basis_probabilities(output.states) - ref
        blocks = output.block_norms.unsqueeze(-1) * delta
        blocks = blocks.masked_fill(output.zero_block_mask.unsqueeze(-1), 0)
        residual = blocks.flatten(1)
        adapted = normalize(x + self.alpha * residual, dim=1).to(x.dtype)
        if return_diagnostics:
            return adapted, {"original": x, "residual": residual,
                             "input_blocks": output.original_blocks, "residual_blocks": blocks}
        return adapted
