"""Large classical adapter with 4 contiguous 128-D blocks per CosPlace descriptor."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .experiment import BLOCK_COUNT, BLOCK_SIZE, DEFAULT_ALPHA
from .extractor import DIMENSION


def count_trainable_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


class LargeResidualAdapter(nn.Module):
    """Apply the same zero-initialized 128-to-128 map to all 4 blocks."""

    def __init__(self, alpha: float = DEFAULT_ALPHA) -> None:
        super().__init__()
        if not math.isfinite(alpha):
            raise ValueError("alpha must be finite")
        self.alpha = float(alpha)
        self.linear = nn.Linear(BLOCK_SIZE, BLOCK_SIZE)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(
        self, x: torch.Tensor, *, return_diagnostics: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if x.ndim != 2 or x.shape[1] != DIMENSION:
            raise ValueError(f"Expected descriptors of shape (N, {DIMENSION})")

        # Linear shares its weights over the batch and block dimensions.
        blocks = x.unflatten(1, (BLOCK_COUNT, BLOCK_SIZE))
        residuals = self.linear(blocks)
        corrected = blocks + self.alpha * residuals
        pre_normalization = corrected.flatten(1)
        output = F.normalize(pre_normalization, p=2, dim=1)
        if not return_diagnostics:
            return output
        return output, {
            "original": x,
            "residual": residuals.flatten(1),
            "pre_normalization": pre_normalization,
            "input_blocks": blocks,
            "residual_blocks": residuals,
            "corrected_blocks": corrected,
        }
