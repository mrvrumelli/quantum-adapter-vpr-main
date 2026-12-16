"""Global linear residual correction of each complete CosPlace descriptor."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .experiment import DEFAULT_ALPHA
from .extractor import DIMENSION


def count_trainable_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


class GlobalResidualAdapter(nn.Module):
    """Learn a single 512-to-512 linear correction, initially zero."""

    def __init__(self, alpha: float = DEFAULT_ALPHA) -> None:
        super().__init__()
        if not math.isfinite(alpha):
            raise ValueError("alpha must be finite")
        self.alpha = float(alpha)
        self.linear = nn.Linear(DIMENSION, DIMENSION)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(
        self, x: torch.Tensor, *, return_diagnostics: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if x.ndim != 2 or x.shape[1] != DIMENSION:
            raise ValueError(f"Expected descriptors of shape (N, {DIMENSION})")

        residual = self.linear(x)
        pre_normalization = x + self.alpha * residual
        output = F.normalize(pre_normalization, p=2, dim=1)
        if not return_diagnostics:
            return output
        return output, {
            "original": x,
            "residual": residual,
            "pre_normalization": pre_normalization,
        }
