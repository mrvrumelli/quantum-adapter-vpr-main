"""Nonlinear residual corrections for frozen 512-D CosPlace descriptors."""

import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from .extractor import DIMENSION


class _ResidualMLP(nn.Module):
    alpha = 0.1

    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(width, hidden)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(hidden, width)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor, *, return_diagnostics: bool = False):
        if x.ndim != 2 or x.shape[1] != DIMENSION:
            raise ValueError(f"Expected descriptors of shape (N, {DIMENSION})")
        # A single pair of linear layers is shared along any block dimension.
        width = self.fc1.in_features
        inputs = x if width == DIMENSION else x.unflatten(1, (DIMENSION // width, width))
        residual = self.fc2(self.activation(self.fc1(inputs)))
        corrected = (inputs + self.alpha * residual).flatten(1)
        output = F.normalize(corrected, dim=1)
        if return_diagnostics:
            return output, {"original": x, "residual": residual.flatten(1),
                            "pre_normalization": corrected}
        return output


class GlobalResidualMLP(_ResidualMLP):
    """Apply one 512 → 128 → 512 correction to the whole descriptor."""

    def __init__(self):
        super().__init__(DIMENSION, 128)


class SmallBlockwiseResidualMLP(_ResidualMLP):
    """Apply the same 32 → 64 → 32 correction to 16 consecutive blocks."""

    def __init__(self):
        super().__init__(32, 64)


MODELS = {"global": GlobalResidualMLP, "small": SmallBlockwiseResidualMLP}


def seeded_mlp(architecture: str, seed: int) -> _ResidualMLP:
    """Seed the default CPU Linear initialization before constructing either layer."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return MODELS[architecture]()


@torch.no_grad()
def verify_initialization(model: _ResidualMLP, seed: int) -> str:
    """Require the exact seeded state and a zero residual on a basis of unit inputs."""
    architecture = next(name for name, cls in MODELS.items() if type(model) is cls)
    reference = seeded_mlp(architecture, seed)
    digest = hashlib.sha256()
    for (name, p), (key, expected) in zip(model.named_parameters(), reference.named_parameters(),
                                          strict=True):
        cpu = p.detach().cpu()
        if name != key or not p.requires_grad or not torch.equal(cpu, expected):
            raise ValueError(f"Expected fresh seeded MLP parameters for seed {seed} ({name})")
        digest.update(cpu.numpy().astype("<f4", copy=False).tobytes())
    x = torch.eye(DIMENSION, device=model.fc1.weight.device)
    y, details = model(x, return_diagnostics=True)
    if torch.count_nonzero(details["residual"]) or not torch.equal(y, x):
        raise ValueError("MLP must start as the identity on unit descriptors")
    return digest.hexdigest()
