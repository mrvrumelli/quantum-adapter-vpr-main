from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image

from cosplace_vpr import extractor


@pytest.fixture
def pictures():
    rng = np.random.default_rng(42)
    return [
        Image.fromarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8))
        for height, width in [(93, 135), (93, 135), (97, 81)]
    ]


class HubProbe(torch.nn.Module):
    """Observe wrapper behavior without downloading or emulating CosPlace."""

    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.ones(512))
        self.calls = []

    def forward(self, batch):
        assert torch.is_inference_mode_enabled()
        self.calls.append(tuple(batch.shape))
        return torch.nn.functional.normalize(batch.flatten(1)[:, :512] + self.bias)


@pytest.fixture
def offline_hub(monkeypatch):
    load = Mock(side_effect=lambda *args, **kwargs: HubProbe())
    monkeypatch.setattr(extractor, "_ensure_checkpoint", Mock())
    monkeypatch.setattr(torch.hub, "load", load)
    return load
