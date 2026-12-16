"""Fixed architecture and evaluation defaults for the small experiment."""

from pathlib import Path

EXPERIMENT = "classical_small"
BLOCK_COUNT = 16
BLOCK_SIZE = 32
DEFAULT_ALPHA = 0.1
IDENTITY_ATOL = 1e-5
DEFAULT_OUTPUT = Path("results/sf_xl/small/test_v1") / EXPERIMENT
