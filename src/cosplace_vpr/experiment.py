"""Fixed architecture and evaluation defaults for the large experiment."""

from pathlib import Path

EXPERIMENT = "classical_large"
BLOCK_COUNT = 4
BLOCK_SIZE = 128
DEFAULT_ALPHA = 0.1
IDENTITY_ATOL = 1e-5
DEFAULT_OUTPUT = Path("results/sf_xl/small/test_v1") / EXPERIMENT
