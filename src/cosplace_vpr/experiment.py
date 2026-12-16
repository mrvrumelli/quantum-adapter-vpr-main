"""Fixed architecture and evaluation defaults for the global experiment."""

from pathlib import Path

EXPERIMENT = "classical_global"
DEFAULT_ALPHA = 0.1
IDENTITY_ATOL = 1e-5
DEFAULT_OUTPUT = Path("results/sf_xl/small/test_v1") / EXPERIMENT
