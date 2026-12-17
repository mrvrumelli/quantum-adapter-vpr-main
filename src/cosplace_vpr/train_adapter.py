"""Train the existing large residual adapter on cached Small Train descriptors."""

from .adapters import LargeResidualAdapter
from .train_cli import run_cli


def main(argv=None):
    run_cli(LargeResidualAdapter, "large", argv)


if __name__ == "__main__":
    main()
