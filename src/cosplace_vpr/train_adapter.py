"""Train the existing small residual adapter on cached Small Train descriptors."""

from .adapters import SmallResidualAdapter
from .train_cli import run_cli


def main(argv=None):
    run_cli(SmallResidualAdapter, "small", argv)


if __name__ == "__main__":
    main()
