"""Train the existing global residual adapter on cached Small Train descriptors."""

from .adapters import GlobalResidualAdapter
from .train_cli import run_cli


def main(argv=None):
    run_cli(GlobalResidualAdapter, "global", argv)


if __name__ == "__main__":
    main()
