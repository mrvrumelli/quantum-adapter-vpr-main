"""Command-line entry point for frozen descriptor extraction."""

import argparse
from pathlib import Path
from zipfile import BadZipFile

from .cache import extract_cached


def _image_path(value: str) -> Path:
    path = Path(value).expanduser().absolute()
    if not path.is_file():
        raise argparse.ArgumentTypeError(
            f"No image file at '{path}'. Pass the path to an existing image."
        )
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Extract frozen SF-XL CosPlace ResNet18-512 descriptors."
    )
    parser.add_argument("images", nargs="+", type=_image_path, help="Image paths in descriptor order")
    parser.add_argument(
        "-o", "--output", required=True, type=Path, help="Cache to create or reuse (.npz)"
    )
    parser.add_argument("--device", default="cpu", help="cpu (default), cuda, cuda:N or mps")
    parser.add_argument(
        "--batch-size", type=int, default=16, help="Maximum images per forward pass (default 16)"
    )
    args = parser.parse_args(argv)
    try:
        result = extract_cached(
            args.images, args.output, device=args.device, batch_size=args.batch_size
        )
    except (OSError, RuntimeError, ValueError, KeyError, BadZipFile) as exc:
        parser.error(str(exc))
    print(
        f"{args.output}  {tuple(result.descriptors.shape)} float32  "
        f"{result.metadata['created_utc']}"
    )
