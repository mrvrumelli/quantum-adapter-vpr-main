"""Portable, ordered descriptor sets stored as non-pickled NumPy archives."""

import hashlib
import json
import platform
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import PIL
import torch
import torchvision

from . import extractor


def _settings(device: torch.device, batch_size: int) -> dict:
    return {
        "repository": extractor.REPOSITORY,
        "revision": extractor.REVISION,
        "entrypoint": extractor.ENTRYPOINT,
        "backbone": extractor.BACKBONE,
        "dimension": extractor.DIMENSION,
        "checkpoint_url": extractor.CHECKPOINT_URL,
        "checkpoint_sha256": extractor.CHECKPOINT_SHA256,
        "preprocessing": {
            "mode": "RGB",
            "resize": None,
            "crop": None,
            "transform": "ToTensor + Normalize",
            "mean": list(extractor.MEAN),
            "std": list(extractor.STD),
            "load_truncated_images": True,
        },
        "device": str(device),
        "batch_size": batch_size,
        "dtype": "float32",
        "l2_normalized": True,
        "versions": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "torchvision": torchvision.__version__,
            "pillow": PIL.__version__,
            "numpy": np.__version__,
        },
    }


@dataclass(frozen=True)
class DescriptorCache:
    paths: tuple[str, ...]
    image_sha256: tuple[str, ...]
    descriptors: torch.Tensor
    metadata: dict

    @classmethod
    def load(cls, path: str | Path) -> "DescriptorCache":
        """Read an existing archive without the original images or model."""
        with np.load(path, allow_pickle=False) as data:
            paths = tuple(data["paths"].tolist())
            hashes = tuple(data["image_sha256"].tolist())
            values = torch.from_numpy(data["descriptors"])
            metadata = json.loads(data["metadata"].item())
        if (
            metadata.get("format_version") != 1
            or not isinstance(metadata.get("settings"), dict)
            or len(paths) != len(hashes)
        ):
            raise ValueError(f"Invalid or unsupported descriptor cache: {path}")
        extractor.validate_descriptors(values, len(paths))
        return cls(paths, hashes, values, metadata)

    def _save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # A failed write must leave the previous result intact.
        with TemporaryDirectory(dir=path.parent) as temp:
            staged = Path(temp) / "descriptors.npz"
            np.savez(
                staged,
                paths=np.asarray(self.paths, dtype=str),
                image_sha256=np.asarray(self.image_sha256, dtype=str),
                descriptors=self.descriptors.numpy(),
                metadata=json.dumps(self.metadata, sort_keys=True),
            )
            staged.replace(path)


def extract_cached(
    images: Iterable[str | Path],
    output: str | Path,
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 16,
    progress: Callable[[str, int, int], None] | None = None,
) -> DescriptorCache:
    """Reuse matching inputs and settings. Report phase, files read and total."""
    target = Path(output).expanduser()
    if target.suffix != ".npz":
        raise ValueError("Cache filename must end in .npz")
    extractor.validate_batch_size(batch_size)
    if isinstance(images, (str, Path)):
        raise TypeError("Pass a list of image paths, even for one image")
    paths = tuple(str(Path(image).expanduser().resolve(strict=True)) for image in images)
    if not paths or str(target.resolve()) in paths:
        raise ValueError("Provide at least one image and a separate output file")
    selected = extractor.resolve_device(device)
    settings = _settings(selected, batch_size)

    def hashes_match(cached: DescriptorCache) -> bool:
        for i, (path, digest) in enumerate(zip(paths, cached.image_sha256, strict=True), 1):
            if extractor.sha256_file(Path(path)) != digest:
                return False
            if progress:
                progress("checking cache", i, len(paths))
        return True

    if target.exists():
        cached = DescriptorCache.load(target)
        if (
            cached.paths == paths
            and cached.metadata["settings"] == settings
            and hashes_match(cached)
        ):
            return cached
        del cached

    hashes = []

    def read_images() -> Iterator[BytesIO]:
        # Hash exactly the bytes being decoded, reading each file once on a miss.
        for path in paths:
            data = Path(path).read_bytes()
            hashes.append(hashlib.sha256(data).hexdigest())
            yield BytesIO(data)
            if progress:
                progress("reading for extraction", len(hashes), len(paths))

    values = extractor.CosPlaceExtractor(selected).extract_batch(read_images(), batch_size)
    metadata = {
        "format_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "settings": settings,
    }
    result = DescriptorCache(paths, tuple(hashes), values, metadata)
    result._save(target)
    return result
