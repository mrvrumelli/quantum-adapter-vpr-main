"""Inference with the unmodified CosPlace Torch Hub entry point."""

import hashlib
from collections.abc import Iterable
from io import BytesIO
from pathlib import Path
from threading import Lock

import torch
from PIL import Image, ImageFile
from torchvision import transforms

REPOSITORY = "gmberton/CosPlace"
REVISION = "52b56e95ea62245281281f3bafd7b9390d19a0fd"
ENTRYPOINT = "get_trained_model"
BACKBONE = "ResNet18"
DIMENSION = 512
CHECKPOINT_URL = (
    "https://github.com/gmberton/CosPlace/releases/download/v1.0/resnet18_512_cosplace.pth"
)
CHECKPOINT_SHA256 = "db09310a175e325fe25e7a460b41886ab9357b19c41d370a9ed3ed81bc9abf9f"

ImageInput = str | Path | Image.Image | BytesIO
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
_TRANSFORM = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
_DECODE_LOCK = Lock()


def preprocess(image: ImageInput) -> torch.Tensor:
    """Apply the native-resolution TestDataset transform used by eval.py."""
    # datasets/dataset_utils.py enables truncated JPEGs. Limit Pillow's global
    # setting to decoding, even when an image fails to open.
    with _DECODE_LOCK:
        previous = ImageFile.LOAD_TRUNCATED_IMAGES
        try:
            ImageFile.LOAD_TRUNCATED_IMAGES = True
            if isinstance(image, Image.Image):
                rgb = image.convert("RGB")
            else:
                with Image.open(image) as source:
                    rgb = source.convert("RGB")
        finally:
            ImageFile.LOAD_TRUNCATED_IMAGES = previous
    return _TRANSFORM(rgb)


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _ensure_checkpoint() -> None:
    # The release asset is lowercase. hubconf.py uses the mixed-case backbone
    # name as its cache key. Verify the bytes before Hub deserializes them.
    path = Path(torch.hub.get_dir()) / "checkpoints" / f"{BACKBONE}_{DIMENSION}_cosplace.pth"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(CHECKPOINT_URL, str(path), hash_prefix=CHECKPOINT_SHA256)
    elif sha256_file(path) != CHECKPOINT_SHA256:
        raise RuntimeError(f"CosPlace SHA-256 mismatch at {path}. Move the file aside and retry.")


def resolve_device(device: str | torch.device) -> torch.device:
    target = torch.device(device)
    if target.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this PyTorch environment")
        index = torch.cuda.current_device() if target.index is None else target.index
        if index >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA device {index} is unavailable")
        return torch.device("cuda", index)
    if target.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is unavailable in this PyTorch environment")
    if target.type not in {"cpu", "mps"} or target.index not in (None, 0):
        raise ValueError("Choose cpu, cuda, cuda:N or mps")
    return torch.device(target.type)


def validate_descriptors(values: torch.Tensor, count: int) -> None:
    """Check the official model's final L2Norm output and cached rows."""
    if values.shape != (count, DIMENSION) or values.dtype != torch.float32:
        raise ValueError(f"Expected {count} float32 descriptors of dimension {DIMENSION}")
    norms = torch.linalg.vector_norm(values, dim=1)
    if not torch.allclose(norms, torch.ones_like(norms), atol=1e-5, rtol=0):
        raise ValueError("Expected finite, L2-normalized descriptors")


def validate_batch_size(size: int) -> None:
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise ValueError("batch_size must be a positive integer")


class CosPlaceExtractor:
    """Frozen SF-XL ResNet18-512. Results are float32 tensors on the CPU."""

    def __init__(self, device: str | torch.device = "cpu") -> None:
        self.device = resolve_device(device)
        _ensure_checkpoint()
        model = torch.hub.load(
            f"{REPOSITORY}:{REVISION}",
            ENTRYPOINT,
            backbone=BACKBONE,
            fc_output_dim=DIMENSION,
            trust_repo=True,
            # Hub's branch/tag check cannot resolve historical commit hashes.
            skip_validation=True,
        )
        self.model = model.requires_grad_(False).eval().to(self.device)

    def extract(self, image: ImageInput) -> torch.Tensor:
        """Return one descriptor of shape (512,)."""
        return self.extract_batch([image], batch_size=1)[0]

    @torch.inference_mode()
    def _forward(self, images: list[torch.Tensor]) -> torch.Tensor:
        batch = torch.stack(images).to(self.device)
        values = self.model(batch).cpu()
        validate_descriptors(values, len(images))
        return values

    def extract_batch(
        self, images: Iterable[ImageInput], batch_size: int = 16
    ) -> torch.Tensor:
        """Return (N, 512) in input order without padding, cropping or resampling."""
        validate_batch_size(batch_size)
        if isinstance(images, ImageInput):
            raise TypeError("Pass an iterable of images or use extract() for one image")
        rows: list[torch.Tensor] = []
        pending: list[torch.Tensor] = []
        for image in images:
            tensor = preprocess(image)
            if pending and (len(pending) == batch_size or pending[0].shape != tensor.shape):
                rows.append(self._forward(pending))
                pending = []
            pending.append(tensor)
        if pending:
            rows.append(self._forward(pending))
        if not rows:
            return torch.empty((0, DIMENSION), dtype=torch.float32)
        return torch.cat(rows)
