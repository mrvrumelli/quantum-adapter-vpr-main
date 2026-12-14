from unittest.mock import Mock

import pytest
import torch
from PIL import Image, ImageFile, UnidentifiedImageError

from cosplace_vpr import CosPlaceExtractor, extractor, preprocess


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L"])
def test_native_resolution_rgb_normalization(pictures, tmp_path, mode):
    path = tmp_path / "input.png"
    pictures[0].convert(mode).save(path)
    before = ImageFile.LOAD_TRUNCATED_IMAGES
    result = preprocess(path)
    assert ImageFile.LOAD_TRUNCATED_IMAGES == before
    assert result.shape == (3, 93, 135)
    assert result.dtype == torch.float32
    with Image.open(path) as image:
        torch.testing.assert_close(result, preprocess(image))
        rgb = torch.tensor(image.convert("RGB").getpixel((27, 16))) / 255
    expected = (rgb - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
    torch.testing.assert_close(result[:, 16, 27], expected)


def test_truncated_jpeg_and_pillow_setting_restoration(pictures, tmp_path, monkeypatch):
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", False)
    path = tmp_path / "short.jpg"
    pictures[0].save(path)
    path.write_bytes(path.read_bytes()[:-2])
    assert preprocess(path).shape == (3, 93, 135)
    assert not ImageFile.LOAD_TRUNCATED_IMAGES
    path.write_bytes(b"invalid")
    with pytest.raises(UnidentifiedImageError):
        preprocess(path)
    assert not ImageFile.LOAD_TRUNCATED_IMAGES


def test_pinned_hub_and_freeze(offline_hub):
    model = CosPlaceExtractor("cpu").model
    offline_hub.assert_called_once_with(
        "gmberton/CosPlace:52b56e95ea62245281281f3bafd7b9390d19a0fd",
        "get_trained_model",
        backbone="ResNet18",
        fc_output_dim=512,
        trust_repo=True,
        skip_validation=True,
    )
    assert not any(module.training for module in model.modules())
    assert not any(p.requires_grad for p in model.parameters())


def test_single_batch_and_repeatability(offline_hub, pictures):
    net = CosPlaceExtractor()
    images = [*pictures, pictures[1]]
    batch = net.extract_batch(iter(images), batch_size=2)
    assert net.model.calls == [(2, 3, 93, 135), (1, 3, 97, 81), (1, 3, 93, 135)]
    assert batch.shape == (4, 512)
    assert batch.device.type == "cpu" and not batch.requires_grad
    torch.testing.assert_close(batch.norm(dim=1), torch.ones(4), atol=1e-6, rtol=0)
    single = net.extract(images[0])
    assert single.shape == (512,)
    torch.testing.assert_close(single, net.extract(images[0]), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(batch, torch.stack([net.extract(i) for i in images]))
    assert net.extract_batch([]).shape == (0, 512)
    with pytest.raises(ValueError, match="batch_size"):
        net.extract_batch(images, batch_size=0)


def test_batch_size_limits_equal_images(offline_hub, pictures):
    net = CosPlaceExtractor()
    net.extract_batch([pictures[0]] * 5, batch_size=2)
    assert [shape[0] for shape in net.model.calls] == [2, 2, 1]


def test_checkpoint_verified_before_hub_load(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    download = Mock()
    load = Mock()
    monkeypatch.setattr(torch.hub, "download_url_to_file", download)
    monkeypatch.setattr(torch.hub, "load", load)
    path = tmp_path / "checkpoints" / "ResNet18_512_cosplace.pth"
    extractor._ensure_checkpoint()
    download.assert_called_once_with(
        extractor.CHECKPOINT_URL, str(path), hash_prefix=extractor.CHECKPOINT_SHA256
    )
    path.write_bytes(b"wrong checkpoint")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        CosPlaceExtractor()
    load.assert_not_called()


def test_unavailable_devices_do_not_fall_back(monkeypatch, offline_hub):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    for device in ["cuda", "mps"]:
        with pytest.raises(RuntimeError, match="unavailable"):
            CosPlaceExtractor(device)
    with pytest.raises(ValueError):
        CosPlaceExtractor("meta")
    offline_hub.assert_not_called()


def test_cuda_index(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert extractor.resolve_device("cuda") == torch.device("cuda:1")
    assert extractor.resolve_device("cuda:0") == torch.device("cuda:0")
    with pytest.raises(RuntimeError, match="unavailable"):
        extractor.resolve_device("cuda:2")
