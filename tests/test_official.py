"""Run with pytest -m integration to exercise the actual SF-XL weights."""

import pytest
import torch
from PIL import Image
from torchvision import transforms

from cosplace_vpr import CosPlaceExtractor


@pytest.mark.integration
@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_official_inference(device, pictures, tmp_path):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    net = CosPlaceExtractor(device)
    assert not any(module.training for module in net.model.modules())
    assert all(not p.requires_grad and p.device.type == device for p in net.model.parameters())

    path = tmp_path / "query.jpg"
    pictures[0].save(path)
    # Independent reference using the TestDataset steps at the pinned revision.
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    with Image.open(path) as image, torch.inference_mode():
        reference_input = transform(image.convert("RGB")).unsqueeze(0)
        reference = net.model(reference_input.to(net.device))[0].cpu()

    one = net.extract(path)
    assert one.shape == (512,)
    torch.testing.assert_close(one, reference, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(one, net.extract(path), rtol=1e-5, atol=1e-6)
    images = [path, pictures[1], pictures[2], path]
    batch = net.extract_batch(images, batch_size=3)
    assert batch.shape == (4, 512)
    assert batch.dtype == torch.float32 and batch.device.type == "cpu"
    assert not batch.requires_grad
    torch.testing.assert_close(batch.norm(dim=1), torch.ones(4), rtol=0, atol=1e-5)
    singles = torch.stack([net.extract(image) for image in images])
    torch.testing.assert_close(batch, singles, rtol=1e-4, atol=1e-5)
    assert not torch.allclose(one, batch[1])
