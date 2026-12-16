import pytest
import torch
from torch.nn import functional as F

from cosplace_vpr.adapters import LargeResidualAdapter, count_trainable_parameters


def descriptors():
    return F.normalize(torch.randn(5, 512, generator=torch.Generator().manual_seed(7)))


def test_large_zero_initialization_and_parameter_count():
    adapter = LargeResidualAdapter()
    assert adapter.alpha == 0.1
    assert count_trainable_parameters(adapter) == 16512
    assert [p.shape for p in adapter.parameters()] == [(128, 128), (128,)]
    for parameter in adapter.parameters():
        assert parameter.requires_grad and not torch.count_nonzero(parameter)
    x = descriptors()
    before = x.clone()
    y, details = adapter(x, return_diagnostics=True)
    assert y.shape == (5, 512)
    assert torch.equal(x, before)
    assert torch.equal(details["original"], before)
    assert torch.equal(details["pre_normalization"], before)
    assert torch.equal(details["residual"], torch.zeros_like(before))
    torch.testing.assert_close(y, before, atol=1e-6, rtol=0)
    torch.testing.assert_close(y.norm(dim=1), torch.ones(5), atol=1e-6, rtol=0)


def test_large_gradients_at_initialization():
    adapter = LargeResidualAdapter()
    x = descriptors().requires_grad_()
    adapter(x)[:, 0].sum().backward()
    for tensor in (x, adapter.linear.weight, adapter.linear.bias):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all() and torch.count_nonzero(tensor.grad)
    assert count_trainable_parameters(adapter.requires_grad_(False)) == 0


def test_large_nonzero_shared_residual_and_contiguous_block_order():
    adapter = LargeResidualAdapter(alpha=0.25)
    x = descriptors()
    # Reverse coordinates inside each block and repeat the same nonuniform bias.
    bias = torch.linspace(-0.2, 0.2, 128)
    with torch.no_grad():
        adapter.linear.weight.copy_(torch.eye(128).flip(1))
        adapter.linear.bias.copy_(bias)
    blocks = x.split(128, dim=1)
    residuals = [block.flip(1) + bias for block in blocks]
    corrected = [b + 0.25 * r for b, r in zip(blocks, residuals, strict=True)]
    expected = torch.cat(corrected, dim=1)
    y, details = adapter(x, return_diagnostics=True)
    torch.testing.assert_close(details["residual"], torch.cat(residuals, dim=1))
    for key, values in [
        ("input_blocks", blocks),
        ("residual_blocks", residuals),
        ("corrected_blocks", corrected),
    ]:
        assert details[key].shape == (5, 4, 128)
        torch.testing.assert_close(details[key], torch.stack(values, dim=1))
    torch.testing.assert_close(details["pre_normalization"], expected)
    torch.testing.assert_close(y, F.normalize(expected, dim=1))
    torch.testing.assert_close(y.norm(dim=1), torch.ones(5))
    torch.testing.assert_close(y, torch.cat([adapter(row) for row in x.split(1)]))


def test_invalid_adapter_inputs():
    for value in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="alpha"):
            LargeResidualAdapter(alpha=value)
    adapter = LargeResidualAdapter()
    for shape in [(512,), (1, 511), (1, 1, 512)]:
        with pytest.raises(ValueError, match="shape"):
            adapter(torch.zeros(shape))
