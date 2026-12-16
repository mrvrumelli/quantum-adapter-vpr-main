import pytest
import torch
from torch.nn import functional as F

from cosplace_vpr.adapters import GlobalResidualAdapter, count_trainable_parameters


def descriptors():
    return F.normalize(torch.randn(5, 512, generator=torch.Generator().manual_seed(7)))


def test_global_zero_initialization_and_parameter_count():
    adapter = GlobalResidualAdapter()
    assert adapter.alpha == 0.1
    assert count_trainable_parameters(adapter) == 262656
    assert [p.shape for p in adapter.parameters()] == [(512, 512), (512,)]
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


def test_global_gradients_at_initialization():
    adapter = GlobalResidualAdapter()
    x = descriptors().requires_grad_()
    adapter(x)[:, 0].sum().backward()
    for tensor in (x, adapter.linear.weight, adapter.linear.bias):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all() and torch.count_nonzero(tensor.grad)
    assert count_trainable_parameters(adapter.requires_grad_(False)) == 0


def test_global_nonzero_residual_uses_all_coordinates_and_preserves_batch_order():
    adapter = GlobalResidualAdapter(alpha=0.25)
    x = descriptors()
    # Mix the first and last coordinates of the whole descriptor.
    bias = torch.linspace(-0.2, 0.2, 512)
    with torch.no_grad():
        adapter.linear.weight.copy_(torch.eye(512).flip(1))
        adapter.linear.bias.copy_(bias)
    residual = x.flip(1) + bias
    expected = x + 0.25 * residual
    y, details = adapter(x, return_diagnostics=True)
    assert set(details) == {"original", "residual", "pre_normalization"}
    torch.testing.assert_close(details["residual"], residual)
    torch.testing.assert_close(details["pre_normalization"], expected)
    torch.testing.assert_close(y, F.normalize(expected, dim=1))
    torch.testing.assert_close(y.norm(dim=1), torch.ones(5))
    torch.testing.assert_close(y, torch.cat([adapter(row) for row in x.split(1)]))


def test_invalid_adapter_inputs():
    for value in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="alpha"):
            GlobalResidualAdapter(alpha=value)
    adapter = GlobalResidualAdapter()
    for shape in [(512,), (1, 511), (1, 1, 512)]:
        with pytest.raises(ValueError, match="shape"):
            adapter(torch.zeros(shape))
