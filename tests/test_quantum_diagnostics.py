"""Numerical checks of the offline diagnostic calculations."""

import json

import numpy as np
import pytest
import torch

pytest.importorskip("pennylane")
from cosplace_vpr.quantum import QuantumConfig, QuantumCore
from scripts import m06b1 as audit
from cosplace_vpr.extractor import CHECKPOINT_SHA256, REVISION


def test_audit_spread_sample_keeps_order_and_digest(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "TRAIN", tmp_path)
    monkeypatch.setattr(audit, "SAMPLE_SIZE", 5)
    x = audit.synthetic(14).numpy()
    np.savez(tmp_path / "descriptors.npz", descriptors=x)
    settings = dict(revision=REVISION, checkpoint_sha256=CHECKPOINT_SHA256,
                    dimension=512, l2_normalized=True)
    manifest = dict(dataset="SF-XL Small Train", counts={"descriptors": len(x)},
                    descriptors=dict(settings=settings), sha256={"descriptors.npz": "fixture"})
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    rows, meta = audit.train_sample(spread=True)
    assert meta["indices"] == [0, 3, 6, 9, 13]
    np.testing.assert_array_equal(rows.numpy(), x[meta["indices"]])
    assert meta == audit.train_sample(spread=True)[1]
    monkeypatch.setattr(audit, "SAMPLE_SIZE", 15)
    with pytest.raises(ValueError, match="Too few"):
        audit.train_sample(spread=True)


def test_audit_norm_statistics_include_zeros():
    values = torch.tensor([[0., 1.], [2., 3.]], dtype=torch.double)
    stats = audit.norm_statistics(values, "fixture")
    assert stats["descriptors"] == 2 and stats["blocks"] == 4 and stats["zero_blocks"] == 1
    assert stats["minimum"] == 0 and stats["maximum"] == 3
    assert stats["mean"] == stats["median"] == 1.5
    assert stats["std_population"] == pytest.approx(1.25**0.5)
    assert stats["p05"] == pytest.approx(.15) and stats["p95"] == pytest.approx(2.85)


def test_audit_disjoint_gradient_groups():
    grad = torch.tensor([[[0., 3., 4.], [1e-12, 0., -5.]]], dtype=torch.double)
    rows = {(r["group"], r["index"]): r for r in audit.gradient_groups(grad, "fixture")}
    all_angles = rows["all", "all"]
    assert all_angles["zero_fraction"] == 2/6 and all_angles["near_zero_fraction"] == 1/6
    assert rows["rotation", "RY"]["gradient_norm"] == pytest.approx(41**0.5)
    assert rows["rotation", "RZ"]["gradient_norm"] == 3
    for axis in ("layer", "qubit", "rotation", "slot"):
        totals = sum(row["gradient_norm"]**2 for (group, _), row in rows.items() if group == axis)
        assert totals == pytest.approx(all_angles["gradient_norm"]**2)


@pytest.mark.parametrize("n,rot,cnot", [(5, 720, 192), (7, 252, 72), (9, 81, 24)])
def test_audit_resource_counts(n, rot, cnot):
    model = QuantumCore(QuantumConfig(n))
    row, diagram = audit.resources(model)
    assert row["parameters"] == 9*n
    assert row["applications_per_descriptor"] == 512 // 2**n
    assert row["rotations_per_descriptor"] == rot and row["cnots_per_descriptor"] == cnot
    assert diagram.count("RY") + diagram.count("RZ") == row["rotations_per_block"]
    assert diagram.count("●") == row["cnots_per_block"]
