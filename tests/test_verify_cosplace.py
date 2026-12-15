"""Exercise the M05 command in an isolated project with synthetic images."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from cosplace_vpr.evaluate import evaluate_baseline
from cosplace_vpr.prepare import prepare


@pytest.mark.integration
def test_official_verification_and_discrepancies(tmp_path, monkeypatch):
    project = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("TORCH_HOME", str(Path(torch.hub.get_dir()).resolve().parent))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(project), str(project / "src")]))
    monkeypatch.chdir(tmp_path)
    root = Path("data/sf_xl/small/test")
    (root / "database").mkdir(parents=True)
    (root / "queries_v1").mkdir()
    rng = np.random.default_rng(42)
    for i in range(21):
        image = Image.fromarray(rng.integers(0, 256, (72, 81, 3), dtype=np.uint8))
        image.save(root / "database" / f"@{500000 + 100*i}@4180000@db.jpg")
        if i == 0:
            image.save(root / "queries_v1/@500000@4180000@match.jpg")
            image.save(root / "queries_v1/@600000@4180000@empty.jpg")
    prepare(device="cpu")
    evaluate_baseline()
    directory = Path("results/sf_xl/small/test_v1")
    target = directory / "verification/comparison.json"
    command = [sys.executable, "-m", "scripts.verify_cosplace"]
    subprocess.run(command, check=True)
    report = json.loads(target.read_text())
    assert report["status"] == "verified"
    assert report["official_counts"]["queries_without_positives_count"] == 1
    assert report["recall_at_k"]["1"]["official_percent"] == 50.0
    assert report["official_evaluator_output"].startswith("R@1: 50.0, R@5:")

    # Alter only the disposable local reference. Upstream must score independently.
    metrics_path = directory / "baseline/metrics.json"
    metrics = json.loads(metrics_path.read_text())
    metrics["recall_at_k"]["1"].update(successful_queries=0, recall_percent=0.0)
    metrics_path.write_text(json.dumps(metrics))
    path = directory / "baseline/predictions.npz"
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    arrays["database_indices"][0, :2] = arrays["database_indices"][0, 1::-1]
    np.savez(path, **arrays, allow_pickle=False)
    assert subprocess.run(command).returncode != 0
    changed = json.loads(target.read_text())
    assert changed["status"] == "needs_review"
    assert changed["recall_at_k"]["1"]["difference_pp"] == 50.0
    assert set(changed["discrepancies"]) == {"ordered_predictions", "recall_and_counts"}
