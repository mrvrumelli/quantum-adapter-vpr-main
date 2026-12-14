import csv
import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from cosplace_vpr.cache import DescriptorCache, _settings
from cosplace_vpr.evaluate import DEFAULT_PREPARED, evaluate_baseline, main
from cosplace_vpr.extractor import CHECKPOINT_SHA256, sha256_file
from cosplace_vpr.prepare import ARCHIVES, _summary, load_prepared
from cosplace_vpr.sf_xl import GroundTruth


@pytest.fixture
def prepared(tmp_path):
    """Make a self-contained cache with no image files and known nearest neighbors."""
    root = tmp_path / "prepared"
    root.mkdir()
    truth = GroundTruth(
        ("db/@0@0@a.jpg", "db/@100@0@b.jpg", "db/@200@0@c.jpg"),
        ("q/@100@0@q,1.jpg", "q/@300@0@q2.jpg"),
        np.array([[0, 0], [100, 0], [200, 0]], dtype=np.float64),
        np.array([[100, 0], [300, 0]], dtype=np.float64),
        np.array([0, 1, 1], dtype=np.int64),
        np.array([1], dtype=np.int64),
    )
    truth.save(root / "ground_truth.npz")
    vectors = torch.eye(512)[:3].clone()
    vectors[2] = -vectors[0]
    manifest = {"format_version": 1, **_summary(truth)}
    for split, paths, values, batch in [
        ("database", truth.database_paths, vectors, 16),
        ("queries_v1", truth.query_paths, vectors[[0, 2]], 1),
    ]:
        metadata = {"format_version": 1, "settings": _settings(torch.device("cpu"), batch)}
        manifest[split] = metadata
        cache = DescriptorCache(paths, ("0" * 64,) * len(paths), values, metadata)
        cache._save(root / f"{split}.npz")
    manifest["sha256"] = {name: sha256_file(root / name) for name in ARCHIVES}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def test_cli_serialization_and_cache_only_execution(prepared, tmp_path, capsys, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Evaluation tried to open images or load the model")

    monkeypatch.setattr("cosplace_vpr.extractor.CosPlaceExtractor", forbidden)
    monkeypatch.setattr("torch.hub.load", forbidden)
    monkeypatch.setattr("PIL.Image.open", forbidden)
    out = tmp_path / "custom" / "output"
    before = {p.name: sha256_file(p) for p in prepared.iterdir()}
    main(["--prepared", str(prepared), "--output", str(out)])
    log = capsys.readouterr().out
    assert "Recall@20" in log and "MRR@20 (truncated" in log
    assert before == {p.name: sha256_file(p) for p in prepared.iterdir()}
    assert {p.name for p in out.iterdir()} == {"metrics.json", "predictions.npz", "per_query.csv"}
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["prepared_manifest_sha256"] == before["manifest.json"]
    assert metrics["model"]["checkpoint_sha256"] == CHECKPOINT_SHA256
    assert metrics["settings"]["returned_k"] == 3
    assert metrics["settings"]["index"] == "faiss.IndexFlatL2"
    assert metrics["recall_at_k"]["1"]["successful_queries"] == 0
    assert metrics["recall_at_k"]["5"]["recall_percent"] == 50
    assert metrics["mrr_at_20"] == 0.25
    assert metrics["theoretical_max_recall_percent"] == 50
    assert metrics["retrieval_time_seconds"] >= metrics["search_seconds"] >= 0
    with np.load(out / "predictions.npz", allow_pickle=False) as data:
        assert set(data.files) == {"query_indices", "database_indices", "squared_l2_distances"}
        np.testing.assert_array_equal(data["query_indices"], [0, 1])
        np.testing.assert_array_equal(data["database_indices"], [[0, 1, 2], [2, 1, 0]])
        np.testing.assert_allclose(data["squared_l2_distances"], [[0, 2, 4], [0, 2, 4]])
    with (out / "per_query.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["query_path"] == "q/@100@0@q,1.jpg"
    assert rows[0]["first_correct_rank_at_20"] == "2"
    assert rows[0]["success_at_1"] == "0" and rows[0]["success_at_5"] == "1"
    assert float(rows[0]["reciprocal_rank_at_20"]) == 0.5
    assert rows[1]["top1_database_index"] == "2"
    assert rows[1]["top1_database_path"] == "db/@200@0@c.jpg"
    assert rows[1]["positive_count"] == "0"
    assert rows[1]["first_correct_rank_at_20"] == ""
    assert rows[1]["success_at_20"] == "0"


@pytest.mark.parametrize("corruption, message", [
    ("sha", "SHA-256"), ("paths", "row order"), ("model", "checkpoint_sha256"),
])
def test_bad_cache_is_rejected_before_output(prepared, tmp_path, corruption, message):
    path = prepared / "database.npz"
    cache = DescriptorCache.load(path)
    manifest_path = prepared / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if corruption == "sha":
        manifest["sha256"][path.name] = "0" * 64
    else:
        if corruption == "model":
            cache.metadata["settings"]["checkpoint_sha256"] = "0" * 64
            manifest["database"] = cache.metadata
            cache._save(path)
        else:
            replace(cache, paths=cache.paths[::-1])._save(path)
        manifest["sha256"][path.name] = sha256_file(path)
    manifest_path.write_text(json.dumps(manifest))
    output = tmp_path / "bad"
    with pytest.raises(ValueError, match=message):
        evaluate_baseline(prepared, output)
    assert not output.exists()


@pytest.mark.integration
def test_complete_local_cache_repeatability(tmp_path):
    if not (DEFAULT_PREPARED / "manifest.json").exists():
        pytest.skip("Local Small Test V1 descriptor caches unavailable")
    db, queries, truth = load_prepared()
    first = evaluate_baseline(output=tmp_path / "first")
    repeat = evaluate_baseline(output=tmp_path / "repeat")
    assert first["recall_at_k"] == repeat["recall_at_k"]
    assert first["mrr_at_20"] == pytest.approx(repeat["mrr_at_20"], abs=1e-12)
    with (
        np.load(tmp_path / "first/predictions.npz", allow_pickle=False) as a,
        np.load(tmp_path / "repeat/predictions.npz", allow_pickle=False) as b,
    ):
        indices = a["database_indices"]
        distances = a["squared_l2_distances"]
        assert indices.shape == distances.shape == (len(queries.paths), min(20, len(db.paths)))
        np.testing.assert_array_equal(indices, b["database_indices"])
        np.testing.assert_allclose(distances, b["squared_l2_distances"], atol=1e-6)
    for k in (1, 5, 10, 20):
        hits = sum(np.isin(row[:k], truth.positives(i)).any() for i, row in enumerate(indices))
        assert first["recall_at_k"][str(k)]["successful_queries"] == hits
