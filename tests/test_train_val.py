import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from cosplace_vpr.cache import DescriptorCache
from cosplace_vpr.data_cli import (
    audit_main, evaluate_val_main, inspect_train_main, prepare_train_main, prepare_val_main,
)
from cosplace_vpr.extractor import CHECKPOINT_SHA256, sha256_file
from cosplace_vpr.leakage import audit_splits
from cosplace_vpr.train_val import (
    TRAIN_CACHE, VAL_CACHE, SmallValidation, evaluate_validation, load_train, load_train_images,
    load_validation, prepare_train, prepare_validation,
)
from cosplace_vpr.triplets import TripletDataset


def _image(folder, east, label, red):
    folder.mkdir(parents=True, exist_ok=True)
    name = f"@{500000 + east:.3f}@4180000.00@10@S@037.71@-122.42@{label}@@0@@@@201904@@.jpg"
    path = folder / name
    Image.new("RGB", (41, 32), (red, 80, 20)).save(path)
    return path


@pytest.fixture
def images(tmp_path):
    root = tmp_path / "small"
    for i, x in enumerate((0, 5, 25, 30, 55, 60, 99)):
        _image(root / "train" / ("37.72" if i % 2 else "37.71"), x, f"train{i}", 20 + i * 20)
    _image(root / "val/database", 100, "db1", 50)
    _image(root / "val/database", 0, "db0", 215)
    _image(root / "val/queries", 25, "q0", 200)
    _image(root / "val/queries", 200, "q1", 15)
    _image(root / "test/database", 0, "test_db", 230)
    _image(root / "test/queries_v1", 500, "test_query", 250)
    return root


def test_train_order_ids_and_validation_paths(images):
    train = images / "train"
    rows = load_train_images(train)
    assert rows.paths == tuple(sorted(str(p.resolve()) for p in train.rglob("*.jpg")))
    assert len(set(rows.image_ids)) == len(rows.paths) == 7
    assert rows.utms.dtype == np.float64 and rows.utms[0].tolist() == [500000, 4180000]
    assert load_train_images(train).image_ids == rows.image_ids
    paths = [str(Path(p).relative_to(train.resolve())) for p in reversed(rows.paths)]
    (images / "train_images_paths.txt").write_text("\n".join(paths))
    assert load_train_images(train).paths == rows.paths[::-1]
    val = SmallValidation.load(images / "val")
    assert val.database.utms[:, 0].tolist() == [500000, 500100]
    assert val.queries.utms[:, 0].tolist() == [500025, 500200]
    assert val.queries.utms.dtype == val.database.utms.dtype == np.float64


def test_loader_rejects_duplicate_ids_bad_metadata_and_other_splits(images):
    for sub in ("test", "val", "test/database", "test/queries_v1", "val/queries"):
        with pytest.raises(ValueError, match="training split"):
            load_train_images(images / sub)
    path = next((images / "train").rglob("*.jpg"))
    bad = path.with_name(path.name.replace("@10@S@", "@12@N@"))
    path.rename(bad)
    with pytest.raises(ValueError, match="zone"):
        load_train_images(images / "train")
    bad.rename(path)
    duplicate = images / "train" / "another" / path.name
    duplicate.parent.mkdir()
    duplicate.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="duplicate SF-XL"):
        load_train_images(images / "train")


def test_train_preparation_reuse_and_offline_read(images, tmp_path, offline_hub, monkeypatch, capsys):
    cache = tmp_path / "cache"
    args = ["--root", str(images / "train"), "--cache-dir", str(cache), "--batch-size", "2"]
    prepare_train_main(args)
    before = {p.name: sha256_file(p) for p in cache.iterdir()}
    assert set(before) == {"coordinates.npz", "descriptors.npz", "manifest.json"}
    manifest = json.loads((cache / "manifest.json").read_text())
    assert manifest["counts"]["descriptors"] == 7
    settings = manifest["descriptors"]["settings"]
    assert settings["batch_size"] == 2 and settings["checkpoint_sha256"] == CHECKPOINT_SHA256
    assert settings["preprocessing"]["resize"] is None
    prepare_train_main(args + ["--device", "cuda"])
    assert offline_hub.call_count == 1
    assert before == {p.name: sha256_file(p) for p in cache.iterdir()}
    assert "Reused verified" in capsys.readouterr().out
    images.rename(tmp_path / "offline")
    monkeypatch.setattr("PIL.Image.open", lambda *a: pytest.fail("Opened a source image"))
    monkeypatch.setattr("torch.hub.load", lambda *a: pytest.fail("Loaded the model"))
    data = load_train(cache)
    assert data.utms.dtype == np.float64
    descriptors = data.cache.descriptors
    assert descriptors.shape == (7, 512) and descriptors.dtype == torch.float32
    torch.testing.assert_close(descriptors.norm(dim=1), torch.ones(7))
    inspect_train_main(["--cache-dir", str(cache), "--seed", "42", "--examples", "2"])
    report = json.loads(capsys.readouterr().out)
    assert report["prepared_manifest_sha256"] == before["manifest.json"]
    assert report["eligible_anchors"] > 0 and len(report["examples"]) == 2
    assert report["examples"][0]["indices"] == TripletDataset(cache, seed=42)[0]["indices"].tolist()


def test_validation_ground_truth_metrics_and_isolation(images, tmp_path, offline_hub):
    cache = tmp_path / "valcache"
    out = tmp_path / "results"
    args = ["--root", str(images / "val"), "--cache-dir", str(cache)]
    prepare_val_main(args)
    prepare_val_main(args)
    assert offline_hub.call_count == 2
    data = load_validation(cache)
    assert data.truth.indptr.tolist() == [0, 1, 1]
    assert data.truth.indices.tolist() == [0]
    assert data.truth.queries_without_positives.tolist() == [1]
    assert data.queries.shape == data.database.shape == (2, 512)
    evaluate_val_main(["--cache-dir", str(cache), "--output", str(out)])
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["dataset"] == "SF-XL Small Validation"
    assert metrics["positive_pairs"] == 1 and metrics["queries_without_positives_count"] == 1
    assert metrics["theoretical_max_recall_percent"] == 50
    assert all(row["recall_percent"] == 50 for row in metrics["recall_at_k"].values())
    assert metrics["mrr_at_20"] == 0.5
    assert "literature_reference_only" not in metrics
    assert {p.name for p in out.iterdir()} == {"metrics.json", "predictions.npz", "per_query.csv"}
    with pytest.raises(ValueError, match="Train manifest"):
        TripletDataset(cache)
    with pytest.raises(ValueError, match="separate validation"):
        evaluate_validation(cache, "results/sf_xl/small/test_v1/baseline")
    other = tmp_path / "wrong"
    other.mkdir()
    (other / "queries_v1.npz").touch()
    with pytest.raises(ValueError, match="Test V1"):
        prepare_validation(images / "val", other)


@pytest.mark.parametrize("damage", ["archive", "manifest", "coordinates", "stale", "test"])
def test_train_integrity_before_reuse(images, tmp_path, offline_hub, damage):
    cache = tmp_path / "traincache"
    root = images / "train"
    manifest = prepare_train(root, cache)
    path = cache / "coordinates.npz"
    if damage == "archive":
        path.write_bytes(b"corrupted")
    elif damage == "manifest":
        manifest["counts"]["descriptors"] += 1
    elif damage == "coordinates":
        with np.load(path, allow_pickle=False) as data:
            arrays = dict(data)
        arrays["image_ids"] = arrays["image_ids"][::-1]
        np.savez(path, **arrays)
        manifest["sha256"][path.name] = sha256_file(path)
    elif damage == "stale":
        next(root.rglob("*.jpg")).write_bytes(b"changed")
    else:
        manifest["dataset"] = "SF-XL Small Test V1"
    (cache / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        prepare_train(root, cache)
    assert offline_hub.call_count == 1


def test_validation_rejects_misaligned_ids(images, tmp_path, offline_hub):
    cache = tmp_path / "cache"
    manifest = prepare_validation(images / "val", cache)
    path = cache / "ground_truth.npz"
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    arrays["query_ids"] = arrays["query_ids"][::-1]
    np.savez(path, **arrays)
    manifest["sha256"][path.name] = sha256_file(path)
    (cache / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="row identity"):
        load_validation(cache)


def test_wrong_checkpoint_rejected_even_when_archive_digest_matches(images, tmp_path, offline_hub):
    folder = tmp_path / "cache"
    manifest = prepare_train(images / "train", folder)
    path = folder / "descriptors.npz"
    cache = DescriptorCache.load(path)
    cache.metadata["settings"]["checkpoint_sha256"] = "0" * 64
    cache._save(path)
    manifest["descriptors"] = cache.metadata
    manifest["sha256"][path.name] = sha256_file(path)
    (folder / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        TripletDataset(folder)


def test_training_rejects_a_mixed_dataset_root(images, tmp_path, offline_hub):
    with pytest.raises(ValueError, match="Validation or Test V1"):
        prepare_train(images, tmp_path / "mixed")
    assert offline_hub.call_count == 0
    assert not (tmp_path / "mixed").exists()


def test_leakage_geography_view_ids_and_bytes_are_distinct(images, tmp_path):
    report = audit_splits(images)
    assert not report["exact_duplicates"] and not report["repeated_identifiers"]
    assert report["comparisons"][0]["minimum_distance_m"] == 0
    source = next((images / "train").rglob("*.jpg"))
    other = images / "test/database" / source.name
    Image.new("RGB", (41, 32), (0, 10, 0)).save(other)
    report = audit_splits(images)
    assert report["repeated_identifiers"] and not report["exact_duplicates"]
    other.write_bytes(source.read_bytes())
    output = tmp_path / "audit.json"
    with pytest.raises(SystemExit) as exc:
        audit_main(["--root", str(images), "--output", str(output)])
    assert exc.value.code != 0
    report = json.loads(output.read_text())
    assert report["exact_duplicates"]
    assert any(row["shared_sha256"] == row["matching_rgb_among_shared_ids"] == 1
               for row in report["comparisons"])


def test_same_content_different_names_is_rejected(images, tmp_path, offline_hub):
    first, second, *_ = (images / "train").rglob("*.jpg")
    second.write_bytes(first.read_bytes())
    with pytest.raises(ValueError, match="Duplicate image SHA-256"):
        prepare_train(images / "train", tmp_path / "cache")


@pytest.mark.integration
def test_shared_local_data_and_validation_baseline(tmp_path):
    if not all((p / "manifest.json").exists() for p in (TRAIN_CACHE, VAL_CACHE)):
        pytest.skip("Local Small Train and Validation caches unavailable")
    triplets = TripletDataset(seed=42, return_distances=True)
    assert len(triplets) > 0
    sample = triplets[0]
    assert sample["distances_m"][0] <= 25 and sample["distances_m"][1] >= 50
    val = load_validation()
    metrics = evaluate_validation(output=tmp_path / "val")
    assert metrics["query_count"] == len(val.queries)
    assert metrics["database_count"] == len(val.database)
    assert metrics["positive_pairs"] == len(val.truth.indices)
    with np.load(tmp_path / "val/predictions.npz", allow_pickle=False) as data:
        predictions = data["database_indices"]
    ranks = []
    for i, row in enumerate(predictions):
        positives = set(val.truth.positives(i))
        ranks.append(next((k for k, item in enumerate(row, 1) if item in positives), 0))
    for k in (1, 5, 10, 20):
        hits = sum(0 < rank <= k for rank in ranks)
        assert metrics["recall_at_k"][str(k)]["successful_queries"] == hits
    assert metrics["mrr_at_20"] == pytest.approx(np.mean([1/r if r else 0 for r in ranks]))
