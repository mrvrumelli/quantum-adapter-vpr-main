import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageFile

from cosplace_vpr import CosPlaceExtractor
from cosplace_vpr.extractor import REVISION
from cosplace_vpr.prepare import load_prepared, main, prepare
from cosplace_vpr.sf_xl import GroundTruth, SmallTestV1, parse_utm


@pytest.fixture
def root(tmp_path):
    root = tmp_path / "test"
    # Deliberately create files out of order. Row 1 is exactly 25 m from
    # query 0, row 2 is just outside, and the middle query has no positives.
    points = {
        "database": [(200, 0), (15, 20), (0, 0), (25.001, 0)],
        "queries_v1": [(100, 0), (200, 0), (0, 0)],
    }
    for split, coords in points.items():
        folder = root / split
        folder.mkdir(parents=True)
        for i, (east, north) in enumerate(coords):
            name = f"@{500000 + east:.3f}@{4180000 + north:.2f}@10@S@{i}@.jpg"
            color = (40 * i, 100, 30)
            Image.new("RGB", (81, 65), color).save(folder / name)
    return root


def test_utm_uses_basename_and_retains_precision():
    path = "parent@with@symbols/@0543210.003@4180000.19@10@S@photo@.jpg"
    assert parse_utm(path) == (543210.003, 4180000.19)


@pytest.mark.parametrize(
    "name",
    ["bad.jpg", "@1@2.jpg", "@@2@x.jpg", "@x@2@.jpg", "@nan@2@x.jpg", "@1@inf@x.jpg"],
)
def test_bad_coordinates(name):
    with pytest.raises(ValueError, match="coordinates"):
        parse_utm(name)


def test_recursive_string_order_and_split_selection(root):
    db = root / "database"
    first, second, *_ = sorted(db.glob("*.jpg"))
    for image, nested in [(first, "a"), (second, "a-b")]:
        (db / nested).mkdir()
        image.rename(db / nested / image.name)
    (db / "readme.txt").write_text("ignored")
    (root / "queries").mkdir()
    (root / "queries" / "bad.jpg").touch()
    data = SmallTestV1.load(root)
    assert data.database.paths == tuple(sorted(str(p) for p in db.rglob("*.jpg")))
    assert len(data.queries_v1.paths) == 3
    assert data.database.utms.dtype == np.float64
    assert data.database.utms.shape == (4, 2)
    assert data.database.utms[:, 0].tolist() == [500025.001, 500200, 500015, 500000]


def test_path_lists_override_sorting_and_require_complete_membership(root):
    folder = root / "queries_v1"
    names = sorted((p.name for p in folder.iterdir()), reverse=True)
    sidecar = root / "queries_v1_images_paths.txt"
    sidecar.write_text("\n".join(names) + "\n")
    queries = SmallTestV1.load(root).queries_v1
    assert queries.paths == tuple(str(folder / name) for name in names)
    assert queries.utms[:, 0].tolist() == [500200, 500100, 500000]
    for invalid in [names[:-1], [names[0]] * 3, names[:2] + ["../extra.jpg"], []]:
        sidecar.write_text("\n".join(invalid))
        with pytest.raises(ValueError, match="exactly once"):
            SmallTestV1.load(root)


def test_missing_empty_and_malformed_splits(tmp_path):
    (tmp_path / "database").mkdir()
    with pytest.raises(ValueError, match="No .jpg"):
        SmallTestV1.load(tmp_path)
    (tmp_path / "database" / "@1@2@x.jpg").touch()
    with pytest.raises(FileNotFoundError, match="queries_v1"):
        SmallTestV1.load(tmp_path)
    (tmp_path / "queries_v1").mkdir()
    (tmp_path / "queries_v1" / "bad.jpg").touch()
    with pytest.raises(ValueError, match="bad.jpg"):
        SmallTestV1.load(tmp_path)


def test_radius_includes_boundary_and_preserves_empty_rows(root, tmp_path):
    truth = GroundTruth.build(SmallTestV1.load(root))
    assert set(truth.positives(0)) == {0, 1}
    assert truth.positives(1).size == 0
    assert truth.positives(2).tolist() == [3]
    assert truth.queries_without_positives.tolist() == [1]
    assert truth.indptr.tolist() == [0, 2, 2, 3]
    with pytest.raises(IndexError):
        truth.positives(-1)
    path = tmp_path / "ground_truth.npz"
    truth.save(path)
    restored = GroundTruth.load(path)
    assert restored.database_paths == truth.database_paths
    assert restored.query_paths == truth.query_paths
    for key in ["database_utms", "query_utms", "indices", "indptr"]:
        np.testing.assert_array_equal(getattr(restored, key), getattr(truth, key))


def test_all_queries_can_be_empty(root):
    for path in (root / "queries_v1").iterdir():
        path.rename(path.with_name(path.name.replace("4180000", "4190000")))
    truth = GroundTruth.build(SmallTestV1.load(root))
    assert truth.indptr.tolist() == [0, 0, 0, 0]
    assert truth.indices.size == 0 and truth.indices.dtype == np.int64


def test_invalid_indices_offsets_and_coordinates_are_rejected(root):
    truth = GroundTruth.build(SmallTestV1.load(root))
    with pytest.raises(ValueError, match="indices"):
        replace(truth, indices=np.array([0, 1, 4]))
    with pytest.raises(ValueError, match="offsets"):
        replace(truth, indptr=np.array([0, 2, 1, 3]))
    with pytest.raises(ValueError, match="UTM"):
        replace(truth, query_utms=truth.query_utms[::-1])


def test_cli_alignment_and_cache_reuse(root, tmp_path, offline_hub, capsys):
    output = tmp_path / "prepared"
    args = ["--root", str(root), "--output", str(output), "--device", "cpu"]
    main(args)
    log = capsys.readouterr().out
    assert "queries without positives 1 (all retained)" in log and "100%" in log
    assert {p.name for p in output.iterdir()} == {
        "database.npz", "queries_v1.npz", "ground_truth.npz", "manifest.json"
    }
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["dataset"] == "SF-XL Small Test V1"
    assert manifest["database_count"] == 4 and manifest["query_count"] == 3
    assert manifest["positive_pairs"] == 3 and manifest["queries_without_positives"] == [1]
    db, queries, truth = load_prepared(output)
    assert db.metadata["settings"]["batch_size"] == 16
    assert queries.metadata["settings"]["batch_size"] == 1
    assert offline_hub.call_count == 2
    main(args)
    assert "checking cache" in capsys.readouterr().out
    assert offline_hub.call_count == 2
    net = CosPlaceExtractor()
    for cache, paths in [(db, truth.database_paths), (queries, truth.query_paths)]:
        expected = torch.stack([net.extract(path) for path in paths])
        torch.testing.assert_close(cache.descriptors, expected)
    with pytest.raises(ValueError, match="row order"):
        truth.check_alignment(replace(db, paths=db.paths[::-1]), queries)


def test_changed_database_order_rebuilds_only_that_split(root, tmp_path, offline_hub):
    output = tmp_path / "prepared"
    prepare(root, output)
    before, _, _ = load_prepared(output)
    names = [Path(p).name for p in reversed(before.paths)]
    (root / "database_images_paths.txt").write_text("\n".join(names))
    prepare(root, output)
    after, _, truth = load_prepared(output)
    assert offline_hub.call_count == 3
    assert after.paths == before.paths[::-1]
    torch.testing.assert_close(after.descriptors, before.descriptors.flip(0))
    assert set(truth.positives(0)) == {2, 3}
    assert truth.positives(2).tolist() == [0]


@pytest.mark.parametrize("key", ["query_count", "index_base", "positive_distance_m"])
def test_reject_mixed_archives_and_stale_manifest(root, tmp_path, offline_hub, key):
    output = tmp_path / "prepared"
    manifest = prepare(root, output)
    manifest[key] = 99
    (output / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="disagrees"):
        load_prepared(output)
    (output / "database.npz").write_bytes((output / "queries_v1.npz").read_bytes())
    with pytest.raises(ValueError, match="SHA-256"):
        load_prepared(output)


@pytest.mark.integration
def test_preparation_against_pinned_test_dataset(root, tmp_path, monkeypatch):
    output = tmp_path / "reference"
    prepare(root, output, device="cpu")
    database, queries, truth = load_prepared(output)
    hub = Path(torch.hub.get_dir()) / f"gmberton_CosPlace_{REVISION}"
    monkeypatch.syspath_prepend(str(hub))
    # The upstream dataset_utils import sets this global Pillow flag.
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", True)
    from datasets.test_dataset import TestDataset

    reference = TestDataset(str(root), queries_folder="queries_v1", positive_dist_threshold=25)
    assert database.paths == tuple(reference.database_paths)
    assert queries.paths == tuple(reference.queries_paths)
    np.testing.assert_array_equal(truth.database_utms, reference.database_utms)
    np.testing.assert_array_equal(truth.query_utms, reference.queries_utms)
    for i, expected in enumerate(reference.positives_per_query):
        np.testing.assert_array_equal(truth.positives(i), expected)
    net = CosPlaceExtractor()
    combined = torch.cat([database.descriptors, queries.descriptors])
    with torch.inference_mode():
        for i in range(len(reference)):
            image, index = reference[i]
            expected = net.model(image[None])[0]
            torch.testing.assert_close(combined[index], expected, atol=1e-5, rtol=1e-4)
