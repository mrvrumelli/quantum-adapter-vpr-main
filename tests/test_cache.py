import json
from pathlib import Path

import numpy as np
import pytest
import torch

from cosplace_vpr import DescriptorCache, extract_cached, extractor
from cosplace_vpr.cli import main


@pytest.fixture
def paths(pictures, tmp_path):
    files = [tmp_path / "café.png", tmp_path / "second.png"]
    for picture, path in zip(pictures, files):
        picture.save(path)
    return files


def test_cache_round_trip_and_reuse(offline_hub, paths, tmp_path):
    target = tmp_path / "cache" / "queries.npz"
    images = [paths[1], paths[0], paths[1]]
    first = extract_cached(images, target, batch_size=1)
    with np.load(target, allow_pickle=False) as archive:
        assert archive["descriptors"].shape == (3, 512)
        assert archive["descriptors"].dtype == np.float32
        assert archive["paths"].tolist() == [str(p.resolve()) for p in images]
        assert archive["image_sha256"].tolist() == [extractor.sha256_file(p) for p in images]
        metadata = json.loads(archive["metadata"].item())
    settings = metadata["settings"]
    assert settings["checkpoint_sha256"] == extractor.CHECKPOINT_SHA256
    assert settings["revision"] == extractor.REVISION
    assert settings["device"] == "cpu" and settings["batch_size"] == 1
    assert settings["preprocessing"]["resize"] is None
    assert settings["versions"]["torch"] == torch.__version__
    again = extract_cached(images, target, batch_size=1)
    assert first.metadata == again.metadata
    assert torch.equal(first.descriptors, again.descriptors)
    assert torch.equal(first.descriptors[0], first.descriptors[2])
    assert not torch.equal(first.descriptors[0], first.descriptors[1])
    offline_hub.assert_called_once()


def test_cache_invalidates_for_order_content_and_settings(offline_hub, paths, tmp_path):
    target = tmp_path / "database.npz"
    first = extract_cached(paths, target)
    reordered = extract_cached(paths[::-1], target)
    torch.testing.assert_close(first.descriptors.flip(0), reordered.descriptors)
    paths[1].write_bytes(paths[0].read_bytes())
    changed = extract_cached(paths[::-1], target)
    assert not torch.equal(reordered.descriptors[0], changed.descriptors[0])
    updated = extract_cached(paths[::-1], target, batch_size=1)
    assert updated.metadata["settings"]["batch_size"] == 1
    assert offline_hub.call_count == 4


def test_cache_requires_matching_model_revision(offline_hub, paths, tmp_path, monkeypatch):
    target = tmp_path / "database.npz"
    extract_cached(paths, target)
    monkeypatch.setattr(extractor, "REVISION", "a" * 40)
    refreshed = extract_cached(paths, target)
    assert refreshed.metadata["settings"]["revision"] == "a" * 40
    assert offline_hub.call_count == 2


def test_failed_write_preserves_previous_cache(offline_hub, paths, tmp_path, monkeypatch):
    target = tmp_path / "out.npz"
    original = extract_cached(paths, target)

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez", fail)
    with pytest.raises(OSError, match="disk full"):
        extract_cached(paths[::-1], target)
    assert DescriptorCache.load(target).paths == original.paths


def test_invalid_cached_vectors_are_rejected(offline_hub, paths, tmp_path):
    target = tmp_path / "invalid.npz"
    result = extract_cached(paths, target)
    np.savez(
        target,
        paths=result.paths,
        image_sha256=result.image_sha256,
        descriptors=np.zeros((2, 512), dtype=np.float32),
        metadata=json.dumps(result.metadata),
    )
    with pytest.raises(ValueError, match="L2-normalized"):
        DescriptorCache.load(target)


def test_cli(offline_hub, paths, tmp_path, capsys):
    output = tmp_path / "out.npz"
    main([str(paths[0]), "--output", str(output), "--device", "cpu", "--batch-size", "1"])
    assert "(1, 512)" in capsys.readouterr().out
    assert DescriptorCache.load(output).descriptors.shape == (1, 512)
    with pytest.raises(SystemExit) as exc:
        main([str(paths[0]), "-o", str(output), "--batch-size", "0"])
    assert exc.value.code == 2
    assert "batch_size" in capsys.readouterr().err


def test_cli_shows_where_it_looked_for_missing_image(offline_hub, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["image.jpg", "-o", "descriptors.npz"])
    assert exc.value.code == 2
    assert str(Path.cwd() / "image.jpg") in capsys.readouterr().err
    offline_hub.assert_not_called()
