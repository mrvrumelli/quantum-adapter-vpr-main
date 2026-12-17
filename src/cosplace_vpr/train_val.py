"""SF-XL Small Train and Validation, with independently verifiable offline caches."""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import sklearn
import torch

from .cache import DescriptorCache, _settings, extract_cached
from .evaluate import (
    DEFAULT_OUTPUT as TEST_RESULTS, EvaluationData, _validate_model,
    evaluate_descriptors, write_results,
)
from .extractor import sha256_file, validate_batch_size
from .prepare import DEFAULT_OUTPUT as TEST_CACHE
from .sf_xl import DEFAULT_ROOT, RADIUS_M, GroundTruth, ImageSplit, parse_utm

TRAIN = "SF-XL Small Train"
VAL = "SF-XL Small Validation"
TRAIN_ROOT = DEFAULT_ROOT.parent / "train"
VAL_ROOT = DEFAULT_ROOT.parent / "val"
TRAIN_CACHE = TEST_CACHE.parent / "train"
VAL_CACHE = TEST_CACHE.parent / "val"
VAL_RESULTS = TEST_RESULTS.parents[1] / "val/baseline"
TRAIN_FILES = ("descriptors.npz", "coordinates.npz")
VAL_FILES = ("database.npz", "queries.npz", "ground_truth.npz")


def _check_views(paths: tuple[str, ...]) -> None:
    ids = {Path(p).name for p in paths}
    if not ids or len(ids) != len(paths):
        raise ValueError("Empty split or duplicate SF-XL image identifiers")
    for record in ids:
        fields = record.split("@")
        # Parse coordinates separately so synthetic and abbreviated SF-XL records
        # can use the same path reader. Check geographic metadata when supplied.
        if len(fields) >= 6 and fields[3:5] != ["10", "S"]:
            raise ValueError(f"Unexpected SF-XL UTM zone in {record}")
        if len(fields) >= 10:
            lat, lon, heading = map(float, (fields[5], fields[6], fields[9]))
            if not (fields[7] and -90 <= lat <= 90 and -180 <= lon <= 180 and 0 <= heading <= 360):
                raise ValueError(f"Invalid SF-XL view metadata in {record}")


def _check_train_root(root: Path) -> None:
    if (root.name.lower() in {"test", "test_v1", "val", "database", "queries", "queries_v1"}
            or root.parent.name.lower() in {"test", "test_v1", "val"}):
        raise ValueError("Expected the undivided SF-XL training split")


def _check_train_paths(root: Path, paths: tuple[str, ...]) -> None:
    _check_train_root(root)
    for path in paths:
        relative = Path(path).relative_to(root)
        if ".." in relative.parts or {p.lower() for p in relative.parts[:-1]} & {
            "test", "test_v1", "val", "database", "queries", "queries_v1"
        }:
            raise ValueError("Validation or Test V1 paths cannot be used for training")
    _check_views(paths)


def load_train_images(root: str | Path = TRAIN_ROOT) -> ImageSplit:
    root = Path(root).expanduser().resolve()
    _check_train_root(root)
    split = ImageSplit.discover(root)
    _check_train_paths(root, split.paths)
    return split


@dataclass(frozen=True)
class SmallValidation:
    database: ImageSplit
    queries: ImageSplit

    @classmethod
    def load(cls, root: str | Path = VAL_ROOT) -> "SmallValidation":
        root = Path(root).expanduser().resolve()
        db = ImageSplit.discover(root / "database")
        queries = ImageSplit.discover(root / "queries")
        _check_views(db.paths + queries.paths)
        for folder, split in (("database", db), ("queries", queries)):
            if any(not Path(p).is_relative_to(root / folder) for p in split.paths):
                raise ValueError("Validation split resolves outside its dataset")
        return cls(db, queries)


@dataclass(frozen=True)
class PreparedTrain:
    cache: DescriptorCache
    image_ids: tuple[str, ...]
    utms: np.ndarray


def _check_descriptor(cache: DescriptorCache) -> None:
    settings = cache.metadata["settings"]
    expected = _settings(torch.device("cpu"), 1)
    for key in expected.keys() - {"device", "batch_size", "versions"}:
        if settings.get(key) != expected[key]:
            raise ValueError(f"Unexpected CosPlace {key}")
    validate_batch_size(settings.get("batch_size"))
    versions = settings.get("versions")
    if (not re.fullmatch(r"cpu|mps|cuda(:[0-9]+)?", str(settings.get("device")))
            or not isinstance(versions, dict)
            or any(not versions.get(key) for key in expected["versions"])):
        raise ValueError("Missing extraction settings")
    if len(set(cache.image_sha256)) != len(cache.paths):
        raise ValueError("Duplicate image SHA-256 within a split")
    if any(not re.fullmatch("[0-9a-f]{64}", digest) for digest in cache.image_sha256):
        raise ValueError("Invalid image SHA-256")


def _manifest(folder: Path, dataset: str) -> dict:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format_version") != 1 or manifest.get("dataset") != dataset:
        raise ValueError(f"Expected a {dataset} manifest")
    if (manifest.get("index_base") != 0 or manifest.get("image_identifier") != "SF-XL basename"
            or not Path(manifest.get("root", "")).is_absolute()):
        raise ValueError("Invalid manifest row identity")
    files = TRAIN_FILES if dataset == TRAIN else VAL_FILES
    for name in files:
        if sha256_file(folder / name) != manifest.get("sha256", {}).get(name):
            raise ValueError(f"Manifest SHA-256 mismatch for {name}")
    return manifest


def _read_split(folder: Path, name: str, manifest: dict) -> DescriptorCache:
    cache = DescriptorCache.load(folder / f"{name}.npz")
    _check_descriptor(cache)
    if (manifest[name] != cache.metadata or manifest["counts"][name] != len(cache.paths)
            or not manifest["ordering"][name]):
        raise ValueError(f"Manifest disagrees with {name}")
    return cache


def _read_train(folder: Path, manifest: dict) -> PreparedTrain:
    cache = _read_split(folder, "descriptors", manifest)
    _check_train_paths(Path(manifest["root"]), cache.paths)
    with np.load(folder / "coordinates.npz", allow_pickle=False) as data:
        ids = tuple(data["image_ids"].tolist())
        utms = data["utms"]
    if (ids != tuple(Path(p).name for p in cache.paths) or utms.dtype != np.float64
            or not np.array_equal(utms, [parse_utm(p) for p in cache.paths])):
        raise ValueError("Training IDs or coordinates disagree with descriptor order")
    return PreparedTrain(cache, ids, utms)


def load_train(folder: str | Path = TRAIN_CACHE) -> PreparedTrain:
    """Load only the train manifest and archives. No source images are needed."""
    folder = Path(folder).expanduser()
    return _read_train(folder, _manifest(folder, TRAIN))


def _val_summary(truth: GroundTruth) -> dict:
    return {
        "positive_distance_m": RADIUS_M,
        "positive_pairs": len(truth.indices),
        "queries_without_positives": truth.queries_without_positives.tolist(),
    }


def _read_validation(
    folder: Path, manifest: dict,
) -> tuple[DescriptorCache, DescriptorCache, GroundTruth]:
    db = _read_split(folder, "database", manifest)
    queries = _read_split(folder, "queries", manifest)
    _check_views(db.paths + queries.paths)
    if set(db.image_sha256).intersection(queries.image_sha256):
        raise ValueError("Exact duplicate images across validation splits")
    truth = GroundTruth.load(folder / "ground_truth.npz")
    truth.check_alignment(db, queries)
    with np.load(folder / "ground_truth.npz", allow_pickle=False) as data:
        for name, split, ids in (("database", db, "database_ids"), ("queries", queries, "query_ids")):
            root = Path(manifest["root"]) / name
            if (any(not Path(p).is_relative_to(root) for p in split.paths)
                    or data[ids].tolist() != [Path(p).name for p in split.paths]):
                raise ValueError(f"Validation {name} row identity mismatch")
    if manifest["ground_truth"] != _val_summary(truth):
        raise ValueError("Inconsistent validation manifest")
    return db, queries, truth


def load_validation(folder: str | Path = VAL_CACHE) -> EvaluationData:
    """Verify image identities, descriptor order and validation CSR alignment offline."""
    folder = Path(folder).expanduser()
    manifest_path = folder / "manifest.json"
    digest = sha256_file(manifest_path)
    db, queries, truth = _read_validation(folder, _manifest(folder, VAL))
    if sha256_file(manifest_path) != digest:
        raise ValueError("Validation manifest changed during loading")
    return EvaluationData(db.descriptors, queries.descriptors, truth, digest,
                          _validate_model(db, queries), VAL)


def _prepare(
    root: Path, output: Path, dataset: str, splits: dict[str, ImageSplit],
    device: str, batch_size: int, report: Callable[[str], None],
) -> dict:
    validate_batch_size(batch_size)
    if output == TEST_CACHE.resolve() or (output / "queries_v1.npz").exists():
        raise ValueError("Refusing to overwrite the Test V1 cache")
    files = TRAIN_FILES if dataset == TRAIN else VAL_FILES
    if (output / "manifest.json").exists():
        # A published cache must pass integrity checks before any reuse or writes.
        manifest = _manifest(output, dataset)
        if dataset == TRAIN:
            loaded = {"descriptors": _read_train(output, manifest).cache}
        else:
            db, queries, _ = _read_validation(output, manifest)
            loaded = {"database": db, "queries": queries}
        for name, split in splits.items():
            cache = loaded[name]
            if (cache.paths != split.paths or manifest["ordering"][name] != split.ordering
                    or any(sha256_file(Path(p)) != h for p, h in zip(
                        split.paths, cache.image_sha256, strict=True))):
                raise ValueError(f"Source images changed for {name}. Use a separate cache directory.")
        report(f"Reused verified {dataset} cache {manifest['counts']}")
        return manifest

    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format_version": 1, "dataset": dataset, "root": str(root), "index_base": 0,
        "counts": {name: len(split.paths) for name, split in splits.items()},
        "ordering": {name: split.ordering for name, split in splits.items()},
        "image_identifier": "SF-XL basename", "scikit_learn": sklearn.__version__,
    }
    hashes = set()
    for name, split in splits.items():
        def progress(phase: str, i: int, n: int) -> None:
            if i == n or i % 1000 == 0:
                report(f"{name} {phase} {i:,}/{n:,}")

        cache = extract_cached(split.paths, output / f"{name}.npz", device=device,
                               batch_size=batch_size, progress=progress)
        _check_descriptor(cache)
        if cache.paths != split.paths or hashes.intersection(cache.image_sha256):
            raise ValueError("Row mismatch or exact duplicate across splits")
        hashes.update(cache.image_sha256)
        manifest[name] = cache.metadata

    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        if dataset == TRAIN:
            train = splits["descriptors"]
            np.savez_compressed(stage / files[-1], image_ids=train.image_ids, utms=train.utms)
        else:
            truth = GroundTruth.from_splits(splits["database"], splits["queries"])
            manifest["ground_truth"] = _val_summary(truth)
            truth.save(stage / files[-1], include_ids=True)
        (stage / files[-1]).replace(output / files[-1])
        manifest["sha256"] = {name: sha256_file(output / name) for name in files}
        path = stage / "manifest.json"
        path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        path.replace(output / path.name)
    report(f"Prepared {dataset} at {output} {manifest['counts']}")
    return manifest


def prepare_train(
    root: str | Path = TRAIN_ROOT, output: str | Path = TRAIN_CACHE, *,
    device: str = "cpu", batch_size: int = 16, report: Callable[[str], None] = print,
) -> dict:
    root = Path(root).expanduser().resolve()
    return _prepare(root, Path(output).expanduser().resolve(), TRAIN,
                    {"descriptors": load_train_images(root)}, device, batch_size, report)


def prepare_validation(
    root: str | Path = VAL_ROOT, output: str | Path = VAL_CACHE, *,
    device: str = "cpu", batch_size: int = 16, report: Callable[[str], None] = print,
) -> dict:
    root = Path(root).expanduser().resolve()
    val = SmallValidation.load(root)
    return _prepare(root, Path(output).expanduser().resolve(), VAL,
                    {"database": val.database, "queries": val.queries}, device, batch_size, report)


def evaluate_validation(
    prepared: str | Path = VAL_CACHE, output: str | Path = VAL_RESULTS,
) -> dict:
    output = Path(output).expanduser().resolve()
    previous = output / "metrics.json"
    if output == TEST_RESULTS.resolve() or (
        previous.exists() and json.loads(previous.read_text(encoding="utf-8")).get("dataset") != VAL
    ):
        raise ValueError("Choose a separate validation results directory")
    data = load_validation(prepared)
    metrics, predictions, scores = evaluate_descriptors(data)
    write_results(output, metrics, predictions, scores, data.truth)
    return metrics
