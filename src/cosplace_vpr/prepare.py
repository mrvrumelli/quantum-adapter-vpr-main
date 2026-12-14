"""Prepare and verify the SF-XL Small Test V1 descriptor and ground truth files."""

import argparse
import json
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import sklearn

from .cache import DescriptorCache, extract_cached
from .extractor import sha256_file
from .sf_xl import DEFAULT_ROOT, RADIUS_M, GroundTruth, SmallTestV1

DATASET = "SF-XL Small Test V1"
DEFAULT_OUTPUT = Path("cache/sf_xl/small/test_v1")
ARCHIVES = ("database.npz", "queries_v1.npz", "ground_truth.npz")


def _summary(truth: GroundTruth) -> dict:
    missing = truth.queries_without_positives.tolist()
    return {
        "dataset": DATASET,
        "index_base": 0,
        "database_count": len(truth.database_paths),
        "query_count": len(truth.query_paths),
        "positive_distance_m": RADIUS_M,
        "positive_pairs": len(truth.indices),
        "queries_without_positives_count": len(missing),
        "queries_without_positives": missing,
    }


def prepare(
    root: str | Path = DEFAULT_ROOT,
    output: str | Path = DEFAULT_OUTPUT,
    *,
    device: str = "cpu",
    report: Callable[[str], None] = print,
) -> dict:
    """Prepare both splits with the standard descriptor cache and publish a manifest last."""
    root = Path(root).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    report(f"Scanning {DATASET} in {root}")
    dataset = SmallTestV1.load(root)
    report(f"Database {len(dataset.database.paths):,} | queries_v1 {len(dataset.queries_v1.paths):,}")
    truth = GroundTruth.build(dataset)
    summary = _summary(truth)
    report(
        f"{summary['positive_pairs']:,} positive pairs within {RADIUS_M:g} m | "
        f"queries without positives {summary['queries_without_positives_count']:,} (all retained)"
    )
    output.mkdir(parents=True, exist_ok=True)

    def extract_split(name: str, paths: tuple[str, ...], batch_size: int) -> DescriptorCache:
        def progress(phase: str, current: int, total: int) -> None:
            # Report once per 5% interval, including the last partial batch.
            if current * 20 // total != (current - 1) * 20 // total:
                report(f"{name} {phase} {current:,}/{total:,} ({current / total:.0%})")

        report(f"{name} on {device}, batch size {batch_size}")
        cache = extract_cached(
            paths, output / f"{name}.npz", device=device, batch_size=batch_size, progress=progress
        )
        report(f"{name}.npz ready {tuple(cache.descriptors.shape)}")
        return cache

    database = extract_split("database", dataset.database.paths, 16)
    queries = extract_split("queries_v1", dataset.queries_v1.paths, 1)
    truth.check_alignment(database, queries)

    # Each descriptor cache is already atomic. The manifest binds all three
    # files by digest so interrupted updates cannot silently mix runs.
    with TemporaryDirectory(dir=output) as temp:
        staged = Path(temp)
        truth.save(staged / "ground_truth.npz")
        (staged / "ground_truth.npz").replace(output / "ground_truth.npz")
        manifest = {
            "format_version": 1,
            **summary,
            "purpose": "Pipeline verification only. Full Test V1 is required for benchmark results.",
            "root": str(root),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "ordering": {
                "database": dataset.database.ordering,
                "queries_v1": dataset.queries_v1.ordering,
            },
            "scikit_learn": sklearn.__version__,
            "database": database.metadata,
            "queries_v1": queries.metadata,
            "sha256": {name: sha256_file(output / name) for name in ARCHIVES},
        }
        manifest_path = staged / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        manifest_path.replace(output / "manifest.json")
    report(f"Prepared {DATASET} in {output}")
    return manifest


def load_prepared(
    output: str | Path = DEFAULT_OUTPUT,
) -> tuple[DescriptorCache, DescriptorCache, GroundTruth]:
    """Verify a completed set offline, without opening images or loading the model."""
    output = Path(output).expanduser()
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format_version") != 1 or manifest.get("dataset") != DATASET:
        raise ValueError(f"Expected a {DATASET} manifest")
    for name in ARCHIVES:
        if sha256_file(output / name) != manifest.get("sha256", {}).get(name):
            raise ValueError(f"Manifest SHA-256 mismatch for {name}")
    database = DescriptorCache.load(output / "database.npz")
    queries = DescriptorCache.load(output / "queries_v1.npz")
    truth = GroundTruth.load(output / "ground_truth.npz")
    truth.check_alignment(database, queries)
    if (
        any(manifest.get(key) != value for key, value in _summary(truth).items())
        or manifest.get("database") != database.metadata
        or manifest.get("queries_v1") != queries.metadata
    ):
        raise ValueError("Manifest disagrees with the prepared dataset")
    return database, queries, truth


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Prepare SF-XL Small Test V1 for pipeline verification only."
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help=f"Test root ({DEFAULT_ROOT})")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help=f"Cache ({DEFAULT_OUTPUT})")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args(argv)
    try:
        prepare(args.root, args.output, device=args.device, report=lambda line: print(line, flush=True))
    except (OSError, RuntimeError, ValueError, KeyError, BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
