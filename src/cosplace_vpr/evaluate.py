"""Evaluate the original CosPlace baseline using only the prepared Small Test V1 files."""

import argparse
import csv
import json
import platform
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
import torch

from . import extractor
from .cache import DescriptorCache
from .prepare import DATASET, DEFAULT_OUTPUT as DEFAULT_PREPARED, load_prepared
from .retrieval import (
    CUTOFFS, DEPTH, FAISS_THREADS, Predictions, Scores, score_predictions, search_top20,
)
from .sf_xl import RADIUS_M, GroundTruth

DEFAULT_OUTPUT = Path("results/sf_xl/small/test_v1/baseline")
PAPER = (
    "https://openaccess.thecvf.com/content/CVPR2022/papers/"
    "Berton_Rethinking_Visual_Geo-Localization_for_Large-Scale_Applications_CVPR_2022_paper.pdf#page=7"
)


def _validate_model(database: DescriptorCache, queries: DescriptorCache) -> dict:
    identity = {
        "repository": extractor.REPOSITORY,
        "revision": extractor.REVISION,
        "entrypoint": extractor.ENTRYPOINT,
        "backbone": extractor.BACKBONE,
        "dimension": extractor.DIMENSION,
        "checkpoint_url": extractor.CHECKPOINT_URL,
        "checkpoint_sha256": extractor.CHECKPOINT_SHA256,
    }
    for split, cache in (("database", database), ("queries_v1", queries)):
        settings = cache.metadata["settings"]
        for key, expected in identity.items():
            if settings.get(key) != expected:
                raise ValueError(f"{split} has an unexpected CosPlace {key}")
    return identity


def _write_results(
    output: Path, metrics: dict, predictions: Predictions, scores: Scores, truth: GroundTruth
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        staged = Path(temp)
        np.savez(
            staged / "predictions.npz",
            query_indices=np.arange(len(truth.query_paths), dtype=np.int64),
            database_indices=predictions.database_indices,
            squared_l2_distances=predictions.squared_l2_distances,
            allow_pickle=False,
        )
        with (staged / "per_query.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow([
                "query_index", "query_path", "positive_count", "top1_database_index",
                "top1_database_path", "first_correct_rank_at_20",
                *(f"success_at_{k}" for k in CUTOFFS), "reciprocal_rank_at_20",
            ])
            for i, path in enumerate(truth.query_paths):
                top1 = predictions.database_indices[i, 0]
                writer.writerow([
                    i, path, len(truth.positives(i)), top1, truth.database_paths[top1],
                    int(scores.first_ranks[i]) or "",
                    *(int(scores.successes[k][i]) for k in CUTOFFS), scores.reciprocal_ranks[i],
                ])
        (staged / "metrics.json").write_text(
            json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        for name in ("predictions.npz", "per_query.csv", "metrics.json"):
            (staged / name).replace(output / name)


def evaluate_baseline(
    prepared: str | Path = DEFAULT_PREPARED, output: str | Path = DEFAULT_OUTPUT
) -> dict:
    """Validate cache integrity and alignment, then evaluate every query on CPU."""
    prepared = Path(prepared).expanduser()
    manifest_path = prepared / "manifest.json"
    manifest_hash = extractor.sha256_file(manifest_path)
    database, queries, truth = load_prepared(prepared)
    if extractor.sha256_file(manifest_path) != manifest_hash:
        raise ValueError("The prepared manifest changed during loading")
    model = _validate_model(database, queries)
    predictions = search_top20(database.descriptors, queries.descriptors)
    scores = score_predictions(predictions.database_indices, truth)
    metrics = {
        "dataset": DATASET,
        "prepared_manifest_sha256": manifest_hash,
        "model": model,
        "database_count": len(database.paths),
        "query_count": len(queries.paths),
        "positive_distance_m": RADIUS_M,
        "positive_pairs": len(truth.indices),
        **scores.summary(),
        "retrieval_time_seconds": predictions.index_build_seconds + predictions.search_seconds,
        "index_build_seconds": predictions.index_build_seconds,
        "search_seconds": predictions.search_seconds,
        "settings": {
            "index": "faiss.IndexFlatL2",
            "device": "cpu",
            "faiss_omp_threads": FAISS_THREADS,
            "distance": "squared L2, ascending",
            "exact": True,
            "dtype": "float32",
            "l2_normalized": True,
            "requested_k": DEPTH,
            "returned_k": predictions.database_indices.shape[1],
            "recall_cutoffs": list(CUTOFFS),
            "denominator": "All queries, including those without positives",
            "mrr_at_20": "Truncated mean reciprocal rank. Zero for no positive in the top 20.",
            "index_base": 0,
            "rank_base": 1,
        },
        "software": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": str(torch.__version__),
            "faiss-cpu": version("faiss-cpu"),
        },
        "literature_reference_only": {
            "dataset": "SF-XL Full Test V1",
            "source": "CosPlace, CVPR 2022, Table 4",
            "url": PAPER,
            "dimension": 512,
            "recall_percent": {"1": 64.7, "5": 73.3, "10": 76.6},
        },
    }
    _write_results(Path(output).expanduser(), metrics, predictions, scores, truth)
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate frozen CosPlace on SF-XL Small Test V1.")
    parser.add_argument("--prepared", "--prepared-cache", type=Path, default=DEFAULT_PREPARED,
                        help=f"Prepared cache directory ({DEFAULT_PREPARED})")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help=f"Result directory ({DEFAULT_OUTPUT})")
    args = parser.parse_args(argv)
    try:
        metrics = evaluate_baseline(args.prepared, args.output)
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, BadZipFile) as exc:
        parser.error(str(exc))

    print(f"{DATASET} | CosPlace ResNet18-512 | FAISS CPU IndexFlatL2")
    print(f"Database {metrics['database_count']:,} | Queries {metrics['query_count']:,} | "
          f"Without positives {metrics['queries_without_positives_count']:,}\n")
    print(f"{'Metric':<12}{'Recall':>9}{'Successful':>13}{'Failed':>9}")
    for k, row in metrics["recall_at_k"].items():
        print(f"{'Recall@' + k:<12}{row['recall_percent']:>8.2f}%"
              f"{row['successful_queries']:>13,}{row['failed_queries']:>9,}")
    print(f"\nMRR@20 (truncated mean reciprocal rank)  {metrics['mrr_at_20']:.6f}")
    print(f"Theoretical maximum recall  {metrics['theoretical_max_recall_percent']:.2f}%")
    print(f"Retrieval (index build + search)  {metrics['retrieval_time_seconds']:.6f} s")
    print(f"Results saved in {args.output}")


if __name__ == "__main__":
    main()
