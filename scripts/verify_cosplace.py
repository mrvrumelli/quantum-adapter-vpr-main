"""M05. Run from the repository root with python -m scripts.verify_cosplace."""

import json
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from cosplace_vpr.extractor import sha256_file
from cosplace_vpr.prepare import ARCHIVES, DATASET, DEFAULT_OUTPUT as CACHE, load_prepared
from cosplace_vpr.sf_xl import DEFAULT_ROOT
from scripts import _official

BASELINE = Path("results/sf_xl/small/test_v1/baseline")
OUTPUT = BASELINE.parent / "verification"
KS = (1, 5, 10, 20)
COMPATIBILITY = [
    "Only temporary copies are edited. The inference parser accepts mps.",
    "Load CUDA checkpoint storage on CPU, freeze all parameters and move to the cache device.",
    "Set num_workers=0 to avoid process spawning. Use one FAISS OpenMP thread as in M04 "
    "to avoid the Apple Silicon OpenMP conflict.",
    "Replace tqdm display with batch counters. Skip the unused visualization import "
    "(cv2 and skimage) with num_preds_to_save=0.",
    "Keep the upstream np.in1d call. It is deprecated but present in NumPy 2.2.6.",
    "Save arrays before descriptor deletion and before converting hit counts to percentages. "
    "The upstream FAISS and Recall operations are unchanged.",
]
LIMITATIONS = [
    "Both runs use the same pinned cosplace_network.py, checkpoint and inference device. "
    "Exact descriptor equality therefore verifies data loading, preprocessing, ordering, "
    "ground truth, FAISS search and Recall scoring, not cross-device numerical stability.",
    "Ground truth in both runs comes from scikit-learn radius_neighbors with the same pinned version.",
    "Small Test V1 uses a smaller database than Full Test V1. These numbers are not comparable "
    "with the published Full Test V1 results.",
]


def snapshot():
    """Fingerprint every M03 and M04 artifact, including the per-query CSV."""
    files = [CACHE / name for name in (*ARCHIVES, "manifest.json")]
    files += [BASELINE / name for name in ("metrics.json", "predictions.npz", "per_query.csv")]
    return {path.name: sha256_file(path) for path in files}


def preflight():
    """Establish provenance before the independent worker sees any image."""
    hashes = snapshot()
    baseline = json.loads((BASELINE / "metrics.json").read_text())
    db, queries, _ = load_prepared()
    device = db.metadata["settings"]["device"]
    if baseline["prepared_manifest_sha256"] != hashes["manifest.json"]:
        raise ValueError("M04 used a different prepared manifest")
    if (
        baseline["dataset"] != DATASET or baseline["positive_distance_m"] != 25
        or baseline["model"]["revision"] != _official.REVISION
        or baseline["model"]["checkpoint_sha256"] != _official.SHA256
        or baseline["settings"]["index"] != "faiss.IndexFlatL2"
        or baseline["settings"]["faiss_omp_threads"] != 1
        or baseline["settings"]["returned_k"] != 20
    ):
        raise ValueError("M04 does not match the requested Small Test V1 protocol")
    for cache, batch_size in ((db, 16), (queries, 1)):
        settings = cache.metadata["settings"]
        if (
            settings["device"] != device or settings["batch_size"] != batch_size
            or settings["backbone"] != "ResNet18" or settings["dimension"] != 512
            or settings["preprocessing"]["resize"] is not None
            or settings["preprocessing"]["crop"] is not None
            or any(settings[key] != value for key, value in baseline["model"].items())
        ):
            raise ValueError("M04 model or extraction conditions disagree with the cache")
        for path, digest in zip(cache.paths, cache.image_sha256, strict=True):
            if sha256_file(Path(path)) != digest:
                raise ValueError(f"Image changed since feature extraction: {path}")
    return device, hashes


def numeric_comparison(baseline, official):
    if baseline.shape != official.shape or baseline.dtype != official.dtype:
        raise ValueError("Incompatible official and M04 array shapes or dtypes")
    return {
        "shape": list(baseline.shape),
        "different_rows": int(np.count_nonzero(np.any(baseline != official, axis=1))),
        "max_absolute_difference": float(np.max(np.abs(baseline - official))),
    }


def compare(work, hashes):
    """Read the actual upstream counters and scores. No local Recall computation."""
    if snapshot() != hashes:
        raise ValueError("M04 files changed during the official evaluation")
    baseline = json.loads((BASELINE / "metrics.json").read_text())
    db, queries, truth = load_prepared()
    descriptors = np.load(work / "descriptors.npy", mmap_mode="r", allow_pickle=False)
    with (
        np.load(work / "official.npz", allow_pickle=False) as official,
        np.load(work / "search.npz", allow_pickle=False) as search,
        np.load(BASELINE / "predictions.npz", allow_pickle=False) as saved,
    ):
        ndb, nq = len(official["database_paths"]), len(official["query_paths"])
        if tuple(official["cutoffs"]) != KS:
            raise ValueError("Unexpected upstream Recall cutoffs")
        pred, expected = search["indices"], saved["database_indices"]
        if pred.shape != expected.shape or pred.shape != (nq, 20):
            raise ValueError("Expected 20 predictions for each query")
        rows = {}
        for k, count, percent in zip(KS, search["counts"], official["recalls"], strict=True):
            ours = baseline["recall_at_k"][str(k)]
            rows[str(k)] = {
                "m04_percent": ours["recall_percent"],
                "official_percent": float(percent),
                "difference_pp": round(float(percent) - ours["recall_percent"], 12),
                "m04_successes": ours["successful_queries"],
                "official_successes": int(count),
                "different_prediction_rows": int(np.any(pred[:, :k] != expected[:, :k], axis=1).sum()),
            }
        counts = {
            "database_count": ndb, "query_count": nq, "positive_pairs": len(official["indices"]),
            "queries_without_positives_count": int(np.sum(np.diff(official["indptr"]) == 0)),
        }
        device = official["device"].item()
        recalls_str = official["recalls_str"].item()
        checks = {
            "counts": all(value == baseline[key] for key, value in counts.items()),
            "device": device == db.metadata["settings"]["device"],
            "database_order": tuple(official["database_paths"]) == db.paths,
            "query_order": tuple(official["query_paths"]) == queries.paths,
            "query_indices": np.array_equal(saved["query_indices"], np.arange(nq)),
            "positive_offsets": np.array_equal(official["indptr"], truth.indptr),
            "positive_indices": np.array_equal(official["indices"], truth.indices),
            "ordered_predictions": np.array_equal(pred, expected),
            "recall_and_counts": all(
                row["difference_pp"] == 0 and row["m04_successes"] == row["official_successes"]
                for row in rows.values()
            ),
        }
        arrays = {
            "database_descriptors": numeric_comparison(db.descriptors.numpy(), descriptors[:ndb]),
            "query_descriptors": numeric_comparison(queries.descriptors.numpy(), descriptors[ndb:]),
            "squared_l2_distances": numeric_comparison(saved["squared_l2_distances"], search["distances"]),
        }
    differences = [key for key, matched in checks.items() if not matched]
    differences += [key for key, data in arrays.items() if data["different_rows"]]
    return {
        "verification_type": "end-to-end",
        "status": "needs_review" if differences else "verified",
        "discrepancies": differences,
        "discrepancy_explanation": (
            "Investigate the listed checks before accepting the baseline." if differences else
            "None. Descriptors, distances and ordered predictions are bitwise identical, "
            "so distance ties and floating-point effects cannot change Recall."
        ),
        "dataset": DATASET,
        "dataset_root": DEFAULT_ROOT.as_posix(),
        "official_source": {
            "repository": "https://github.com/gmberton/CosPlace",
            "revision": _official.REVISION,
            "entrypoint": "eval.py",
            "scoring": "test.py",
            "verified_git_blobs": _official.BLOBS,
        },
        "official_evaluator_output": recalls_str,
        "official_counts": counts,
        "m04_counts": {key: baseline[key] for key in counts},
        "recall_at_k": rows,
        "difference_definition": "Official minus M04 in percentage points",
        "m04_only_truncated_mrr_at_20": baseline["mrr_at_20"],
        "checks": checks,
        "array_comparisons": arrays,
        "model": baseline["model"],
        "image_sha256_checked": len(db.paths) + len(queries.paths),
        "input_sha256": hashes,
        "settings": {
            "inference_device": device, "frozen": True, "evaluation_mode": True,
            "preprocessing": "Official TestDataset at native resolution",
            "database_batch_size": 16, "query_batch_size": 1, "num_workers": 0,
            "positive_distance_m": 25, "denominator": "All queries including empty positive sets",
            "index": "FAISS CPU IndexFlatL2", "top_k": 20, "faiss_omp_threads": 1,
        },
        "software": {
            "python": platform.python_version(), "platform": platform.platform(),
            **{name: version(name) for name in
               ("torch", "torchvision", "numpy", "faiss-cpu", "scikit-learn", "Pillow")},
        },
        "compatibility": COMPATIBILITY,
        "limitations": LIMITATIONS,
    }


def publish(report):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    target = OUTPUT / "comparison.json"
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{DATASET} | End-to-end | {report['status']}")
    print(f"Official eval.py: {report['official_evaluator_output']}")
    print("Metric          M04    Official    Difference (pp)")
    for k, row in report["recall_at_k"].items():
        print(f"Recall@{k:<3} {row['m04_percent']:>7.1f}% {row['official_percent']:>10.1f}%"
              f" {row['difference_pp']:>16.2f}")
    print(f"Saved {target}")
    if report["discrepancies"]:
        raise SystemExit(f"Review differences in {report['discrepancies']}")


def main():
    device, hashes = preflight()
    with TemporaryDirectory(prefix="cosplace-m05-") as directory:
        work = Path(directory)
        subprocess.run(
            [sys.executable, "-u", str(Path(_official.__file__).resolve()),
             str(Path(torch.hub.get_dir()).resolve()), str(DEFAULT_ROOT.resolve()), device],
            cwd=work, check=True,
        )
        publish(compare(work, hashes))


if __name__ == "__main__":
    main()
