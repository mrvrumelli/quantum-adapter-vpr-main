"""Exact CPU retrieval and query-level scoring for frozen CosPlace descriptors."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from .extractor import DIMENSION, validate_descriptors
from .sf_xl import GroundTruth

CUTOFFS = (1, 5, 10, 20)
DEPTH = max(CUTOFFS)
FAISS_THREADS = 1


@dataclass(frozen=True)
class Predictions:
    database_indices: np.ndarray
    squared_l2_distances: np.ndarray
    index_build_seconds: float
    search_seconds: float


def search_top20(database: torch.Tensor, queries: torch.Tensor) -> Predictions:
    """Search all database rows. Small databases return only available neighbors."""
    import faiss

    for matrix in (database, queries):
        if matrix.ndim != 2 or not len(matrix) or matrix.device.type != "cpu":
            raise ValueError("Expected a nonempty CPU descriptor matrix")
        validate_descriptors(matrix, len(matrix))
    db = database.contiguous().numpy()
    query = queries.contiguous().numpy()
    k = min(DEPTH, len(db))

    # Multithreaded FAISS can crash alongside PyTorch on Apple Silicon.
    # Limit only this search and restore the caller's OpenMP setting.
    previous_threads = faiss.omp_get_max_threads()
    try:
        faiss.omp_set_num_threads(FAISS_THREADS)
        start = perf_counter()
        index = faiss.IndexFlatL2(DIMENSION)
        index.add(db)
        built = perf_counter()
        distances, indices = index.search(query, k)
        finished = perf_counter()
    finally:
        faiss.omp_set_num_threads(previous_threads)

    if not np.isfinite(distances).all() or np.any(np.diff(distances, axis=1) < 0):
        raise ValueError("FAISS returned nonfinite or unordered distances")
    return Predictions(indices, distances, built - start, finished - built)


@dataclass(frozen=True)
class Scores:
    first_ranks: np.ndarray
    reciprocal_ranks: np.ndarray
    successes: dict[int, np.ndarray]
    without_positives: int

    def summary(self) -> dict:
        total = len(self.first_ranks)
        recall = {}
        for k, hits in self.successes.items():
            count = int(hits.sum())
            recall[str(k)] = {
                "recall_percent": 100 * count / total,
                "successful_queries": count,
                "failed_queries": total - count,
            }
        return {
            "recall_at_k": recall,
            "mrr_at_20": float(self.reciprocal_ranks.mean()),
            "queries_without_positives_count": self.without_positives,
            "theoretical_max_recall_percent": 100 * (total - self.without_positives) / total,
        }


def score_predictions(indices: np.ndarray, truth: GroundTruth) -> Scores:
    """Use one-based first-hit ranks, with zero for misses through rank 20."""
    nq, ndb = len(truth.query_paths), len(truth.database_paths)
    if indices.shape != (nq, min(DEPTH, ndb)) or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("Expected one integer top-k prediction row per query")
    if np.any(indices < 0) or np.any(indices >= ndb):
        raise ValueError("Prediction contains an out-of-range database index")

    ranks = np.zeros(nq, dtype=np.int64)
    for i, row in enumerate(indices):
        positives = set(truth.positives(i))
        for rank, prediction in enumerate(row, start=1):
            if prediction in positives:
                ranks[i] = rank
                break

    # Empty ground truth and misses both contribute zero to every mean.
    matched = ranks > 0
    reciprocal = np.divide(1.0, ranks, out=np.zeros(nq), where=matched)
    hits = {k: matched & (ranks <= k) for k in CUTOFFS}
    return Scores(ranks, reciprocal, hits, len(truth.queries_without_positives))
