"""Frozen training-only candidate pools and reproducible M07 triplet sampling."""

import hashlib
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader

from .triplets import GeographicIndex, TripletDataset


def cosine_terms(anchor, positive, negative, margin: float):
    """Return vector-valued hinge losses and the two cosine similarities for unit rows."""
    pos = (anchor * positive).sum(dim=-1)
    neg = (anchor * negative).sum(dim=-1)
    return torch.relu(neg - pos + margin), pos, neg


def cosine_triplet_loss(anchor, positive, negative, margin: float = 0.2):
    return cosine_terms(anchor, positive, negative, margin)[0].mean()


@dataclass
class FrozenPool:
    """Top-k frozen inner products, before filtering out geographically forbidden rows."""

    indices: np.ndarray
    similarities: np.ndarray
    margin: float
    available: int = 0
    candidates: int = 0
    draws: int = 0

    @classmethod
    def build(cls, dataset: TripletDataset, k: int, margin: float) -> "FrozenPool":
        import faiss

        if k <= 0 or margin <= 0:
            raise ValueError("Pool size and margin must be positive")
        vectors = dataset.descriptors.contiguous()
        values = vectors.numpy()
        positions = dataset.geography.utms
        k = min(k, len(values))
        indices = np.empty((len(values), k), dtype=np.int64)
        scores = np.empty((len(values), k), dtype=np.float32)
        previous = faiss.omp_get_max_threads()
        try:
            faiss.omp_set_num_threads(1)
            index = faiss.IndexFlatIP(values.shape[1])
            index.add(values)
            # Bound the search workspace and avoid an all-pairs similarity matrix.
            for start in range(0, len(values), 512):
                rows = slice(start, start + 512)
                _, ids = index.search(values[rows], k)
                indices[rows] = ids
        finally:
            faiss.omp_set_num_threads(previous)
        # Recompute selected pair scores using exactly the float32 loss reduction.
        for start in range(0, len(values), max(1, 16384 // k)):
            rows = slice(start, start + max(1, 16384 // k))
            ids = indices[rows]
            dots = (vectors[rows, None, :] * vectors[torch.from_numpy(ids)]).sum(dim=2).numpy()
            delta = positions[ids] - positions[rows, None, :]
            allowed = np.hypot(delta[..., 0], delta[..., 1]) >= dataset.geography.negative_min_distance
            scores[rows] = np.where(allowed, dots, -np.inf)
        return cls(indices, scores, margin)

    def reset_counts(self) -> None:
        self.available = self.candidates = self.draws = 0

    def __call__(self, anchor: int, positive: int, geo: GeographicIndex,
                 descriptors: torch.Tensor, rng: np.random.Generator) -> int:
        pos = (descriptors[anchor] * descriptors[positive]).sum().item()
        scores = self.similarities[anchor]
        choices = np.flatnonzero((scores > pos - self.margin) & (scores < pos))
        self.draws += 1
        self.candidates += len(choices)
        if len(choices):
            self.available += 1
            return int(self.indices[anchor, rng.choice(choices)])
        # Exactly the M07 uniform draw, with the RNG still positioned after the positive.
        return geo.negative_at(anchor, int(rng.integers(geo.negative_counts[anchor])))

    def stats(self) -> dict:
        return {
            "pool_size": self.indices.shape[1],
            "available": self.available,
            "availability_ratio": self.available / self.draws,
            "mean_candidates": self.candidates / self.draws,
            "fallback_count": self.draws - self.available,
            "fallback_ratio": 1 - self.available / self.draws,
        }


def epoch_loader(dataset: TripletDataset, selector: FrozenPool | None, epoch: int,
                 batch_size: int) -> DataLoader:
    """Give each epoch its own permutation, independently of model initialization."""
    if not len(dataset):
        raise ValueError("No eligible training anchors")
    dataset.set_epoch(epoch)
    dataset.negative_selector = selector
    if selector is not None:
        selector.reset_counts()
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False,
                      num_workers=0, generator=torch.Generator().manual_seed(dataset.seed + epoch))


def update_fingerprint(digest, indices: torch.Tensor) -> None:
    digest.update(indices.numpy().astype("<i8", copy=False).tobytes())


def distribution(dataset: TripletDataset, selector: FrozenPool | None,
                 margin: float, batch_size: int) -> dict:
    """Profile the exact epoch-one draws in the frozen space, including order."""
    totals = np.zeros(5, dtype=np.float64)
    triplets, pairs = hashlib.sha256(), hashlib.sha256()
    for batch in epoch_loader(dataset, selector, 1, batch_size):
        update_fingerprint(triplets, batch["indices"])
        update_fingerprint(pairs, batch["indices"][:, :2])
        loss, pos, neg = cosine_terms(batch["anchor"], batch["positive"], batch["negative"], margin)
        totals += [loss.double().sum().item(), pos.double().sum().item(), neg.double().sum().item(),
                   (loss > 0).sum().item(), (neg >= pos).sum().item()]
    loss, pos, neg, active, hard = (totals / len(dataset)).tolist()
    return {
        "n": len(dataset), "triplets_sha256": triplets.hexdigest(),
        "anchor_positive_sha256": pairs.hexdigest(),
        "mean_loss": loss, "positive_similarity": pos, "negative_similarity": neg,
        "active_ratio": active, "easy_ratio": 1 - active,
        "semi_hard_ratio": active - hard, "hard_ratio": hard,
        **(selector.stats() if selector is not None else {}),
    }


def compare_sampling(dataset: TripletDataset, pool: FrozenPool, batch_size: int) -> dict:
    result = {name: distribution(dataset, selector, pool.margin, batch_size)
              for name, selector in (("random", None), ("semi-hard", pool))}
    if result["random"]["anchor_positive_sha256"] != result["semi-hard"]["anchor_positive_sha256"]:
        raise RuntimeError("The sampling strategies did not use the same ordered anchor/positive pairs")
    return result
