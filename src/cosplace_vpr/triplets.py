"""Reproducible, training-only triplets from cached SF-XL descriptors."""

from collections.abc import Callable
from dataclasses import dataclass
from operator import index
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.data import Dataset

from .sf_xl import RADIUS_M
from .train_val import TRAIN_CACHE, load_train

NEGATIVE_MIN_M = 50.0


@dataclass(frozen=True)
class Neighbors:
    indptr: np.ndarray
    indices: np.ndarray

    @classmethod
    def from_rows(cls, rows: list[np.ndarray]) -> "Neighbors":
        offsets = np.cumsum([0, *map(len, rows)], dtype=np.int64)
        return cls(offsets, np.concatenate(rows).astype(np.int64, copy=False))

    def __getitem__(self, row: int) -> np.ndarray:
        if not 0 <= row < len(self.indptr) - 1:
            raise IndexError(row)
        return self.indices[self.indptr[row]:self.indptr[row + 1]]


class GeographicIndex:
    """Store positives and nearby exclusions. Distant candidates stay implicit."""

    def __init__(
        self, utms: np.ndarray, positive_radius: float = RADIUS_M,
        negative_min_distance: float = NEGATIVE_MIN_M,
    ) -> None:
        if not 0 <= positive_radius < negative_min_distance < np.inf:
            raise ValueError("Expected finite 0 <= positive radius < negative minimum distance")
        self.utms = np.asarray(utms, dtype=np.float64)
        if (self.utms.ndim != 2 or self.utms.shape[1] != 2 or len(self.utms) == 0
                or not np.isfinite(self.utms).all()):
            raise ValueError("Expected nonempty finite UTM coordinate pairs")
        self.positive_radius = positive_radius
        self.negative_min_distance = negative_min_distance
        tree = cKDTree(self.utms)
        positive_rows, excluded_rows = [], []
        # Limit the query workspace. Recheck distances explicitly at both boundaries.
        for start in range(0, len(self.utms), 1024):
            rows = tree.query_ball_point(
                self.utms[start:start + 1024], np.nextafter(negative_min_distance, np.inf),
                return_sorted=True,
            )
            for anchor, row in enumerate(rows, start):
                ids = np.asarray(row, dtype=np.int64)
                dx, dy = (self.utms[ids] - self.utms[anchor]).T
                distance = np.hypot(dx, dy)
                positive_rows.append(ids[(ids != anchor) & (distance <= positive_radius)])
                excluded_rows.append(ids[distance < negative_min_distance])
        self.positives = Neighbors.from_rows(positive_rows)
        self.excluded = Neighbors.from_rows(excluded_rows)
        self.positive_counts = np.diff(self.positives.indptr)
        self.negative_counts = len(self.utms) - np.diff(self.excluded.indptr)
        self.eligible = np.flatnonzero((self.positive_counts > 0) & (self.negative_counts > 0))

    def negative_at(self, anchor: int, rank: int) -> int:
        """Map a zero-based rank in the complement to its actual descriptor row."""
        excluded = self.excluded[anchor]
        if not 0 <= rank < self.negative_counts[anchor]:
            raise IndexError(rank)
        # Each excluded row shifts the remaining allowed indices by one.
        shift = np.searchsorted(excluded - np.arange(len(excluded)), rank, side="right")
        return int(rank + shift)

    def validate(self, anchor: int, positive: int, negative: int) -> tuple[float, float]:
        if any(i < 0 or i >= len(self.utms) for i in (anchor, positive, negative)):
            raise ValueError("Triplet index outside the training split")
        dx, dy = (self.utms[[positive, negative]] - self.utms[anchor]).T
        near, far = np.hypot(dx, dy)
        if anchor == positive or near > self.positive_radius or far < self.negative_min_distance:
            raise ValueError("Invalid geographic triplet")
        return float(near), float(far)

    def summary(self) -> dict:
        return {
            "training_images": len(self.utms),
            "positive_radius_m": self.positive_radius,
            "negative_min_distance_m": self.negative_min_distance,
            "eligible_anchors": len(self.eligible),
            "without_positives": int(np.count_nonzero(self.positive_counts == 0)),
            "without_negatives": int(np.count_nonzero(self.negative_counts == 0)),
            "directed_positive_pairs": int(self.positive_counts.sum()),
            "directed_negative_pairs": int(self.negative_counts.sum()),
            "positives_min_max": [int(self.positive_counts.min()), int(self.positive_counts.max())],
            "negatives_min_max": [int(self.negative_counts.min()), int(self.negative_counts.max())],
        }


# A future miner can select one train row using the anchor, positive, geography
# and cached descriptors. Every returned index passes the same distance checks.
NegativeSelector = Callable[[int, int, GeographicIndex, torch.Tensor, np.random.Generator], int]


class TripletDataset(Dataset):
    """One deterministic draw per eligible anchor, independent of DataLoader order."""

    def __init__(
        self, cache_dir: str | Path = TRAIN_CACHE, *, positive_radius: float = RADIUS_M,
        negative_min_distance: float = NEGATIVE_MIN_M, seed: int = 0,
        return_distances: bool = False, negative_selector: NegativeSelector | None = None,
    ) -> None:
        self.seed = index(seed)
        if self.seed < 0:
            raise ValueError("seed must be nonnegative")
        train = load_train(cache_dir)
        self.descriptors = train.cache.descriptors
        self.image_ids = train.image_ids
        self.geography = GeographicIndex(train.utms, positive_radius, negative_min_distance)
        self.return_distances = return_distances
        self.negative_selector = negative_selector
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        if index(epoch) < 0:
            raise ValueError("epoch must be nonnegative")
        self.epoch = index(epoch)

    def __len__(self) -> int:
        return len(self.geography.eligible)

    def __getitem__(self, item: int) -> dict:
        if not 0 <= item < len(self):
            raise IndexError(item)
        geo = self.geography
        anchor = int(geo.eligible[item])
        rng = np.random.default_rng([self.seed, self.epoch, anchor])
        positive = int(rng.choice(geo.positives[anchor]))
        if self.negative_selector is None:
            negative = geo.negative_at(anchor, int(rng.integers(geo.negative_counts[anchor])))
        else:
            negative = index(self.negative_selector(anchor, positive, geo, self.descriptors, rng))
        near, far = geo.validate(anchor, positive, negative)
        sample = {
            "anchor": self.descriptors[anchor],
            "positive": self.descriptors[positive],
            "negative": self.descriptors[negative],
            "indices": torch.tensor([anchor, positive, negative], dtype=torch.long),
        }
        if self.return_distances:
            sample["distances_m"] = torch.tensor([near, far], dtype=torch.float64)
        return sample
