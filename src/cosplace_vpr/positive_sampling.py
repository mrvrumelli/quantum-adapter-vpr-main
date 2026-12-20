"""Change only the positive in a frozen M08-A triplet schedule."""

import hashlib

import numpy as np
from scipy.stats import rankdata
import torch
from torch.utils.data import Dataset


def probabilities(policy, distances, similarities):
    """One row per anchor. Average tied ranks, including co-located views."""
    if policy not in ("A", "B", "C") or distances.shape != similarities.shape:
        raise ValueError("Invalid policy or positive table")
    values = distances if policy == "B" else -similarities
    n = values.shape[1]
    if not n or not np.isfinite(values).all():
        raise ValueError("Expected finite candidates")
    if n == 1 or policy == "A":
        return np.full(values.shape, 1 / n)
    ranks = rankdata(values, axis=1, method="average")
    return (1 + ((n+1)/2 - ranks)/(n-1)) / n


def validate_candidates(geo, candidates):
    if (candidates.ndim != 2 or len(candidates) != len(geo.utms)
            or not np.all(geo.positive_counts == candidates.shape[1])
            or not np.array_equal(candidates.ravel(), geo.positives.indices)
            or (np.diff(candidates, axis=1) <= 0).any()
            or (candidates == np.arange(len(candidates))[:, None]).any()):
        raise ValueError("Expected original sorted unique non-self positives")


def slots(ids, candidates):
    a, p, _ = ids.T
    mask = candidates[a] == p[:, None]
    if not (mask.sum(1) == 1).all():
        raise ValueError("Missing or repeated geographic positive")
    return mask.argmax(1)


def resample(original, candidates, weights, seed, epoch):
    """Maximal coupling with A. Keep shared mass and redistribute only the excess."""
    if (weights.shape != candidates.shape or not (weights > 0).all()
            or not np.allclose(weights.sum(1), 1, rtol=0, atol=1e-12)):
        raise ValueError("Expected positive normalized probabilities")
    out = original.copy()
    a = out[:, 0]
    old = slots(original, candidates)
    n = weights.shape[1]
    rng = np.random.default_rng([seed, epoch, 0x50414952])
    keep, draw = rng.random((2, len(a)))
    change = keep >= n * weights[a, old]
    rows = a[change]
    excess = np.maximum(weights[rows] - 1/n, 0).cumsum(1)
    if len(rows):
        excess /= excess[:, -1:]
        new = (excess <= draw[change, None]).sum(1)
        out[change, 1] = candidates[rows, new]
    return out


def fingerprints(ids):
    def digest(x):
        return hashlib.sha256(x.astype("<i8", copy=False).tobytes()).hexdigest()
    return dict(anchor_order_sha256=digest(ids[:, 0]), positive_order_sha256=digest(ids[:, 1]),
                negative_order_sha256=digest(ids[:, 2]), triplets_sha256=digest(ids))


class ScheduledTriplets(Dataset):
    """Map the trainer's seeded shuffle back to the recorded rows for one epoch."""

    def __init__(self, dataset, ids, epoch):
        self.descriptors = dataset.descriptors
        self.seed, self.epoch = dataset.seed, epoch
        geo = dataset.geography
        a, p, n = ids.T
        if ((ids < 0).any() or (ids >= len(geo.utms)).any()
                or not np.array_equal(np.sort(a), geo.eligible)):
            raise ValueError("Invalid training roster or index")
        near = np.hypot(*(geo.utms[a] - geo.utms[p]).T)
        far = np.hypot(*(geo.utms[a] - geo.utms[n]).T)
        if ((a == p).any() or (near > geo.positive_radius).any()
                or (far < geo.negative_min_distance).any()):
            raise ValueError("Invalid geographic triplet")
        self.rows = torch.from_numpy(ids[np.argsort(a)])

    def set_epoch(self, epoch):
        if self.epoch != epoch:
            raise ValueError("Schedule epoch mismatch")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, item):
        ids = self.rows[item]
        a, p, n = ids.tolist()
        return dict(indices=ids, anchor=self.descriptors[a], positive=self.descriptors[p],
                    negative=self.descriptors[n])


def frozen_dots(x, a, b):
    """Match the original float32 pool reduction in bounded chunks."""
    return np.concatenate([(x[i] * x[j]).sum(1).numpy()
                           for i, j in zip(torch.from_numpy(a.copy()).split(2048),
                                           torch.from_numpy(b.copy()).split(2048), strict=True)])


def difficulty(pos, neg, margin):
    """Pool criterion after the scalar threshold is cast to the scores' dtype."""
    lower = (pos.astype(np.float64) - margin).astype(neg.dtype)
    return np.where(neg >= pos, "hard", np.where(neg <= lower, "easy", "semi"))
