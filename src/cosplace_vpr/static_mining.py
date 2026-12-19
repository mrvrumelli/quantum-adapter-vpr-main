"""Opt-in frozen negative sampling policies for the M07 TripletDataset."""

from dataclasses import dataclass

import numpy as np

from .mining import FrozenPool


def candidate_masks(scores, positive, margin):
    """Use the float32 hinge boundary. FrozenPool marks forbidden rows as -inf."""
    valid = np.isfinite(scores)
    hard = valid & (scores >= positive)
    semi = valid & ~hard & ((scores - positive + margin) > 0)
    return valid, semi, hard


@dataclass(kw_only=True)
class MixedPool(FrozenPool):
    """Uniform within each available active class, with an optional random arm.

    hard_fraction is conditional on both classes being available. Interior
    fractions allow the only available class. Endpoints disable one class.
    The random arm is counted separately from forced geographic fallback.
    """

    hard_fraction: float = 0.25
    random_fraction: float = 0.0
    random_draws: int = 0
    hard_draws: int = 0

    def __post_init__(self):
        if not (0 <= self.hard_fraction <= 1 and 0 <= self.random_fraction <= 1):
            raise ValueError("Sampling fractions must be in [0, 1]")

    def reset_counts(self):
        super().reset_counts()
        self.random_draws = self.hard_draws = 0

    def __call__(self, anchor, positive, geo, descriptors, rng):
        pos = (descriptors[anchor] * descriptors[positive]).sum().item()
        _, semi, hard = candidate_masks(self.similarities[anchor], pos, self.margin)
        s = np.flatnonzero(semi) if self.hard_fraction < 1 else ()
        h = np.flatnonzero(hard) if self.hard_fraction > 0 else ()
        self.draws += 1
        self.candidates += len(s) + len(h)
        if len(h) or len(s):
            self.available += 1
            if self.random_fraction and rng.random() < self.random_fraction:
                self.random_draws += 1
            else:
                use_hard = bool(len(h)) and (not len(s) or rng.random() < self.hard_fraction)
                self.hard_draws += int(use_hard)
                choice = rng.choice(h if use_hard else s)
                return int(self.indices[anchor, choice])
        # An empty active set consumes no extra RNG draws after sampling the positive.
        return geo.negative_at(anchor, int(rng.integers(geo.negative_counts[anchor])))

    def stats(self):
        return {**super().stats(), "controlled_random_count": self.random_draws,
                "controlled_random_ratio": self.random_draws / self.draws,
                "mined_hard_count": self.hard_draws,
                "mined_semi_count": self.available - self.random_draws - self.hard_draws}


def policy(pool, strategy, *, hard_fraction=0.25, random_fraction=0.0):
    """Reuse the original arrays without mutating their scores or counters."""
    args = (pool.indices, pool.similarities, pool.margin)
    if strategy == "semi-hard":
        return FrozenPool(*args)
    if strategy == "mixed":
        return MixedPool(*args, hard_fraction=hard_fraction, random_fraction=random_fraction)
    raise ValueError(f"Unknown strategy {strategy}")
