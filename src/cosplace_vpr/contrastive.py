"""Geographically supervised contrastive groups over frozen M07 training rows."""

import math

import numpy as np
import torch

from .extractor import DIMENSION
from .mining import epoch_loader
from .sf_xl import RADIUS_M
from .triplets import NEGATIVE_MIN_M


def geographic_masks(ids, utms):
    """Classify each candidate relative to its own anchor, counting each row ID once.

    Column zero contains anchors. The returned masks cover the remaining columns.
    A repeated row across different groups is classified independently.
    """
    if ids.ndim != 2 or ids.shape[1] < 3 or ids.dtype != torch.long or not len(ids):
        raise ValueError("Expected int64 rows [anchor, candidates...]")
    coords = torch.as_tensor(utms, dtype=torch.float64, device=ids.device)
    if coords.ndim != 2 or coords.shape[1] != 2 or ids.min() < 0 or ids.max() >= len(coords):
        raise ValueError("Invalid geographic index")
    xy = coords[ids]
    if not torch.isfinite(xy).all():
        raise ValueError("Nonfinite coordinates")
    delta = xy[:, 1:] - xy[:, :1]
    d = torch.hypot(*delta.unbind(-1))
    # Includes the anchor column so even repeated self IDs are excluded.
    first = ~(ids[:, :, None] == ids[:, None, :]).tril(-1).any(-1)[:, 1:]
    return first & (d <= RADIUS_M), first & (d >= NEGATIVE_MIN_M)


def contrastive_terms(z, positives, negatives, temperature):
    """Per-anchor SupCon (Khosla et al., Eq. 2) and positive/negative mean cosines.

    z is [groups, 1 + candidates, 512]. Only explicit positive and negative
    masks enter the denominator. The positive average is outside the logarithm.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    if (z.ndim != 3 or z.shape[-1] != DIMENSION or not len(z) or not z.is_floating_point()
            or any(m.dtype != torch.bool or m.shape != z[:, 1:, 0].shape
                   for m in (positives, negatives))):
        raise ValueError("Expected grouped 512-D descriptors and two matching boolean masks")
    p, n = positives.sum(1), negatives.sum(1)
    if (positives & negatives).any() or (p == 0).any() or (n == 0).any():
        raise ValueError("Need disjoint nonempty positive and negative sets per anchor")
    norms = z.norm(dim=-1, keepdim=True)
    if not torch.isfinite(norms).all() or (norms == 0).any():
        raise FloatingPointError("Invalid descriptor norm")
    unit = z / norms
    similarity = (unit[:, :1] * unit[:, 1:]).sum(-1)
    # Only the small group logits use float64. Shift before scaling for cold temperatures.
    valid = positives | negatives
    scores = similarity.double().masked_fill(~valid, -torch.inf)
    logits = (scores - scores.amax(1, keepdim=True)) / temperature
    log_probs = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    losses = -log_probs.masked_fill(~positives, 0).sum(1) / p
    if not torch.isfinite(losses).all():
        raise FloatingPointError("Nonfinite contrastive loss")
    return losses, (similarity * positives).sum(1) / p, (similarity * negatives).sum(1) / n


def multi_positive_loss(z, ids, utms, temperature):
    """Mean loss for a batch of grouped descriptors and their training row IDs."""
    return contrastive_terms(z, *geographic_masks(ids, utms), temperature)[0].mean()


def grouped_indices(data, pool, epoch, batch_size, positive_count=4, negative_count=4):
    """Extend exact M08-A triples without advancing their RNGs. Use duplicate padding
    only after exhausting a class. Geographic masks give padding zero weight.
    """
    if min(positive_count, negative_count) < 1:
        raise ValueError("Group counts must be positive")
    triples = torch.cat([b["indices"] for b in epoch_loader(data, pool, epoch, batch_size)])
    a, first_p, first_n = triples.numpy().T.copy()
    geo = data.geography
    if not np.array_equal(np.sort(a), geo.eligible):
        raise ValueError("Missing or repeated anchor")
    # Independent random streams keep the first draws and nested prefixes paired.
    prng, nrng = [np.random.default_rng([data.seed, epoch, tag]) for tag in (1, 2)]
    positives = np.tile(first_p[:, None], (1, positive_count))
    negatives = np.tile(first_n[:, None], (1, negative_count))
    extra_mined = 0
    for start in range(0, len(a), 512):
        sl = slice(start, start + 512)
        rows = a[sl]
        idx = np.arange(len(rows))
        counts = geo.positive_counts[rows]
        if positive_count > 1:
            offset = np.arange(counts.max())
            valid = offset < counts[:, None]
            loc = geo.positives.indptr[rows, None] + np.where(valid, offset, 0)
            choices = geo.positives.indices[loc]
            valid &= choices != first_p[sl, None]
            for j in range(1, positive_count):
                take = np.where(valid, prng.random(valid.shape), -1).argmax(1)
                positives[sl, j] = np.where(counts > j, choices[idx, take], first_p[sl])
                valid[idx, take] = False
        if negative_count == 1:
            continue
        scores, candidates = pool.similarities[rows], pool.indices[rows]
        sim = (data.descriptors[rows] * data.descriptors[first_p[sl]]).sum(1).numpy()[:, None]
        # Same strict M08-A interval relative to the FIRST positive, no hard arm.
        available = (scores < sim) & (scores > (sim.astype(float) - pool.margin).astype(scores.dtype))
        available &= candidates != first_n[sl, None]
        for j in range(1, negative_count):
            take = np.where(available, nrng.random(available.shape), -1).argmax(1)
            mined = available[idx, take]
            extra_mined += int(mined.sum())
            negatives[sl, j] = np.where(mined, candidates[idx, take], first_n[sl])
            available[idx, take] = False
            # Uniform sampling without replacement from the geographic complement.
            remaining = idx[~mined & (geo.negative_counts[rows] > j)]
            while remaining.size:
                draws = nrng.integers(len(geo.utms), size=len(remaining))
                delta = geo.utms[draws] - geo.utms[rows[remaining]]
                ok = np.hypot(*delta.T) >= geo.negative_min_distance
                ok &= ~(negatives[sl][remaining, :j] == draws[:, None]).any(1)
                negatives[sl][remaining[ok], j] = draws[ok]
                remaining = remaining[~ok]
    groups = torch.from_numpy(np.column_stack((a, positives, negatives)))
    validate_groups(groups, geo, positive_count)
    return groups, extra_mined


def validate_groups(groups, geo, positive_count):
    """Independently verify every requested slot, including any repeated padding."""
    a, p, n = groups[:, 0], groups[:, 1:1+positive_count], groups[:, 1+positive_count:]
    if not n.size(1) or not p.size(1) or groups.min() < 0 or groups.max() >= len(geo.utms):
        raise ValueError("Invalid group indices")
    for ids, is_positive in ((p, True), (n, False)):
        delta = geo.utms[ids.numpy()] - geo.utms[a.numpy(), None]
        d = np.hypot(delta[..., 0], delta[..., 1])
        valid = d <= RADIUS_M if is_positive else d >= NEGATIVE_MIN_M
        if not valid.all() or (a[:, None] == ids).any():
            raise ValueError("Invalid geographic group")
