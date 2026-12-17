"""Audit raw SF-XL splits independently of descriptor preparation and sampling."""

import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from .sf_xl import DEFAULT_ROOT, RADIUS_M, ImageSplit


def _inspect(path: str) -> tuple[str, str]:
    content = Path(path).read_bytes()
    with Image.open(BytesIO(content)) as image:
        if image.format != "JPEG":
            raise ValueError(f"Expected a JPEG at {path}")
        return hashlib.sha256(content).hexdigest(), f"{image.width}x{image.height}"


def _same_pixels(a: str, b: str) -> bool:
    with Image.open(a) as first, Image.open(b) as second:
        return first.size == second.size and np.array_equal(
            np.asarray(first.convert("RGB")), np.asarray(second.convert("RGB"))
        )


@dataclass
class _Inventory:
    images: ImageSplit
    by_id: dict[str, str]
    hashes: set[str]
    panoramas: set[str]
    tree: cKDTree


def audit_splits(root: str | Path = DEFAULT_ROOT.parent) -> dict:
    """Compare paths, IDs and bytes separately from spatial proximity, without model access."""
    root = Path(root).expanduser().resolve()
    inventories = {}
    splits = {}
    duplicate = False
    repeated_id = False
    for name in ("train", "val/database", "val/queries", "test/database", "test/queries_v1"):
        split = ImageSplit.discover(root / name)
        with ThreadPoolExecutor(max_workers=8) as pool:
            hashes, sizes = zip(*pool.map(_inspect, split.paths))
        ids = split.image_ids
        panoramas = {fields[7] for record in ids if len(fields := record.split("@")) > 7}
        inventory = _Inventory(split, dict(zip(ids, split.paths, strict=True)), set(hashes),
                               panoramas, cKDTree(split.utms))
        inventories[name] = inventory
        splits[name] = {
            "images": len(ids),
            "ordering": split.ordering,
            "resolutions": dict(sorted(Counter(sizes).items())),
            "duplicate_ids": len(ids) - len(inventory.by_id),
            "duplicate_sha256": len(ids) - len(inventory.hashes),
            "distinct_coordinates": len(np.unique(split.utms, axis=0)),
        }
        duplicate |= len(ids) != len(inventory.hashes)
        repeated_id |= len(ids) != len(inventory.by_id)

    comparisons = []
    for left, right in combinations(inventories, 2):
        a, b = inventories[left], inventories[right]
        paths = set(a.images.paths).intersection(b.images.paths)
        hashes = a.hashes & b.hashes
        ids = sorted(a.by_id.keys() & b.by_id.keys())
        identical = sum(_same_pixels(a.by_id[key], b.by_id[key]) for key in ids)
        near_a = b.tree.query(a.images.utms)[0]
        near_b = a.tree.query(b.images.utms)[0]
        comparisons.append({
            "left": left, "right": right,
            "shared_paths": len(paths), "shared_sha256": len(hashes),
            "shared_ids": len(ids), "shared_id_examples": ids[:3],
            "matching_rgb_among_shared_ids": identical,
            "shared_panorama_ids": len(a.panoramas & b.panoramas),
            "minimum_distance_m": float(near_a.min()),
            "left_within_radius": int((near_a <= RADIUS_M).sum()),
            "right_within_radius": int((near_b <= RADIUS_M).sum()),
        })
        duplicate |= bool(paths or hashes or identical)
        repeated_id |= bool(ids)
    return {
        "dataset": "SF-XL Small", "radius_m": RADIUS_M,
        "identifier": "SF-XL basename", "exact_duplicates": duplicate,
        "repeated_identifiers": repeated_id, "splits": splits, "comparisons": comparisons,
    }
