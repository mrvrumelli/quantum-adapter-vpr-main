"""Reproducible, annotated sheets of original train views and numeric Pair IDs."""

import base64
import csv
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from cosplace_vpr.train_val import TRAIN_CACHE
from scripts.positive_audit import load_pairs, save_json


def metadata(paths, folder):
    tags = Counter()
    seen = 0
    for path in paths:
        if path.is_file():
            with Image.open(path) as image:
                tags.update(image.getexif().keys())
            seen += 1
    save_json(folder / "image_metadata.json", dict(available=seen, total=len(paths),
                                                    exif_image_counts=tags))


def representatives(d, locations, seed=42):
    """Three sampled terciles within each band. Never select one location twice."""
    sim, dist = d["cosine"], d["distance"]
    delta = d["best_cosine"][:, None] - sim
    q02, q10, q45, q55, q90, q98 = np.quantile(sim, [.02, .10, .45, .55, .90, .98])
    lo, hi = np.quantile(delta[delta > 0], [.1, .9])
    strata = [
        ("high", (sim >= q90) & (sim <= q98), sim),
        ("middle", (sim >= q45) & (sim <= q55), sim),
        ("low", (sim >= q02) & (sim <= q10), sim),
        ("near", (dist <= np.quantile(dist, .1)) & (sim <= q10), sim),
        ("ambiguous", (delta >= lo) & (delta <= hi), delta),
    ]
    used = set()
    rng = np.random.default_rng(seed)
    for name, mask, key in strata:
        choices = np.flatnonzero(mask)
        order = choices[np.argsort(key.ravel()[choices], kind="stable")]
        for band, ids in enumerate(np.array_split(order, 3), 1):
            for i in rng.permutation(ids):
                a, j = np.unravel_index(i, sim.shape)
                if locations[a] not in used:
                    used.add(locations[a])
                    yield name, band, int(a), int(j)
                    break
            else:
                raise ValueError(f"No unused location in {name}")


def examples(root):
    folder = root / "audit"
    d = load_pairs(root)
    with np.load(TRAIN_CACHE / "descriptors.npz") as archive:
        paths = [Path(p) for p in archive["paths"]]
        hashes = archive["image_sha256"]
    with np.load(TRAIN_CACHE / "coordinates.npz") as archive:
        xy = archive["utms"]
    import gzip
    with gzip.open(folder / "anchors.csv.gz", "rt") as f:
        locations = [int(r["location"]) for r in csv.DictReader(f)]
    rows = []
    for group, band, a, j in representatives(d, locations):
        p, n = int(d["positive"][a, j]), int(d["best_negative"][a])
        rows.append(dict(group=group, band=band, anchor=a, positive=p, distance_m=d["distance"][a, j],
                         cosine=d["cosine"][a, j], negative=n, negative_m=np.linalg.norm(xy[a]-xy[n]),
                         negative_cosine=d["best_cosine"][a], negative_rank=d["neg_rank"][a, j],
                         anchor_file=paths[a].name, positive_file=paths[p].name, negative_file=paths[n].name))
    with (folder / "examples.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for group, title in (("high", "High cosine"), ("middle", "Middle cosine"), ("low", "Low cosine"),
                         ("near", "Close in space, low cosine"), ("ambiguous", "Negative outranks positive")):
        subset = [r for r in rows if r["group"] == group]
        # Render the original JPEG bytes in an SVG grid. No interpolation of subject content.
        svg = ['<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
               'width="1010" height="1160" viewBox="0 0 1010 1160" role="img">',
               f'<title>Small Train · {title}</title><rect width="1010" height="1160" fill="#f3f6fa"/>',
               '<g font-family="Helvetica,Arial,sans-serif" fill="#192d45">',
               f'<text x="24" y="40" font-weight="bold" font-size="26">{title}</text>',
               '<text x="24" y="66" font-size="15">SF-XL Small Train   /   Zero-based row IDs   /   '
               'Right column shows the most similar valid negative for context.</text>']
        for j, r in enumerate(subset):
            y = 81 + j*359
            for k, role in enumerate(("anchor", "positive", "negative")):
                x = 24 + k*328
                path = paths[r[role]]
                if not path.is_file():
                    continue
                raw = path.read_bytes()
                if hashlib.sha256(raw).hexdigest() != hashes[r[role]]:
                    raise ValueError(f"Image changed at {path}")
                source = base64.b64encode(raw).decode("ascii")
                color = ("#1c3555", "#08634f", "#9d470f")[k]
                label = f"{role.title()} {r[role]}"
                if k:
                    key = "distance_m" if k == 1 else "negative_m"
                    score = "cosine" if k == 1 else "negative_cosine"
                    label += f'   ·   {r[key]:.2f} m   ·   cos {r[score]:.3f}'
                else:
                    label += f'   ·   {path.name.split("@")[13]}'
                svg.append(f'<image x="{x}" y="{y}" width="306" height="306" '
                           f'xlink:href="data:image/jpeg;base64,{source}"/>')
                svg.append(f'<text x="{x}" y="{y+329}" font-size="14" font-weight="bold" '
                           f'fill="{color}">{label}</text>')
        if len(svg) > 5:
            with (folder / f"{group}.svg").open("x") as f:
                f.write("\n".join(svg + ["</g></svg>"]) + "\n")
