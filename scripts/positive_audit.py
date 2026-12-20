"""Audit the entire directed M07 positive graph using memory-bounded exact ranks."""

import argparse
import csv
import gzip
import io
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr
import torch

from cosplace_vpr.extractor import sha256_file
from cosplace_vpr.training import TrainConfig
from cosplace_vpr.triplets import TripletDataset
from scripts.mlp_study import check_protocol

ROOT = Path("results/sf_xl/small/positive_sampling_study")
Q = np.array([0., .01, .05, .1, .25, .5, .75, .9, .95, .99, 1.])


def csv_file(path, fields, rows):
    """Fixed gzip timestamp keeps the row exports reproducible."""
    with path.open("xb") as raw:
        stream = gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=5)
        with io.TextIOWrapper(stream, newline="") as text:
            writer = csv.writer(text, lineterminator="\n")
            writer.writerow(fields)
            writer.writerows(rows)


def save_json(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def ranks(values, descending=False):
    """One-based ranks. Ties follow candidate column order (ascending image ID)."""
    return np.argsort(np.argsort(-values if descending else values, axis=1, kind="stable"),
                      axis=1) + 1


def pair_metrics(data, block=128):
    geo = data.geography
    if not np.all(geo.positive_counts == 9) or len(geo.eligible) != len(data.descriptors):
        raise ValueError(f"Unexpected roster {geo.summary()}")
    ids = geo.positives.indices.reshape(-1, 9)
    if (ids == np.arange(len(ids))[:, None]).any() or (np.diff(ids, axis=1) <= 0).any():
        raise ValueError("Nonunique or self positive")
    x = data.descriptors.numpy().astype(np.float64)
    unit = x / np.linalg.norm(x, axis=1, keepdims=True)
    dist = np.linalg.norm(geo.utms[ids] - geo.utms[:, None], axis=2)
    if dist.max() > geo.positive_radius:
        raise ValueError("Positive outside radius")
    cosine, l2 = np.empty_like(dist), np.empty_like(dist)
    neg_rank = np.empty(ids.shape, dtype=np.int32)
    best = np.empty(len(ids), dtype=np.int32)
    best_score = np.empty(len(ids))
    start = perf_counter()
    for lo in range(0, len(ids), block):
        sl = slice(lo, min(lo+block, len(ids)))
        a = np.arange(lo, sl.stop)
        scores = (torch.from_numpy(unit[sl]) @ torch.from_numpy(unit.T)).numpy()
        if not np.isfinite(scores).all() or np.max(np.abs(scores)) > 1+1e-10:
            raise FloatingPointError("Invalid pair cosine")
        local = np.arange(len(a))
        cosine[sl] = scores[local[:, None], ids[sl]]
        l2[sl] = np.linalg.norm(x[sl, None] - x[ids[sl]], axis=2)
        # Excluded holds exactly the rows strictly inside 50 m, including self.
        for j, i in enumerate(a):
            scores[j, geo.excluded[i]] = -np.inf
        best[sl] = scores.argmax(1)
        best_score[sl] = scores[local, best[sl]]
        for k in range(ids.shape[1]):
            neg_rank[sl, k] = 1 + np.count_nonzero(scores > cosine[sl, k:k+1], axis=1)
        del scores
        if lo % (block*80) == 0:
            print(sl.stop, "anchors ranked", round(perf_counter()-start, 2), "s", flush=True)
    if (np.linalg.norm(geo.utms - geo.utms[best], axis=1) < geo.negative_min_distance).any():
        raise ValueError("Invalid strongest negative")
    return dict(positive=ids, distance=dist, cosine=cosine, l2=l2, neg_rank=neg_rank,
                best_negative=best, best_cosine=best_score, rank=ranks(cosine, True),
                geo_rank=ranks(dist))


def prepare(root):
    torch.set_num_threads(4)
    archive = check_protocol(TrainConfig())
    folder = root / "audit"
    folder.mkdir(exist_ok=False, parents=True)
    data = TripletDataset()
    print(data.geography.summary(), data.descriptors.shape, flush=True)
    start = perf_counter()
    pairs = pair_metrics(data)
    np.savez(folder / "pairs.npz", **pairs)
    save_json(folder / "search.json", dict(
        train_sha256=archive["cache_sha256"]["train"], geometry=data.geography.summary(),
        shape=list(data.descriptors.shape), block_size=128, seconds=perf_counter()-start,
        peak_process_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
        (2**20 if sys.platform=="darwin" else 1024), pairs_sha256=sha256_file(folder / "pairs.npz")))


def load_pairs(root):
    folder = root / "audit"
    meta = json.loads((folder / "search.json").read_text())
    path = folder / "pairs.npz"
    if sha256_file(path) != meta["pairs_sha256"]:
        raise ValueError("Positive audit changed")
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def quantiles(x):
    return {f"p{round(q*100)}": float(v) for q, v in zip(Q, np.quantile(x, Q), strict=True)}


def summarize(root):
    folder = root / "audit"
    d = load_pairs(root)
    data = TripletDataset()
    geo = data.geography
    ids, sim, dist = d["positive"], d["cosine"], d["distance"]
    a = np.arange(len(ids))
    graph = csr_matrix((np.ones(ids.size), ids.ravel(), geo.positives.indptr), shape=(len(a), len(a)))
    count, cluster = connected_components(graph, directed=False)
    sizes = np.bincount(cluster)
    fields = [s.split("@") for s in data.image_ids]
    months = np.array([int(f[13]) for f in fields])
    if not ((months % 100 >= 1) & (months % 100 <= 12)).all():
        raise ValueError("Unexpected capture field")
    month_index = 12 * (months // 100) + months % 100
    gap = abs(month_index[ids] - month_index[:, None])
    nearest = dist.argmin(1)
    visual = sim.argmax(1)
    best = d["best_negative"]
    best_dist = np.linalg.norm(geo.utms - geo.utms[best], axis=1)
    beaten = d["neg_rank"] > 1
    tail = {}
    for q in (.01, .05, .1):
        cutoff = float(np.quantile(sim, q))
        mask = sim <= cutoff
        counts = np.bincount(cluster, weights=mask.sum(1), minlength=count)
        tail[str(q)] = dict(cutoff=cutoff, pairs=int(mask.sum()), anchors=int(mask.any(1).sum()),
                            locations=int((counts > 0).sum()),
                            top_decile_share=float(np.sort(counts)[-int(np.ceil(count/10)):].sum()/counts.sum()),
                            beaten_share=float(beaten[mask].mean()))
    low = sim <= tail["0.05"]["cutoff"]
    location_rows = np.bincount(cluster, weights=low.sum(1))
    stats = dict(cosine=quantiles(sim), distance_m=quantiles(dist), l2=quantiles(d["l2"]),
                 negative_rank=quantiles(d["neg_rank"]), gap_months=quantiles(gap),
                 spearman_distance=float(spearmanr(dist.ravel(), sim.ravel()).statistic),
                 spearman_month_gap=float(spearmanr(gap.ravel(), sim.ravel()).statistic),
                 mean_cosine=float(sim.mean()), zero_distance_pairs=int((dist == 0).sum()),
                 components=count, component_sizes=[int(sizes.min()), int(sizes.max())],
                 distinct_panoramas=len({f[7] for f in fields}), headings=sorted({f[9] for f in fields}),
                 months=[int(months.min()), int(months.max())], tails=tail,
                 beaten_pairs=int(beaten.sum()), beaten_anchors=int(beaten.any(1).sum()),
                 nearest_ties=int(((dist == dist.min(1, keepdims=True)).sum(1)>1).sum()),
                 nearest_also_best=int((dist[a, visual] == dist.min(1)).sum()),
                 nearest_cosine=float(sim[a, nearest].mean()), best_cosine=float(sim.max(1).mean()),
                 nearest_distance=float(dist.min(1).mean()), best_distance=float(dist[a, visual].mean()),
                 nearest_gap=quantiles(sim.max(1)-sim[a, nearest]),
                 per_anchor={name: quantiles(x) for name, x in
                             (("minimum", sim.min(1)), ("median", np.median(sim, axis=1)),
                              ("maximum", sim.max(1)), ("sd", sim.std(1)))})
    save_json(folder / "distribution.json", stats)
    csv_file(folder / "anchors.csv.gz",
             ["anchor", "location", "easting", "northing", "month", "min", "median", "max", "sd",
              "nearest", "nearest_cosine", "best_positive", "best_positive_m", "best_negative",
              "negative_cosine", "negative_m", "beaten_positives", "low_positives"],
             zip(a, cluster, *geo.utms.T, months, sim.min(1), np.median(sim, axis=1), sim.max(1),
                 sim.std(1), ids[a, nearest], sim[a, nearest], ids[a, visual], dist[a, visual],
                 best, d["best_cosine"], best_dist, beaten.sum(1), low.sum(1), strict=True))
    csv_file(folder / "pairs.csv.gz",
             ["anchor", "positive", "distance_m", "cosine", "descriptor_l2", "cosine_rank",
              "distance_rank", "rank_vs_negatives", "month_gap"],
             zip(a.repeat(9), ids.ravel(), dist.ravel(), sim.ravel(), d["l2"].ravel(), d["rank"].ravel(),
                 d["geo_rank"].ravel(), d["neg_rank"].ravel(), gap.ravel(), strict=True))
    with (folder / "locations.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["location", "images", "mean_easting", "mean_northing", "bottom_5pct_pairs"])
        writer.writerows(zip(range(count), sizes, *(np.bincount(cluster, weights=col)/sizes
                                                  for col in geo.utms.T), location_rows.astype(int)))
    with (folder / "strata.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["variable", "bin", "minimum", "maximum", "pairs", "p10_cosine", "median_cosine",
                         "p90_cosine", "mean_cosine", "negative_beats_fraction", "bottom_5pct_fraction"])
        for name, x in (("distance_m", dist), ("month_gap", gap), ("cosine", sim)):
            groups = np.searchsorted(np.quantile(x, np.arange(1, 10)/10), x)
            for i in np.unique(groups):
                ix = groups == i
                writer.writerow([name, i+1, x[ix].min(), x[ix].max(), ix.sum(),
                                 *np.quantile(sim[ix], [.1,.5,.9]), sim[ix].mean(), beaten[ix].mean(),
                                 low[ix].mean()])
    print("Audited", ids.size, "directed pairs across", count, "geographic components", flush=True)


def plot(root):
    """Show dispersion as well as the association with geographic distance."""
    folder = root / "audit"
    with (folder / "strata.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["variable"] == "distance_m"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1020" height="510" viewBox="0 0 1020 510">',
           '<rect width="1020" height="510" fill="#fafbfc"/>',
           '<g font-family="Helvetica,Arial,sans-serif" fill="#192d45" font-size="14">',
           '<text x="32" y="46" font-size="26" font-weight="bold">Frozen similarity by geographic distance</text>',
           '<text x="32" y="73">536,850 directed Small Train pairs grouped by distance decile. Ties stay together.</text>']
    for left, fields, limit, title in (
            (76, ("p10_cosine", "median_cosine", "p90_cosine"), 1, "Cosine    /    median and 10th–90th percentiles"),
            (571, ("negative_beats_fraction",), .20, "Pairs outranked by a valid negative")):
        svg.append(f'<text x="{left}" y="118" font-size="16" font-weight="bold">{title}</text>')
        for i in range(6):
            y = 410 - i * 53
            label = f"{limit*i/5:.0%}" if limit < 1 else f"{i/5:.1f}"
            svg.append(f'<path d="M{left} {y}h388" stroke="#d4dee8"/>'
                       f'<text x="{left-10}" y="{y+5}" text-anchor="end">{label}</text>')
        for j, r in enumerate(rows):
            x = left + 18 + j*39
            svg.append(f'<text x="{x}" y="435" text-anchor="middle">{float(r["maximum"]):.1f}</text>')
        svg.append(f'<text x="{left+194}" y="477" text-anchor="middle">Distance bin upper limit (m)</text>')
        points = [[(left+18+j*39, 410-265*float(r[k])/limit) for j,r in enumerate(rows)] for k in fields]
        if len(points) == 3:
            band = " ".join(f"{x},{y}" for x,y in points[0]+points[2][::-1])
            svg.append(f'<polygon points="{band}" fill="#b9e6da"/>')
        line = points[len(points)//2]
        path = " ".join(f"{x},{y}" for x,y in line)
        color = "#006c60" if limit == 1 else "#ad4b21"
        svg.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="3"/>')
        svg.extend(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>' for x,y in line)
    with (folder / "distance.svg").open("x") as f:
        f.write("\n".join(svg + ["</g></svg>"]) + "\n")


def main():
    from cosplace_vpr.train_val import TRAIN_CACHE
    from scripts.positive_examples import examples, metadata

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    root = parser.parse_args().root
    prepare(root)
    summarize(root)
    plot(root)
    with np.load(TRAIN_CACHE / "descriptors.npz") as archive:
        metadata([Path(p) for p in archive["paths"]], root/"audit")
    examples(root)


if __name__ == "__main__":
    main()
