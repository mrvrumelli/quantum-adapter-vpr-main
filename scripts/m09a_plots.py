"""Render Test V1 plots using only the measured M09-A tables."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from scripts.m08a_plots import Chart, COLORS, NAMES, PANELS, WIDTH, INK

SERIES = dict(zip(NAMES, COLORS.values(), strict=True))
SEEDS = list(COLORS)


def positions(chart, panel, labels):
    xs = [PANELS[panel] + (i+.5)*WIDTH/len(labels) for i in range(len(labels))]
    for x, label in zip(xs, labels):
        chart.text(x, 395, label, 14)
    return xs


def band(chart, x, y, color, value, low, high):
    chart.line(x, y(low), x, y(high), color, 2)
    for bound in (low, high):
        chart.line(x-9, y(bound), x+9, y(bound), color, 2)
    chart.dot(x, y(value), color, f"{value:.6f} [{low:.6f}, {high:.6f}]")


def factor(j):
    return (j-1)*15


def render(root):
    def records(stem):
        with (root / f"{stem}.csv").open() as stream:
            return list(csv.DictReader(stream))

    out = root / "plots"
    out.mkdir(exist_ok=True)
    stats = json.loads((root / "aggregate_metrics.json").read_text())
    reference = stats["frozen"]
    models = stats["architectures"]
    names = [name.title() for name in NAMES]
    samples = records("per_seed_results")
    limits = {r["architecture"]: r for r in records("bootstrap_intervals") if r["seed"] == "three_seed_mean"}
    chart = Chart("Small Test V1   /   First matches",
                  "Dots show Recall@1. Dashed lines mark frozen performance. Middle and right intervals measure different sources of variation.", False)
    first = chart.axes(0, "Recall@1 (%)", (67.5, 68.5), 2, "Training seed", reference["recall_1"])
    second = chart.axes(1, "Mean Recall@1 (%)", (67.5, 68.5), 2, "± one sample SD across seeds", reference["recall_1"])
    third = chart.axes(2, "Mean change (pp)", (-.5, 1.1), 1, "Paired 95% query bootstrap", 0)
    seeds, middle, right = [positions(chart, i, v) for i, v in enumerate([SEEDS, names, names])]
    for i, (b, color) in enumerate(SERIES.items()):
        for r in samples:
            if r["architecture"] == b:
                chart.dot(seeds[SEEDS.index(int(r["seed"]))]+factor(i), first(float(r["recall_1"])),
                          color, f"{b}, {r['seed']}, {r['recall_1']}%")
        score, interval = models[b]["recall_1"], limits[b]
        m, d = score["mean"], score["std_ddof_1"]
        band(chart, middle[i], second, color, m, m-d, m+d)
        chart.text(middle[i], second(m+d)-12, f"{m:.3f}", 13, color)
        band(chart, right[i], third, color, float(interval["delta_recall_1_pp"]),
             float(interval["query_recall_1_pp_low"]), float(interval["query_recall_1_pp_high"]))
    chart.save(out / "first_matches.svg")

    chart = Chart("Retrieval by rank",
                  "Left, frozen values in gray and adapter means. Center, changes from frozen Recall. Right, MRR@20 by seed with its frozen reference.", False)
    left = chart.axes(0, "Mean Recall@K (%)", (60, 100), 0, "Rank cutoff K")
    center = chart.axes(1, "Mean Recall@K change (pp)", (-.6, .6), 1, "Rank cutoff K", 0)
    right = chart.axes(2, "MRR@20", (.722, .727), 5, "Training seed", reference["mrr_20"])
    ks = (1, 5, 10, 20)
    lx, cx, rx = positions(chart, 0, ks), positions(chart, 1, ks), positions(chart, 2, SEEDS)
    for j, k in enumerate(ks):
        name = f"recall_{k}"
        chart.dot(lx[j]-21, left(reference[name]), INK, "Frozen")
        chart.text(lx[j], left(reference[name])-15, f"{reference[name]:.1f}", 13)
        for i, (b, c) in enumerate(SERIES.items()):
            v = models[b][name]["mean"]
            change = v - reference[name]
            chart.dot(lx[j]-7+14*i, left(v), c, f"{b} {v:.3f}%")
            chart.line(cx[j]+factor(i), center(0), cx[j]+factor(i), center(change), c, 2)
            chart.dot(cx[j]+factor(i), center(change), c, f"{b} {change:+.3f} pp")
    for r in samples:
        b = r["architecture"]
        chart.dot(rx[SEEDS.index(int(r["seed"]))]+factor(NAMES.index(b)), right(float(r["mrr_20"])),
                  SERIES[b], f"{b} {r['mrr_20']}")
    chart.save(out / "rank_cutoffs.svg")

    chart = Chart("Where validation gains transferred",
                  "Left and center, one point per checkpoint against each split’s frozen score. Right, means with the entire Test V1 database.", False)
    transfers = records("validation_test_comparison")
    for i, (k, label, span, top, digits) in enumerate([
        ("recall_1_pp", "Recall@1 (pp)", (-.1, .7), .18, 2),
        ("mrr_20", "MRR@20", (-.0015, .0035), .0016, 5)]):
        y = chart.axes(i, "Test change in "+label, span, digits, "Validation change in "+label, 0)
        for j in range(5):
            chart.text(PANELS[i]+WIDTH*j/4, 395, f"{top*j/4:.{3 if i==0 else 4}f}", 13)
        for r in transfers:
            b = r["architecture"]
            x = PANELS[i]+WIDTH*float(r["validation_delta_"+k])/top
            chart.dot(x, y(float(r["test_delta_"+k])), SERIES[b], b+" "+r["seed"])
    y = chart.axes(2, "Mean Recall@1 change (pp)", (-.6, .6), 1, "Distance to nearest train image", 0)
    xs = positions(chart, 2, ["≤ 25 m", "> 25 m"])
    for x, group in zip(xs, ("near", "far")):
        for i, (b, c) in enumerate(SERIES.items()):
            gain = stats["geographic_architectures"][group][b]["delta_recall_1_pp"]["mean"]
            chart.line(x+factor(i), y(0), x+factor(i), y(gain), c, 2)
            chart.dot(x+factor(i), y(gain), c, f"{b} {gain:+.3f} pp")
    chart.save(out / "transfer.svg")

    chart = Chart("Query changes at rank 1",
                  "Each pair shows corrected queries above zero and broken queries below zero, relative to the same 1,000 frozen outcomes.", False)
    for i, (b, c) in enumerate(SERIES.items()):
        y = chart.axes(i, b.title(), (-14, 14), 0, "Training seed", 0)
        xs = positions(chart, i, SEEDS)
        for r in records("query_level_analysis"):
            if r["architecture"] != b:
                continue
            x = xs[SEEDS.index(int(r["seed"]))]
            for value in (int(r["corrected"]), -int(r["broken"])):
                chart.line(x, y(0), x, y(value), c if value>0 else "#8494A8", 23)
                chart.text(x, y(value)+(-9 if value>0 else 19), f"{value:+d}", 14, INK)
    chart.save(out / "query_changes.svg")

    chart = Chart("Parameter count and inference cost",
                  "CPU float32, four PyTorch threads and one FAISS thread. Timings cover one full database and query pass per checkpoint.", False)
    y = chart.axes(0, "Mean Recall@1 (%)", (67.5, 68.5), 2, "Trainable parameters · log scale", reference["recall_1"])
    t = chart.axes(1, "Adapter transform (ms)", (0, 100), 0, "Training seed")
    total = chart.axes(2, "Full evaluation (ms)", (0, 200), 0, "Dashed line is frozen evaluation",
                       1000*float(records("inference_timing")[0]["evaluation_seconds"]))
    times = positions(chart, 1, SEEDS)
    full = positions(chart, 2, SEEDS)
    for i, (b, c) in enumerate(SERIES.items()):
        for r in samples:
            if r["architecture"] != b:
                continue
            j = SEEDS.index(int(r["seed"]))
            chart.dot(times[j]+factor(i), t(float(r["transform_seconds"])*1000), c, b)
            chart.dot(full[j]+factor(i), total(float(r["evaluation_seconds"])*1000), c, b)
        n = next(int(r["parameters"]) for r in samples if r["architecture"]==b)
        x = PANELS[0]+WIDTH*(math.log10(n)-2.65)/3.2
        v = models[b]["recall_1"]["mean"]
        chart.dot(x, y(v), c, b)
        chart.text(x, y(v)-15, b.title(), 14, c, weight=600)
        chart.text(x, 395, f"{n:,}", 13)
    chart.save(out / "cost.svg")

    chart = Chart("Descriptor stability",
                  "Means across seeds on the Test V1 database and queries. Rank change is relative to each collection’s own frozen descriptors.", False)
    diag = [r for r in records("descriptor_diagnostics") if r["split"] == "test_v1"]
    for i, (field, title, span, decimals, ref) in enumerate([
            ("effective_rank", "Effective rank change", (-10, 2), 0, 0),
            ("original_adapted_cosine", "Original–adapted cosine", (.984, 1.004), 3, 1),
            ("scaled_residual_norm", "Mean scaled correction", (0, .20), 2, 0)]):
        y = chart.axes(i, title, span, decimals, "Descriptor collection", ref)
        xs = positions(chart, i, ["Database", "Queries"])
        for x, split in zip(xs, ("database", "queries")):
            group = [r for r in diag if r["collection"] == split]
            frozen = next(float(r[field]) for r in group if r["architecture"] == "frozen")
            for j, (b, c) in enumerate(SERIES.items()):
                v = mean(float(r[field]) for r in group if r["architecture"] == b)
                if i == 0:
                    v -= frozen
                chart.dot(x+factor(j), y(v), c, f"{b} {v:.5f}")
    chart.save(out / "stability.svg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/sf_xl/small/classical/m09a"))
    render(parser.parse_args().output)
