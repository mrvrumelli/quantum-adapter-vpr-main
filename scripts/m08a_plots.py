"""Render ten M08-A plots from the audited tables with no plotting dependency."""

import argparse
import csv
import json
import math
from html import escape
from pathlib import Path
from xml.etree import ElementTree

NAMES = ("global", "large", "small")
COLORS = {42: "#2855B6", 123: "#C34D19", 456: "#007769"}
INK, MUTED, GRID = "#162A46", "#465F7B", "#D7E1EB"
PANELS = (97, 488, 879)
WIDTH = 304
TOP, BOTTOM = 140, 370


class Chart:
    def __init__(self, title, caption, by_seed=True):
        self.items = [
            '<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="450" '
            'viewBox="0 0 1240 450" role="img" aria-labelledby="title caption">',
            f'<title id="title">{escape(title)}</title><desc id="caption">{escape(caption)}</desc>',
            '<rect width="1240" height="450" fill="#FCFDFE"/>',
            '<g font-family="Inter, Helvetica, Arial, sans-serif">',
        ]
        self.text(37, 45, title, 26, INK, "start", 700)
        self.text(37, 77, caption, 15, MUTED, "start")
        for i, (seed, color) in enumerate(COLORS.items()):
            x = 840 + 126*i
            self.line(x, 36, x+23, 36, color, 3)
            label = f"Seed {seed}" if by_seed else NAMES[i].title()
            self.text(x+31, 42, label, 15, color, "start", 600)

    def text(self, x, y, value, size=14, color=MUTED, align="middle", weight=400):
        self.items.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" '
                          f'text-anchor="{align}" font-weight="{weight}">{escape(str(value))}</text>')

    def line(self, x, y, u, v, color=GRID, width=1, dashed=False):
        dash = ' stroke-dasharray="6 5"' if dashed else ""
        self.items.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{u:.2f}" y2="{v:.2f}" '
                          f'stroke="{color}" stroke-width="{width}"{dash}/>')

    def dot(self, x, y, color, tip):
        self.items.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5.6" fill="{color}" '
                          f'stroke="white" stroke-width="1.5"><title>{escape(tip)}</title></circle>')

    def axes(self, i, title, limits, digits, xlabel, reference=None):
        left = PANELS[i]
        lo, hi = limits

        def y(v):
            return BOTTOM - (v-lo) * (BOTTOM-TOP) / (hi-lo)

        self.text(left+WIDTH/2, 114, title, 17, INK, weight=600)
        self.text(left+WIDTH/2, 428, xlabel)
        for j in range(5):
            v = lo + (hi-lo)*j/4
            self.text(left-10, y(v)+5, f"{v:.{digits}f}", 13, align="end")
            self.line(left, y(v), left+WIDTH, y(v))
        if reference is not None:
            self.line(left, y(reference), left+WIDTH, y(reference), "#657993", 1.7, True)
        return y

    def save(self, path):
        svg = "\n".join(self.items + ["</g>", "</svg>"]) + "\n"
        ElementTree.fromstring(svg)
        path.write_text(svg)


def limits(values, low=None):
    a, b = min(values), max(values)
    pad = (b-a)*0.12 or .001
    return (a-pad if low is None else low, b+pad)


def curves(out, history, selected, metric, title, precision, scale=1):
    values = [float(r[metric])*scale for r in history if r[metric]]
    bounds = limits(values, 0 if metric == "scaled_residual_norm" else None)
    reference = float(history[0][metric])*scale if history[0][metric] else None
    caption = "SF-XL Small   /   Each line ends at the recorded stopping epoch."
    if reference is not None:
        caption += "   Dashed lines mark epoch 0."
    mark = metric in ("recall_1", "mrr_20")
    if mark:
        caption += "   Dots mark selected checkpoints."
    chart = Chart(title, caption)
    end = max(int(r["epoch"]) for r in history)
    for i, b in enumerate(NAMES):
        left = PANELS[i]
        y = chart.axes(i, b.title(), bounds, precision, "Epoch", reference)

        def x(epoch):
            return left + WIDTH * epoch / end

        stride = math.ceil(end/6)
        for t in [v for v in range(0, end, stride) if end-v >= stride*.6] + [end]:
            chart.text(x(t), 395, t)
        markers = []
        for seed, color in COLORS.items():
            rows = [r for r in history if (r["architecture"], int(r["seed"])) == (b, seed) and r[metric]]
            best = int(selected[b, seed]["epoch"])
            points = []
            for row in rows:
                t, value = int(row["epoch"]), float(row[metric])*scale
                points.append(f"{x(t):.2f},{y(value):.2f}")
                if mark and t == best:
                    markers.append((x(t), y(value), color, f"{b}, seed {seed}, epoch {t}, {value:.6f}"))
            chart.items.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" '
                               f'stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">'
                               f'<title>{b.title()}, seed {seed}</title></polyline>')
        for marker in markers:
            chart.dot(*marker)
    chart.save(out / f"{metric}.svg")


def comparisons(out, selected, stats):
    chart = Chart("Selected checkpoints · SF-XL Small Validation",
                  "Dashed lines mark frozen performance. Rings mark tied scores. Error bars show one sample SD across three seeds.", False)
    baseline = stats["baseline"]["recall_1"]
    values = [float(r["recall_1"]) for r in selected.values()]
    y1 = chart.axes(0, "Recall@1 (%)", limits(values+[baseline]), 3, "Training seed", baseline)
    means = [stats["best"][b]["delta_recall_1_pp"]["mean"] for b in NAMES]
    devs = [stats["best"][b]["delta_recall_1_pp"]["std_ddof_1"] for b in NAMES]
    span = limits([0] + [m+d*sign for m, d in zip(means, devs) for sign in (-1, 1)])
    y2 = chart.axes(1, "Recall@1 gain (pp)", span, 3, "Mean and sample SD", 0)
    y3 = chart.axes(2, "Recall@1 gain (pp)", span, 3, "Trainable parameters · log scale", 0)

    def xp(n):
        return PANELS[2]+WIDTH*(math.log10(n)-2.65)/3.12

    for n, label in ((1000, "1k"), (10000, "10k"), (100000, "100k"), (300000, "300k")):
        chart.text(xp(n), 395, label, 13)
    for i, (b, color) in enumerate(zip(NAMES, COLORS.values())):
        previous = None
        for j, seed in enumerate(COLORS):
            x = PANELS[0]+34+j*118
            if i == 0:
                chart.text(x, 395, seed)
            recall = float(selected[b, seed]["recall_1"])
            if previous:
                chart.line(*previous, x, y1(recall), color, 2)
            previous = (x, y1(recall))
            # Concentric markers keep exact ties visible.
            radius = 7-i*1.8
            chart.items.append(f'<circle cx="{x}" cy="{y1(recall):.2f}" r="{radius}" fill="{color}" '
                               f'stroke="white"><title>{b}, {seed}, {recall:.6f}</title></circle>')
        m, d = means[i], devs[i]
        x = PANELS[1]+48+i*104
        chart.text(x, 395, b.title(), 14, color, weight=600)
        chart.line(x, y2(m-d), x, y2(m+d), color, 2.5)
        for v in (m-d, m+d):
            chart.line(x-10, y2(v), x+10, y2(v), color, 2.5)
        chart.dot(x, y2(m), color, b)
        chart.text(x, y2(m+d)-10, f"{m:+.3f}", 13, color, weight=600)
        n = int(selected[b, 42]["parameters"])
        chart.dot(xp(n), y3(m), color, f"{b}, {n:,} parameters, {m:+.5f} pp")
        chart.text(xp(n), y3(m)-16, b.title(), 14, color, weight=600)
    chart.save(out / "comparison.svg")


def render(folder):
    out = folder / "plots"
    out.mkdir(exist_ok=True)
    with (folder / "epoch_metrics.csv").open() as stream:
        history = list(csv.DictReader(stream))
    with (folder / "per_seed_results.csv").open() as stream:
        selected = {(r["architecture"], int(r["seed"])): r for r in csv.DictReader(stream)}
    for setting in [
        ("train_loss", "Mean training loss", 4), ("recall_1", "Validation Recall@1 (%)", 2),
        ("mrr_20", "Validation MRR@20", 4), ("active_ratio", "Active triplets (%)", 1, 100),
        ("scaled_residual_norm", "Mean scaled residual norm", 3),
        ("effective_rank", "Effective rank", 1),
        ("original_adapted_cosine", "Original–adapted cosine similarity", 3),
    ]:
        curves(out, history, selected, *setting)
    comparisons(out, selected, json.loads((folder / "aggregate_metrics.json").read_text()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    render(parser.parse_args().report)
