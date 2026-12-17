"""Draw the final M06-B.1 plots from measured CSVs and diagrams from verified tapes."""

import csv
from html import escape
import json
import math
from pathlib import Path
from xml.etree import ElementTree

import pennylane as qml
import torch

from cosplace_vpr.quantum import QuantumConfig, QuantumCore
from scripts.m06b1 import resources
from scripts.m08a_plots import BOTTOM, Chart, COLORS, GRID, INK, NAMES, PANELS, WIDTH

SERIES = dict(zip(NAMES, COLORS.values(), strict=True))
REPORT = Path("build/m06b1-final/report")


def records(name):
    with (REPORT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def ceiling(value):
    step = 10 ** math.floor(math.log10(value / 4))
    return math.ceil(value * 1.08 / (4 * step)) * 4 * step


def performance():
    rows = records("simulator_benchmarks")
    c = Chart("CPU simulation by batch size",
              "Median of seven runs after two warm-ups. Whiskers show one median absolute deviation. Memory includes imports.", False)
    for i, (metric, title) in enumerate([("forward", "Forward · ms"), ("backward", "Backward · ms"),
                                         ("peak_process_mib", "Peak process RSS · MiB")]):
        field = metric + "_median_ms" if i < 2 else metric
        high = ceiling(max(float(r[field]) for r in rows))
        y = c.axes(i, title, (0, high), 0, "Descriptors per batch")
        for arch, color in SERIES.items():
            group = [r for r in rows if r["architecture"] == arch]
            last = None
            for j, r in enumerate(group):
                x = PANELS[i] + 8 + j * (WIDTH-16) / (len(group)-1)
                if arch == "global":
                    c.text(x, 395, r["batch"], 13)
                value = float(r[field])
                if last:
                    c.line(*last, x, y(value), color, 2.4)
                last = x, y(value)
                if i < 2:
                    mad = float(r[metric + "_mad_ms"])
                    c.line(x, y(value-mad), x, y(value+mad), color, 2)
                    for end in (value-mad, value+mad):
                        c.line(x-4, y(end), x+4, y(end), color, 1)
                c.dot(x, y(value), color, f"{arch} · batch {r['batch']} · {value:.3f}")
    c.save(REPORT / "simulator_performance.svg")


def gradient_norms():
    rows = records("gradient_diagnostics")
    c = Chart("State gradient norms",
              "Gradients of a diagnostic scalar averaged over 1,024 descriptors. Each dot represents one parameter group.", False)
    groups = [("all", "all"), ("layer", "0"), ("layer", "1"), ("layer", "2")]
    for i, (source, title) in enumerate([("synthetic", "Synthetic · all and by layer"),
                                         ("M07_train", "M07 · all and by layer"),
                                         ("M07_train", "M07 · by rotation slot")]):
        keys = groups if i < 2 else [("slot", k) for k in ("RY_first", "RZ", "RY_second")]
        labels = ["All", "L1", "L2", "L3"] if i < 2 else ["First RY", "RZ", "Last RY"]
        values = {(r["architecture"], r["group"], r["index"]): float(r["gradient_norm"])
                  for r in rows if r["source"] == source}
        high = ceiling(max(values.values()))
        y = c.axes(i, title, (0, high), 2, "L2 norm of angle gradients")
        for j, key in enumerate(keys):
            x = PANELS[i] + (j + .5)*WIDTH/len(keys)
            c.text(x, 395, labels[j], 14)
            for k, (arch, color) in enumerate(SERIES.items()):
                u = x + (k-1)*16
                v = values[arch, *key]
                c.line(u, BOTTOM, u, y(v), color, 5)
                c.dot(u, y(v), color, f"{arch} · {labels[j]} · {v:.6f}")
    c.save(REPORT / "gradient_norms.svg")


def distributions():
    rows = records("block_norm_histogram")
    c = Chart("Block norms before encoding",
              "M07 training blocks in color. The gray line shows normalized synthetic inputs. Global uses deviations from unit norm.", False)
    for i, (arch, color) in enumerate(SERIES.items()):
        group = [r for r in rows if r["architecture"] == arch]
        total = sum(int(r["count"]) for r in group if r["source"] == "M07_train")
        high = ceiling(100*max(int(r["count"]) for r in group)/total)
        xlabel = "10⁹ × (norm − 1)" if not i else "Block L2 norm"
        y = c.axes(i, f"{arch.title()} · share of blocks (%)", (0, high), 0, xlabel)
        for source in ("M07_train", "synthetic"):
            bins = [r for r in group if r["source"] == source]
            left, right = float(bins[0]["left"]), float(bins[-1]["right"])
            width = WIDTH / len(bins)
            last = None
            for j, row in enumerate(bins):
                x = PANELS[i] + (j + .5)*width
                value = int(row["count"]) * 100 / total
                if source == "M07_train":
                    c.line(x, BOTTOM, x, y(value), color, width-1)
                elif last:
                    c.line(*last, x, y(value), "#596777", 2)
                last = x, y(value)
        for j in range(5):
            tick = left + (right-left)*j/4
            label = str(round(1e9*(tick-1))) if not i else f"{tick:.2f}"
            c.text(PANELS[i] + j*WIDTH/4, 395, label, 13)
    c.save(REPORT / "block_norm_distributions.svg")


def circuit(arch, summary):
    """Use the verified shared QNode and require a match to the branch drawing."""
    model = QuantumCore(QuantumConfig(**summary["config"]))
    counts, drawing = resources(model)
    if drawing != (REPORT / f"{arch}_circuit.txt").read_text().rstrip("\n"):
        raise ValueError(f"{arch} circuit differs from the measured tape")
    cfg = model.config
    amp = torch.zeros(cfg.block_size, dtype=torch.double)
    amp[0] = 1
    tape = qml.workflow.construct_tape(model.circuit)(amp, model.theta)
    n = cfg.num_qubits
    color = SERIES[arch]
    height = 206 + 32*n
    title = f"{arch.title()}   /   {n} qubits per block"
    subtitle = (f"512-D input   →   {cfg.block_count} × {cfg.block_size} amplitudes   →   "
                f"{cfg.block_count} × {cfg.block_size} complex state entries     ·     "
                f"{counts['parameters']} shared angles")
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="{height}" '
        f'viewBox="0 0 1240 {height}" role="img" aria-labelledby="name detail">',
        f'<title id="name">{escape(title)}</title><desc id="detail">{escape(subtitle)}</desc>',
        f'<rect width="1240" height="{height}" fill="#FCFDFE"/>',
        '<g font-family="Inter, Helvetica, Arial, sans-serif" text-anchor="middle">',
    ]

    def text(x, y, label, size, fill=INK, anchor="middle", weight=500):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{weight}" fill="{fill}">{escape(label)}</text>')

    def line(x1, y1, x2, y2, stroke, width=1.5):
        svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                   f'stroke="{stroke}" stroke-width="{width}"/>')

    text(35, 40, title, 26, anchor="start", weight=700)
    text(35, 72, subtitle, 16, anchor="start")
    text(104, 115, "StatePrep", 15)
    for i in range(cfg.num_layers):
        left = 160 + i*345
        line(left, 125, left+327, 125, GRID)
        text(left+163, 115, f"Layer {i+1}", 16, color, weight=700)

    def wire(i):
        return 155 + 32*i

    for i in range(n):
        text(35, wire(i)+5, f"q{i}", 14, anchor="start")
        line(60, wire(i), 1203, wire(i), "#91a6b9")
    svg.append(f'<rect x="76" y="144" width="56" height="{wire(n-1)-133}" '
               f'rx="6" fill="#eff3fa" stroke="{GRID}"/>')
    text(104, wire(n//2)+6, "|ψ⟩", 19)
    for j, op in enumerate(tape.operations[1:]):
        layer, pos = divmod(j, 4*n-1)
        left = 160 + layer*345
        y = wire(op.wires[0])
        if op.name in ("RY", "RZ"):
            x = left + 23 + (pos // n)*47
            svg.append(f'<rect x="{x-19}" y="{y-11}" width="38" height="22" rx="4" '
                       f'fill="{color if op.name == "RY" else INK}"/>')
            text(x, y+5, op.name, 14, "#ffffff", weight=600)
        elif op.name == "CNOT":
            target = wire(op.wires[1])
            x = left + 158 + (pos-3*n)*152/(n-2)
            line(x, y, x, target, INK, 2)
            svg.append(f'<circle cx="{x}" cy="{y}" r="4.3" fill="{INK}"/>')
            svg.append(f'<circle cx="{x}" cy="{target}" r="7" stroke="{INK}" '
                       'stroke-width="1.8" fill="#FCFDFE"/>')
            line(x-6, target, x+6, target, INK)
            line(x, target-6, x, target+6, INK)
        else:
            raise ValueError(op.name)
    text(35, height-26, "One application per contiguous block. Wire 0 is the most significant bit. "
         "Each line ends at the simulator state.", 15, anchor="start")
    lines = "\n".join(svg + ["</g>", "</svg>"]) + "\n"
    ElementTree.fromstring(lines)
    (REPORT / f"{arch}_circuit.svg").write_text(lines)


if __name__ == "__main__":
    performance()
    gradient_norms()
    distributions()
    for arch, summary in json.loads((REPORT / "architecture_summary.json").read_text()).items():
        circuit(arch, summary)
