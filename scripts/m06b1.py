"""Readout-free verification on an experiment branch. Run from the repository root."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import time
from zipfile import ZipFile

import numpy as np
import pennylane as qml
import torch

from cosplace_vpr.extractor import CHECKPOINT_SHA256, DIMENSION, REVISION

TRAIN = Path("cache/sf_xl/small/train")
BRANCHES = ("global", "large", "small")
BATCHES = (1, 8, 16, 32, 64, 128, 256)
WARMUPS, REPEATS = 2, 7


def train_sample():
    """Stream only the first four C-order float32 rows of the M07 NPY member."""
    manifest = json.loads((TRAIN / "manifest.json").read_text())
    settings = manifest["descriptors"]["settings"]
    if (manifest["dataset"] != "SF-XL Small Train" or settings["dimension"] != DIMENSION
            or settings["revision"] != REVISION or settings["checkpoint_sha256"] != CHECKPOINT_SHA256
            or not settings["l2_normalized"]):
        raise ValueError("Unexpected M07 training manifest")
    with ZipFile(TRAIN / "descriptors.npz") as archive, archive.open("descriptors.npy") as f:
        if np.lib.format.read_magic(f) != (1, 0):
            raise ValueError("Expected the M07 NPY v1 format")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        if (shape != (manifest["counts"]["descriptors"], DIMENSION) or shape[0] < 4
                or fortran or dtype != np.float32):
            raise ValueError("Unexpected training descriptor layout")
        raw = f.read(4 * DIMENSION * dtype.itemsize)
    rows = torch.from_numpy(np.frombuffer(raw, dtype=dtype).copy().reshape(4, DIMENSION))
    torch.testing.assert_close(rows.norm(dim=1), torch.ones(4), atol=1e-5, rtol=0)
    return rows, {
        "indices": [0, 1, 2, 3],
        "rows_sha256": hashlib.sha256(raw).hexdigest(),
        "archive_sha256_from_manifest": manifest["sha256"]["descriptors.npz"],
    }


def synthetic(batch):
    rng = torch.Generator().manual_seed(42)
    return torch.nn.functional.normalize(torch.randn(batch, DIMENSION, generator=rng))


def objective(states):
    # Diagnostic only. Neither this scalar nor the states are retrieval outputs.
    w = torch.linspace(-1, 1, states.size(-1), dtype=torch.double)
    return (states.real * w + states.imag * w.cos()).sum()


def gradients(model, x, source):
    out = model(x)
    torch.testing.assert_close(out.original_descriptors, x, atol=0, rtol=0)
    expected = torch.stack(x.split(model.config.block_size, dim=1), dim=1)
    torch.testing.assert_close(out.original_blocks, expected, atol=0, rtol=0)
    torch.testing.assert_close(out.block_norms, expected.double().norm(dim=-1))
    value = objective(out.states)
    grad, = torch.autograd.grad(value, model.theta)
    layer_norms = grad.flatten(1).norm(dim=1)
    if not torch.isfinite(grad).all() or not (layer_norms > 0).all():
        raise RuntimeError("Missing or nonfinite layer gradients")
    rows = []
    step = 1e-5
    with torch.no_grad():
        for layer, wire in enumerate((0, model.config.num_qubits // 2, model.config.num_qubits - 1)):
            index = (layer, wire, layer)
            delta = torch.zeros_like(model.theta)
            delta[index] = step
            plus, minus = [
                objective(torch.func.functional_call(model, {"theta": model.theta + sign * delta},
                                                     (x,)).states)
                for sign in (1, -1)
            ]
            numeric = (plus - minus) / (2 * step)
            torch.testing.assert_close(grad[index], numeric, rtol=1e-6, atol=1e-8)
            rows.append(dict(source=source, batch=len(x), layer=layer, wire=wire, angle=layer,
                             layer_grad_norm=layer_norms[layer].item(),
                             nonzero_angles=torch.count_nonzero(grad[layer]).item(),
                             analytic=grad[index].item(), central_difference=numeric.item(),
                             abs_error=abs(grad[index] - numeric).item()))
    stats = dict(max_unit_norm_error=(out.states.detach().norm(dim=-1) - 1).abs().max().item(),
                 zero_blocks=out.zero_block_mask.sum().item(), state_shape=list(out.states.shape))
    return rows, stats


def projected_rank(model):
    """Probe the real state Jacobian via 2P random vector-Jacobian products."""
    y = torch.view_as_real(model(synthetic(2)).states)
    probes = torch.randn(2 * model.theta.numel(), *y.shape, dtype=y.dtype,
                         generator=torch.Generator().manual_seed(17))
    jac, = torch.autograd.grad(y, model.theta, grad_outputs=probes, is_grads_batched=True)
    sv = torch.linalg.svdvals(jac.flatten(1))
    rank = int((sv > sv[0] * 1e-10).sum())
    return dict(projections=len(probes), relative_threshold=1e-10, rank=rank,
                largest=sv[0].item(), smallest_retained=sv[rank-1].item(),
                largest_discarded=sv[rank].item() if rank < len(sv) else None)


def resources(model):
    cfg = model.config
    amp = torch.zeros(cfg.block_size, dtype=torch.double)
    amp[0] = 1
    tape = qml.workflow.construct_tape(model.circuit)(amp, model.theta)
    counts = Counter(op.name for op in tape.operations)
    n, layers = cfg.num_qubits, cfg.num_layers
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    expected = Counter(StatePrep=1, RY=2*layers*n, RZ=layers*n, CNOT=layers*(n-1))
    if counts != expected or params != 3*layers*n:
        raise RuntimeError(f"Unexpected operations or parameter count: {counts}, {params}")
    diagram = qml.draw(model.circuit, decimals=None, max_length=240)(amp, model.theta)
    rotations = counts["RY"] + counts["RZ"]
    return dict(blocks=cfg.block_count, width=cfg.block_size, qubits=n, depth=layers,
                parameters=params, rotations_per_block=rotations, cnots_per_block=counts["CNOT"],
                rotations_per_descriptor=rotations*cfg.block_count,
                cnots_per_descriptor=counts["CNOT"]*cfg.block_count), diagram


def benchmark(model, batch):
    x = synthetic(batch)
    forward, backward = [], []
    for i in range(WARMUPS + REPEATS):
        start = time.perf_counter_ns()
        out = model(x)
        end = time.perf_counter_ns()
        scalar = objective(out.states)
        back_start = time.perf_counter_ns()
        grad, = torch.autograd.grad(scalar, model.theta)
        back_end = time.perf_counter_ns()
        if not torch.isfinite(grad).all() or grad.norm() == 0:
            raise RuntimeError("Invalid benchmark gradient")
        if i >= WARMUPS:
            forward.append((end - start) / 1e6)
            backward.append((back_end - back_start) / 1e6)
        shape = "x".join(map(str, out.states.shape))
        state_dtype = str(out.states.dtype)
        del out, grad, scalar
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    unit = {"darwin": 1, "linux": 1024}.get(sys.platform)
    cfg = model.config
    result = dict(batch=batch, blocks=batch*cfg.block_count, qubits=cfg.num_qubits,
                  depth=cfg.num_layers, parameters=model.theta.numel(), state_shape=shape,
                  peak_process_mib=round(peak * unit / 2**20, 2) if unit else None,
                  simulator=model.circuit.device.name, diff_method=model.circuit.diff_method,
                  interface=model.circuit.interface, input_dtype=str(x.dtype),
                  angle_dtype=str(model.theta.dtype), state_dtype=state_dtype)
    for name, samples in (("forward", forward), ("backward", backward)):
        median = statistics.median(samples)
        result[name + "_median_ms"] = median
        result[name + "_mad_ms"] = statistics.median(abs(v - median) for v in samples)
    return result


def verify(name, model, directory):
    resources_row, diagram = resources(model)
    train, sample = train_sample()
    rows, synth_stats = gradients(model, synthetic(2), "synthetic")
    cached, train_stats = gradients(model, train, "M07_train")
    summary = dict(core=type(model).__name__, config=asdict(model.config),
                   parameter_shape=list(model.theta.shape), synthetic=synth_stats,
                   training_subset=train_stats, projected_jacobian=projected_rank(model))
    benchmarks = []
    for batch in BATCHES:
        # A fresh process isolates each high-water mark, including libraries.
        raw = subprocess.check_output(
            [sys.executable, "-m", "scripts.m06b1", name, "--batch", str(batch)], text=True
        )
        benchmarks.append(json.loads(raw))
        print(name, benchmarks[-1], flush=True)
    record = dict(summary=summary, resources=resources_row, gradients=rows + cached,
                  benchmarks=benchmarks, sample=sample, diagram=diagram,
                  commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  platform=platform.platform(), python=platform.python_version(),
                  torch=torch.__version__, pennylane=qml.__version__, numpy=np.__version__,
                  threads=torch.get_num_threads(), warmups=WARMUPS, repeats=REPEATS)
    directory.mkdir(exist_ok=True, parents=True)
    (directory / f"{name}.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def combine(directory, report):
    report.mkdir(exist_ok=True, parents=True)
    records = {name: json.loads((directory / f"{name}.json").read_text()) for name in BRANCHES}
    tables = {"resources": "circuit_resources", "benchmarks": "simulator_benchmarks",
              "gradients": "gradient_diagnostics"}
    for key, filename in tables.items():
        rows = []
        for name, data in records.items():
            items = data.pop(key)
            for item in ([items] if key == "resources" else items):
                rows.append(dict(architecture=name, **item))
        with (report / f"{filename}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    summary = {}
    for name, data in records.items():
        (report / f"{name}_circuit.txt").write_text(data.pop("diagram") + "\n")
        summary[name] = data.pop("summary")
    if len({r["sample"]["rows_sha256"] for r in records.values()}) != 1:
        raise ValueError("The training rows differ across branches")
    for filename, rows in (("architecture_summary", summary), ("provenance", records)):
        (report / f"{filename}.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=(*BRANCHES, "combine"))
    parser.add_argument("--directory", type=Path, default=Path("build/m06b1"))
    parser.add_argument("--report", type=Path, default=Path("build/m06b1/report"))
    parser.add_argument("--batch", type=int, choices=BATCHES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.action == "combine":
        combine(args.directory, args.report)
        return
    from cosplace_vpr import quantum_core

    torch.set_num_threads(4)
    model = getattr(quantum_core, args.action.title() + "QuantumCore")()
    if args.batch:
        print(json.dumps(benchmark(model, args.batch), allow_nan=False))
    else:
        verify(args.action, model, args.directory)


if __name__ == "__main__":
    main()
