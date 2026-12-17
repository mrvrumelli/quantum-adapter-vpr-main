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
from cosplace_vpr.quantum import amplitude_encode, split_blocks

TRAIN = Path("cache/sf_xl/small/train")
BRANCHES = ("global", "large", "small")
BATCHES = (1, 8, 16, 32, 64, 128, 256)
WARMUPS, REPEATS = 2, 7
SAMPLE_SIZE = 1024
DIAGNOSTIC_BATCH = 64
NEAR_ZERO = 1e-10


def train_sample(*, spread=False):
    """Keep the four-row smoke test and use spaced rows for the final audit."""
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
        if spread and shape[0] < SAMPLE_SIZE:
            raise ValueError("Too few distinct training rows for the final audit")
        indices = (np.linspace(0, shape[0] - 1, SAMPLE_SIZE, dtype=int).tolist()
                   if spread else list(range(4)))
        start = f.tell()
        width = DIMENSION * dtype.itemsize
        data = bytearray()
        for i in indices:
            f.seek(start + i * width)
            data.extend(f.read(width))
    rows = torch.from_numpy(np.frombuffer(data, dtype=dtype).reshape(len(indices), DIMENSION))
    torch.testing.assert_close(rows.norm(dim=1), torch.ones(len(rows)), atol=1e-5, rtol=0)
    return rows, {
        "indices": indices,
        "rows_sha256": hashlib.sha256(data).hexdigest(),
        "archive_sha256_from_manifest": manifest["sha256"]["descriptors.npz"],
    }


def synthetic(batch):
    rng = torch.Generator().manual_seed(42)
    return torch.nn.functional.normalize(torch.randn(batch, DIMENSION, generator=rng))


def objective(states):
    # Diagnostic only. Neither this scalar nor the states are retrieval outputs.
    w = torch.linspace(-1, 1, states.size(-1), dtype=torch.double)
    return (states.real * w + states.imag * w.cos()).sum()


def norm_statistics(norms, source):
    data = norms.numpy().ravel()
    q05, median, q95 = np.quantile(data, [0.05, 0.5, 0.95])
    return dict(source=source, descriptors=len(norms), blocks=len(data), mean=data.mean(),
                std_population=data.std(), minimum=data.min(), maximum=data.max(),
                median=median, p05=q05, p95=q95, zero_blocks=int((data == 0).sum()))


def gradient_groups(grad, source):
    """Report norms of disjoint slices within each grouping, plus both Y slots."""
    groups = [("all", "all", grad)]
    groups.extend(("layer", str(i), row) for i, row in enumerate(grad))
    groups.extend(("qubit", str(i), row) for i, row in enumerate(grad.unbind(1)))
    groups.extend(("slot", name, grad[:, :, i])
                  for i, name in enumerate(("RY_first", "RZ", "RY_second")))
    groups.extend([("rotation", "RY", grad[:, :, [0, 2]]), ("rotation", "RZ", grad[:, :, 1])])
    rows = []
    for group, index, values in groups:
        a = values.abs()
        zero = int((a == 0).sum())
        near = int(((a > 0) & (a < NEAR_ZERO)).sum())
        rows.append(dict(source=source, group=group, index=index, angles=a.numel(),
                         gradient_norm=a.norm().item(), zero_fraction=zero/a.numel(),
                         near_zero_fraction=near/a.numel(), min_abs=a.min().item(),
                         max_abs=a.max().item()))
    return rows


def gradient_consistency(model, x, source):
    """Compare single-descriptor gradients without letting opposite signs cancel."""
    positions = np.linspace(0, len(x)-1, 16, dtype=int)
    vectors = []
    for i in positions:
        value = objective(model(x[i:i+1]).states)
        g, = torch.autograd.grad(value, model.theta)
        vectors.append(g.flatten())
    matrix = torch.stack(vectors)
    lengths = matrix.norm(dim=1)
    if not torch.isfinite(matrix).all() or lengths.min() == 0:
        raise RuntimeError("Cannot compare nonfinite or zero gradient vectors")
    unit = matrix / lengths[:, None]
    pairs = (unit @ unit.T)[torch.triu_indices(len(matrix), len(matrix), 1).unbind()]
    return dict(source=source, inputs=len(positions), pairs=len(pairs),
                cosine_min=pairs.min().item(), cosine_mean=pairs.mean().item(),
                cosine_median=pairs.quantile(0.5).item(), cosine_max=pairs.max().item(),
                input_grad_norm_mean=lengths.mean().item(),
                input_grad_norm_sd=lengths.std(correction=0).item(),
                always_zero_angles=int((matrix == 0).all(dim=0).sum()))


@torch.no_grad()
def differences(model, x, source, grad):
    step = 1e-5
    rows = []
    n = model.config.num_qubits
    for layer, wire in enumerate((0, n // 2, n - 1)):
        index = (layer, wire, layer)
        delta = torch.zeros_like(model.theta)
        delta[index] = step
        values = []
        for sign in (1, -1):
            params = {"theta": model.theta + sign * delta}
            total = sum(objective(torch.func.functional_call(model, params, (part,)).states)
                        for part in x.split(DIAGNOSTIC_BATCH))
            values.append(total / len(x))
        numeric = (values[0] - values[1]) / (2 * step)
        torch.testing.assert_close(grad[index], numeric, rtol=1e-6, atol=1e-8)
        rows.append(dict(source=source, layer=layer, wire=wire, angle=layer,
                         analytic=grad[index].item(), central_difference=numeric.item(),
                         abs_error=abs(grad[index] - numeric).item()))
    return rows


def diagnose(model, x, source):
    """All rows contribute to both the norm distribution and mean scalar gradient."""
    original = x.clone()
    cfg = model.config
    expected = torch.stack(x.split(cfg.block_size, dim=1), dim=1).double()
    blocks = split_blocks(x, cfg)
    amp, norms, valid = amplitude_encode(blocks)
    reference = expected.norm(dim=-1)
    torch.testing.assert_close(blocks.double(), expected, rtol=0, atol=0)
    torch.testing.assert_close(norms, reference, rtol=1e-13, atol=0)
    assert torch.equal(valid, reference != 0)
    torch.testing.assert_close(amp[valid], expected[valid] / reference[valid].unsqueeze(-1),
                               rtol=1e-13, atol=0)
    torch.testing.assert_close(amp.norm(dim=-1), torch.ones_like(norms), rtol=0, atol=1e-13)
    grad = torch.zeros_like(model.theta)
    max_state_error = 0.0
    for start in range(0, len(x), DIAGNOSTIC_BATCH):
        sl = slice(start, start + DIAGNOSTIC_BATCH)
        out = model(x[sl])
        assert out.states.dtype == torch.complex128 and out.states.shape == blocks[sl].shape
        assert torch.isfinite(out.states).all() and torch.equal(out.valid_block_mask, valid[sl])
        torch.testing.assert_close(out.original_blocks, blocks[sl], atol=0, rtol=0)
        torch.testing.assert_close(out.block_norms, reference[sl], atol=0, rtol=1e-13)
        error = (out.states.detach().norm(dim=-1) - 1).abs().max().item()
        max_state_error = max(error, max_state_error)
        part, = torch.autograd.grad(objective(out.states) / len(x), model.theta)
        grad += part
    if not torch.isfinite(grad).all() or not (grad.flatten(1).norm(dim=1) > 0).all():
        raise RuntimeError("Missing or nonfinite layer gradients")
    torch.testing.assert_close(x, original, rtol=0, atol=0)
    stats = dict(max_unit_norm_error=max_state_error, zero_blocks=int((~valid).sum()),
                 max_encoding_norm_error=(amp.norm(dim=-1) - 1).abs().max().item(),
                 negative_components=int((amp < 0).sum()), state_shape=list(blocks.shape))
    return dict(stats=stats, norm_statistics=norm_statistics(norms, source),
                norms=norms.flatten().tolist(), gradients=gradient_groups(grad, source),
                differences=differences(model, x, source, grad),
                consistency=gradient_consistency(model, x, source))


def audit_interface(model):
    """Check the concrete branch class, including the snapshot and shared storage."""
    cfg = model.config
    assert list(model.named_parameters())[0][0] == "theta"
    assert tuple(model.parameters()) == (model.theta,) and model.theta.requires_grad
    saved = dict(model.named_buffers())["_initial_theta"]
    assert saved.data_ptr() != model.theta.data_ptr() and not saved.requires_grad
    assert torch.equal(saved, model.theta) and model.initial_theta.data_ptr() != saved.data_ptr()
    assert model.theta.shape == (3, cfg.num_qubits, 3)
    x = synthetic(3)
    states = model(x).states
    individual = torch.cat([model(row).states for row in x.split(1)])
    chunked = type(model)(chunk_size=cfg.block_count+1)
    torch.testing.assert_close(states, individual, rtol=0, atol=1e-13)
    torch.testing.assert_close(states, chunked(x).states, rtol=0, atol=1e-13)
    restored = type(model)(seed=123)
    restored.load_state_dict(model.state_dict())
    assert torch.equal(restored.initial_theta, saved)
    torch.testing.assert_close(states, restored(x).states, rtol=0, atol=1e-13)
    # The first pair spans blocks for Large/Small, descriptors for Global.
    a, b = states.flatten(0, 1)[:2].unbind()
    assert not torch.allclose(a, b)
    ga, gb = [torch.autograd.grad(objective(s), model.theta, retain_graph=True)[0] for s in (a, b)]
    joint, = torch.autograd.grad(objective(a) + objective(b), model.theta)
    torch.testing.assert_close(ga + gb, joint, rtol=0, atol=1e-12)
    edge = torch.zeros(2, 512, dtype=torch.double)
    edge[1, :2] = torch.tensor([-1e-300, 1e-300], dtype=torch.double)
    out = model(edge)
    assert out.zero_block_mask.sum() == 2*cfg.block_count-1
    assert out.valid_block_mask[1, 0] and out.block_norms[1, 0] > 0
    assert torch.isfinite(out.states).all()
    return dict(max_shared_gradient_error=(ga + gb - joint).abs().max().item(),
                max_individual_error=(states-individual).detach().abs().max().item(),
                snapshot_in_state_dict="_initial_theta" in model.state_dict())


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
    # Track dependencies along each wire. Independent wires can run in parallel.
    depths = [0] * n
    for op in tape.operations[1:]:
        level = 1 + max(depths[i] for i in op.wires)
        for i in op.wires:
            depths[i] = level
    diagram = qml.draw(model.circuit, decimals=None, max_length=240)(amp, model.theta)
    rotations = counts["RY"] + counts["RZ"]
    return dict(blocks=cfg.block_count, width=cfg.block_size, qubits=n, depth=layers,
                parameters=params, applications_per_descriptor=cfg.block_count,
                pqc_wire_depth=max(depths), rotations_per_block=rotations, cnots_per_block=counts["CNOT"],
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
                  chunk_size_blocks=cfg.chunk_size or batch*cfg.block_count,
                  chunking="off" if cfg.chunk_size is None else "on",
                  depth=cfg.num_layers, parameters=model.theta.numel(), state_shape=shape,
                  peak_process_mib=round(peak * unit / 2**20, 2) if unit else None,
                  simulator=model.circuit.device.name, diff_method=model.circuit.diff_method,
                  interface=model.circuit.interface, input_dtype=str(x.dtype),
                  angle_dtype=str(model.theta.dtype), state_dtype=state_dtype)
    paired = [f + b for f, b in zip(forward, backward, strict=True)]
    for name, samples in (("forward", forward), ("backward", backward), ("paired", paired)):
        median = statistics.median(samples)
        result[name + "_median_ms"] = median
        result[name + "_mad_ms"] = statistics.median(abs(v - median) for v in samples)
        result[name + "_descriptors_per_s"] = 1000 * batch / median
        result[name + "_blocks_per_s"] = 1000 * batch * cfg.block_count / median
    return result


def verify(name, model, directory):
    if not __debug__:
        raise RuntimeError("Run diagnostics with Python assertions enabled")
    resources_row, diagram = resources(model)
    interface = audit_interface(model)
    train, sample = train_sample(spread=True)
    checks = [diagnose(model, x, source) for source, x in
              (("synthetic", synthetic(SAMPLE_SIZE)), ("M07_train", train))]
    assert model._initial_theta.grad is None and torch.equal(model.theta, model.initial_theta)
    summary = dict(core=type(model).__name__, config=asdict(model.config),
                   parameter_shape=list(model.theta.shape), interface=interface,
                   synthetic=checks[0].pop("stats"), training_subset=checks[1].pop("stats"),
                   projected_jacobian=projected_rank(model))
    print(name, "training blocks", checks[1]["norm_statistics"], flush=True)
    edges = np.histogram_bin_edges([c["norms"] for c in checks], bins=36)
    for data in checks:
        counts = np.histogram(data.pop("norms"), bins=edges)[0]
        data["histogram"] = [
            dict(source=data["norm_statistics"]["source"], left=lo, right=hi, count=int(count))
            for lo, hi, count in zip(edges[:-1], edges[1:], counts, strict=True)
        ]
    benchmarks = []
    for batch in BATCHES:
        # A fresh process isolates each high-water mark, including libraries.
        raw = subprocess.check_output(
            [sys.executable, "-m", "scripts.m06b1", name, "--batch", str(batch)], text=True
        )
        benchmarks.append(json.loads(raw))
        print(name, benchmarks[-1], flush=True)
    sample["indices_sha256"] = hashlib.sha256(
        np.asarray(sample.pop("indices"), dtype="<i8").tobytes()).hexdigest()
    sample.update(total_rows=json.loads((TRAIN/"manifest.json").read_text())["counts"]["descriptors"],
                  count=len(train), method="np.linspace(0, total_rows-1, count, dtype=int)")
    record = dict(summary=summary, resources=resources_row, checks=checks,
                  benchmarks=benchmarks, sample=sample, diagram=diagram,
                  diagnostic_batch=DIAGNOSTIC_BATCH, near_zero_threshold=NEAR_ZERO,
                  commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  platform=platform.platform(), python=platform.python_version(),
                  torch=torch.__version__, pennylane=qml.__version__, numpy=np.__version__,
                  threads=torch.get_num_threads(), warmups=WARMUPS, repeats=REPEATS)
    directory.mkdir(exist_ok=True, parents=True)
    (directory / f"{name}.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def combine(directory, report):
    records = {name: json.loads((directory / f"{name}.json").read_text()) for name in BRANCHES}
    for key in ("sample", "platform", "python", "torch", "pennylane", "numpy", "threads",
                "warmups", "repeats", "near_zero_threshold", "diagnostic_batch"):
        if any(data[key] != records["global"][key] for data in records.values()):
            raise ValueError(f"Inconsistent benchmark or input settings: {key}")
    for name, data in records.items():
        if (data["summary"]["core"] != name.title() + "QuantumCore"
                or tuple(row["batch"] for row in data["benchmarks"]) != BATCHES):
            raise ValueError(f"Wrong core or incomplete batches for {name}")
        for check in data.pop("checks"):
            for key, group in check.items():
                data.setdefault(key, []).extend(group if isinstance(group, list) else [group])
    report.mkdir(exist_ok=True, parents=True)
    tables = {"resources": "circuit_resources", "benchmarks": "simulator_benchmarks",
              "gradients": "gradient_diagnostics", "differences": "finite_differences",
              "consistency": "gradient_consistency", "norm_statistics": "block_norm_statistics",
              "histogram": "block_norm_histogram"}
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
    for filename, rows in (("architecture_summary", summary), ("provenance", records)):
        (report / f"{filename}.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=(*BRANCHES, "combine"))
    parser.add_argument("--directory", type=Path, default=Path("build/m06b1-final"))
    parser.add_argument("--report", type=Path, default=Path("build/m06b1-final/report"))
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
