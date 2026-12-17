"""One fixed seed-42 Small Train pilot. Run from the project root."""

import argparse
import csv
from dataclasses import replace
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import resource
from statistics import median
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from cosplace_vpr.evaluate import evaluate_descriptors
from cosplace_vpr.extractor import sha256_file, validate_descriptors
from cosplace_vpr.mining import FrozenPool, cosine_terms, epoch_loader
from cosplace_vpr.quantum_adapter import QuantumResidualAdapter
from cosplace_vpr.train_val import TRAIN_CACHE, VAL, load_train, load_validation
from cosplace_vpr.training import TrainConfig, seed_all
from cosplace_vpr.triplets import TripletDataset

CFG = TrainConfig(max_epochs=3, seed=42)
ANCHORS = 2048
ROOT = Path("build/quantum-pilot")
BASELINE = Path("results/sf_xl/small/val/baseline/metrics.json")
COUNTS = {"global": 81, "large": 63, "small": 45}


def fingerprint(rows):
    return hashlib.sha256(rows.contiguous().numpy().tobytes()).hexdigest()


def prepare(root):
    """Mine once with full train geography, restricting only the anchor list."""
    dataset = TripletDataset(seed=CFG.seed)
    eligible = dataset.geography.eligible
    selected = np.random.default_rng(CFG.seed).choice(eligible, ANCHORS, replace=False)
    dataset.geography.eligible = selected
    print(f"Selected {len(dataset)} of {len(eligible)} eligible anchors", flush=True)
    pool = FrozenPool.build(dataset, CFG.pool_size, CFG.margin)
    orders = []
    for epoch in range(1, CFG.max_epochs + 1):
        batches = epoch_loader(dataset, pool, epoch, CFG.batch_size)
        order = torch.cat([batch["indices"] for batch in batches])
        if not np.array_equal(np.sort(order[:, 0].numpy()), np.sort(selected)):
            raise ValueError("Incomplete anchor coverage")
        orders.append(order)
        print(f"Epoch {epoch}: {pool.available} semi-hard draws", flush=True)
    plan = dict(orders=torch.stack(orders), anchors=torch.from_numpy(selected),
                train_manifest=sha256_file(TRAIN_CACHE / "manifest.json"),
                seed=CFG.seed, pool_size=CFG.pool_size, margin=CFG.margin)
    root.mkdir(exist_ok=True, parents=True)
    with (root / "plan.pt").open("xb") as stream:
        torch.save(plan, stream)
    print("Unique training rows:", plan["orders"].unique().numel(), flush=True)


def scores(metrics):
    return {**{f"recall_{k}": row["recall_percent"] for k, row in metrics["recall_at_k"].items()},
            "mrr_20": metrics["mrr_at_20"]}


def load_inputs(root):
    plan = torch.load(root / "plan.pt", map_location="cpu", weights_only=True)
    orders = plan["orders"]
    if (orders.shape != (CFG.max_epochs, ANCHORS, 3) or plan["seed"] != CFG.seed
            or plan["pool_size"] != CFG.pool_size or plan["margin"] != CFG.margin
            or plan["train_manifest"] != sha256_file(TRAIN_CACHE / "manifest.json")):
        raise ValueError("Incompatible pilot triplet plan")
    train = load_train()
    if (orders.min() < 0 or orders.max() >= len(train.utms) or plan["anchors"].unique().numel() != ANCHORS
            or not torch.equal(orders[:, :, 0].sort().values, plan["anchors"].sort().values.expand_as(orders[:, :, 0]))):
        raise ValueError("Invalid training indices or subset")
    a, p, n = train.utms[orders.numpy()].transpose(2, 0, 1, 3)
    if ((orders[:, :, 0] == orders[:, :, 1]).any() or np.any(np.linalg.norm(a-p, axis=-1) > 25)
            or np.any(np.linalg.norm(a-n, axis=-1) < 50)):
        raise ValueError("Invalid triplet geography")
    val = load_validation()
    baseline = json.loads(BASELINE.read_text())
    if (val.dataset != VAL or baseline["dataset"] != VAL
            or val.manifest_hash != baseline["prepared_manifest_sha256"]
            or (len(val.database), len(val.queries), len(val.truth.indices)) != (8015, 7993, 74326)):
        raise ValueError("Full M07 Small Validation and matching baseline required")
    # Keep training and validation indices separate even if descriptor values repeat.
    used, train_ids = torch.unique(orders, return_inverse=True)
    rows = torch.cat((train.cache.descriptors[used], val.database, val.queries))
    unique, inverse = torch.unique(rows, dim=0, return_inverse=True)
    train_map, val_ids = inverse.split([len(used), len(val.database)+len(val.queries)])
    provenance = dict(train_manifest=plan["train_manifest"], validation_manifest=val.manifest_hash,
                      baseline_sha256=sha256_file(BASELINE), anchor_sha256=fingerprint(plan["anchors"]),
                      epoch_triplet_sha256=[fingerprint(epoch) for epoch in orders],
                      unique_training_rows=len(used), reference_rows=len(unique),
                      ordered_descriptors_sha256=fingerprint(unique))
    return unique, train_map[train_ids], val, val_ids, scores(baseline), provenance


def forward(model, cache, ids, diagnostics=False):
    return model(cache.descriptors[ids], reference=cache, indices=ids, return_diagnostics=diagnostics)


def triplet_forward(model, cache, triplets):
    # One broadcast over all anchors, positives and negatives.
    rows = forward(model, cache, triplets.T.flatten())
    return cosine_terms(*rows.chunk(3), CFG.margin)[0]


def smoke(model, cache, order):
    """Time the real loss and gradient without taking any optimizer steps."""
    sizes = (32, 64, 128)
    rates, gradients = {}, {}
    for size in sizes:
        timings = []
        for i in range(4):
            start = perf_counter()
            losses = triplet_forward(model, cache, order[:size])
            grad, = torch.autograd.grad(losses.mean(), model.core.theta)
            elapsed = perf_counter() - start
            if (not torch.isfinite(grad).all() or not (losses > 0).any()
                    or grad.norm().item() <= 1e-10):
                raise RuntimeError(f"Unusable active-triplet gradient: {grad.norm().item()}")
            if i:
                timings.append(elapsed)
        rates[size] = size / median(timings)
        gradients[size] = grad.norm().item()
    best = max(rates, key=rates.get)
    print(f"Smoke: {rates} triplets/s, batch {best}, gradient {gradients[best]:.6g}", flush=True)
    return best, rates


@torch.no_grad()
def matched_loss(model, cache, order, initial=False):
    """Compare the same epoch-one triplets at both endpoints."""
    ids, inverse = torch.unique(order, return_inverse=True)
    parts = []
    for group in ids.split(256):
        y, info = forward(model, cache, group, True)
        validate_descriptors(y, len(group))
        if initial:
            torch.testing.assert_close(y, cache.descriptors[group], atol=1e-6, rtol=0)
            if info["residual"].abs().max() > 1e-13:
                raise RuntimeError("Initial correction is nonzero")
        parts.append(y)
    a, p, n = torch.cat(parts)[inverse].unbind(1)
    loss = cosine_terms(a, p, n, CFG.margin)[0]
    return loss.double().mean().item(), (loss > 0).double().mean().item()


def train(model, cache, orders, batch_size):
    theta = model.core.theta
    optimizer = torch.optim.AdamW([theta], lr=CFG.learning_rate, weight_decay=CFG.weight_decay)
    model.train()
    history = []
    for epoch, order in enumerate(orders, 1):
        start = perf_counter()
        initial = theta.detach().clone()
        total = active = 0
        norms = []
        for group in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            losses = triplet_forward(model, cache, group)
            loss = losses.mean()
            loss.backward()
            grad = theta.grad.norm().item()
            if not math.isfinite(grad) or not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss or gradient")
            if epoch == 1 and not norms and grad <= 1e-10:
                raise RuntimeError("Unusable initial readout gradient")
            optimizer.step()
            if epoch == 1 and not norms:
                first_update = (theta.detach()-initial).norm().item()
                if not math.isfinite(first_update) or not first_update > 0:
                    raise RuntimeError("No finite first optimizer update")
                print(f"First step: gradient {grad:.6g}, update {first_update:.6g}", flush=True)
            norms.append(grad)
            total += losses.detach().double().sum().item()
            active += (losses.detach() > 0).sum().item()
        row = dict(epoch=epoch, batch_size=batch_size, steps=len(norms),
                   online_loss=total/len(order), active_ratio=active/len(order),
                   mean_gradient_norm=sum(norms)/len(norms),
                   parameter_update_norm=(theta.detach()-initial).norm().item(),
                   train_seconds=perf_counter()-start)
        if epoch == 1:
            first_grad = norms[0]
        history.append(row)
        print(row, flush=True)
    return history, first_grad, first_update


@torch.no_grad()
def validate(model, cache, val, ids):
    start = perf_counter()
    parts, scaled, cosine = [], [], []
    for group in ids.split(256):
        y, info = forward(model, cache, group, True)
        validate_descriptors(y, len(group))
        parts.append(y)
        scaled.append((model.alpha * info["residual"]).norm(dim=1))
        cosine.append(torch.nn.functional.cosine_similarity(info["original"].double(), y.double()))
    db, queries = torch.cat(parts).split([len(val.database), len(val.queries)])
    metrics, _, _ = evaluate_descriptors(replace(val, database=db, queries=queries))
    return dict(**scores(metrics), scaled_residual_norm=torch.cat(scaled).mean().item(),
                original_adapted_cosine=torch.cat(cosine).mean().item(),
                validation_seconds=perf_counter()-start)


def run(name, root):
    from cosplace_vpr import quantum_core

    directory = root / name
    directory.mkdir(parents=True, exist_ok=False)
    core = getattr(quantum_core, name.title() + "QuantumCore")(seed=CFG.seed, num_layers=3)
    model = QuantumResidualAdapter(core)
    snapshot = core.initial_theta
    if (list(model.parameters()) != [core.theta] or core.theta.numel() != COUNTS[name]
            or not core.theta.requires_grad or core._initial_theta.requires_grad):
        raise RuntimeError("Unexpected quantum parameters")
    x, orders, val, val_ids, baseline, inputs = load_inputs(root)
    start = perf_counter()
    cache = model.prepare_reference(x)
    seconds = perf_counter() - start
    print(f"{name}: {len(x)} frozen references cached in {seconds:.2f}s", flush=True)
    if cache.probabilities.requires_grad:
        raise RuntimeError("Reference must be frozen")
    batch, rates = smoke(model, cache, orders[0])
    before, initial_active = matched_loss(model, cache, orders[0], initial=True)
    print(f"Verified identity, initial loss {before:.9f}, active {initial_active:.4f}", flush=True)
    history, first_grad, first_update = train(model, cache, orders, batch)
    if core._initial_theta.grad is not None or not torch.equal(core.initial_theta, snapshot):
        raise RuntimeError("Reference snapshot changed")
    checkpoint = directory / "epoch3.pt"
    torch.save(dict(model=model.state_dict(), architecture=name, epoch=CFG.max_epochs,
                    seed=CFG.seed, batch_size=batch, inputs=inputs), checkpoint)
    model.load_state_dict(torch.load(checkpoint, weights_only=True)["model"])
    model.eval()
    after, final_active = matched_loss(model, cache, orders[0])
    validation = validate(model, cache, val, val_ids)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak = round(rss / (2**20 if sys.platform == "darwin" else 1024), 2)
    metrics = dict(architecture=name, parameters=core.theta.numel(), batch_size=batch,
                   initial_loss=before, final_loss=after, initial_active_ratio=initial_active,
                   final_active_ratio=final_active, initial_gradient_norm=first_grad,
                   first_update_norm=first_update, parameter_update_norm=(core.theta.detach()-snapshot).norm().item(),
                   train_seconds=sum(r["train_seconds"] for r in history), reference_seconds=seconds,
                   peak_process_mib=peak, **validation)
    provenance = dict(commit=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
                      reference_key=cache.key, checkpoint=str(checkpoint),
                      checkpoint_sha256=sha256_file(checkpoint), timing_triplets_per_s=rates)
    data = dict(metrics=metrics, history=history, provenance=provenance, inputs=inputs, baseline=baseline)
    (directory / "run.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    print(metrics, flush=True)


def combine(root):
    runs = {b: json.loads((root / b / "run.json").read_text()) for b in COUNTS}
    first = runs["global"]
    for name, run_data in runs.items():
        prov = run_data["provenance"]
        if (run_data["inputs"] != first["inputs"] or run_data["baseline"] != first["baseline"]
                or run_data["metrics"]["architecture"] != name
                or sha256_file(root / name / "epoch3.pt") != prov["checkpoint_sha256"]):
            raise ValueError(f"Run inputs or checkpoint mismatch for {name}")
    out = root / "report"
    out.mkdir(exist_ok=True)
    metrics = [r["metrics"] for r in runs.values()]
    history = [dict(architecture=b, **row) for b, r in runs.items() for row in r["history"]]
    for stem, rows in (("metrics", metrics), ("training_history", history)):
        with (out / f"{stem}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    config = dict(seed=CFG.seed, anchors=ANCHORS, epochs=CFG.max_epochs, depth=3, init_std=0.01,
                  loss="cosine triplet", margin=CFG.margin, alpha=CFG.alpha, optimizer="AdamW",
                  learning_rate=CFG.learning_rate, weight_decay=CFG.weight_decay,
                  mining=CFG.strategy, pool_size=CFG.pool_size, batch_candidates=[32, 64, 128],
                  triplet_batch_size={r["architecture"]: r["batch_size"] for r in metrics},
                  inference_batch_size=256, device="cpu", threads=torch.get_num_threads(),
                  simulator="default.qubit", differentiation="backprop", dtype="complex128",
                  readout="computational basis probability difference", epoch_zero=first["baseline"])
    provenance = dict(inputs=first["inputs"], runs={k: v["provenance"] for k, v in runs.items()},
                      platform=platform.platform(), python=platform.python_version(),
                      software={p: version(p) for p in ("torch", "PennyLane", "numpy", "faiss-cpu")})
    for stem, data in (("configuration", config), ("provenance", provenance)):
        (out / f"{stem}.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", *COUNTS, "combine"))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    seed_all(CFG.seed)
    if args.action == "prepare":
        prepare(args.root)
    elif args.action == "combine":
        combine(args.root)
    else:
        run(args.action, args.root)


if __name__ == "__main__":
    main()
