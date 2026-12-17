"""One fixed SF-XL Small Test V1 evaluation, using only the nine M08-A selections."""

import argparse
import hashlib
import importlib
import io
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from scipy.spatial import cKDTree

from cosplace_vpr.evaluate import evaluate_descriptors, load_evaluation_data, write_results
from cosplace_vpr.extractor import CHECKPOINT_SHA256, sha256_file, validate_descriptors
from cosplace_vpr.retrieval import CUTOFFS, DEPTH, FAISS_THREADS
from cosplace_vpr.sf_xl import RADIUS_M
from cosplace_vpr.train_val import load_validation
from cosplace_vpr.training import descriptor_spread

ROOT = Path("results/sf_xl/small")
CACHE = Path("cache/sf_xl/small")
M08 = ROOT / "classical/m08a_final"
PLAN = M08 / "evaluation_manifest.json"
PLAN_SHA = "9e0a3bd26a8a926e34a003b8654fd8a895ed5e131ce3023a9e663b8a81a2ac74"
TEST_SHA = "dda128fd9ccdb31db53c4d07179553357923c5982ab5e07b345f8df45a801097"
M04 = ROOT / "test_v1/baseline"
M05 = ROOT / "test_v1/verification/comparison.json"
OUTPUT = ROOT / "classical/m09a"
SEEDS = (42, 123, 456)
EPOCHS = {"global": (1, 1, 1), "large": (9, 13, 3), "small": (5, 7, 8)}
WIDTH = {"global": 512, "large": 128, "small": 32}
METRICS = tuple(f"recall_{k}" for k in CUTOFFS) + ("mrr_20",)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def put(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def git(*args):
    return subprocess.check_output(["git", *args])


def key(entry):
    return f"{entry['architecture']}/seed{entry['seed']}"


def scores(metrics):
    return {**{f"recall_{k}": metrics["recall_at_k"][str(k)]["recall_percent"] for k in CUTOFFS},
            "mrr_20": metrics["mrr_at_20"]}


def deltas(values, baseline):
    return {f"delta_{k}" + ("" if k == "mrr_20" else "_pp"): values[k] - baseline[k]
            for k in METRICS}


def check_entries(entries):
    expected = {(b, s): e for b, epochs in EPOCHS.items() for s, e in zip(SEEDS, epochs)}
    actual = {(r["architecture"], r["seed"]): r["best_epoch"] for r in entries}
    check(len(entries) == 9 and actual == expected, "Frozen seed or epoch roster changed")
    for item in entries:
        b = item["architecture"]
        n = WIDTH[b]
        check(item["adapter_class"] == b.title() + "ResidualAdapter"
              and item["trainable_parameters"] == n*(n+1), "Wrong architecture or parameter count")
        check(item["training"]["alpha"] == 0.1 and item["training"]["seed"] == item["seed"],
              "Training seed or alpha changed")
        check(Path(item["checkpoint_path"]).name == "best_checkpoint.pt", "Best checkpoints only")
        check(item["cosplace_checkpoint_sha256"] == CHECKPOINT_SHA256, "Wrong CosPlace identity")


def load_plan(path=PLAN):
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == PLAN_SHA, "Frozen manifest SHA-256 mismatch")
    entries = json.loads(raw)["checkpoints"]
    check_entries(entries)
    return entries


def adapter_source(item, scratch):
    """Import the two branch-owned modules and their dimension dependency at the pinned revision."""
    commit = item["source_git_commit"]
    package = "_cosplace_" + commit
    folder = scratch / package
    folder.mkdir()
    (folder / "__init__.py").touch()
    for name in ("adapters.py", "experiment.py", "extractor.py"):
        (folder / name).write_bytes(git("show", f"{commit}:src/cosplace_vpr/{name}"))
    sys.path.insert(0, str(scratch))
    try:
        module = importlib.import_module(package + ".adapters")
        experiment = importlib.import_module(package + ".experiment")
    finally:
        sys.path.pop(0)
    width = WIDTH[item["architecture"]]
    if width != 512:
        check((experiment.BLOCK_COUNT, experiment.BLOCK_SIZE) == (512 // width, width),
              "Block structure mismatch")
    return getattr(module, item["adapter_class"])


def check_architecture(model, item):
    width = WIDTH[item["architecture"]]
    check(type(model).__name__ == item["adapter_class"] and model.alpha == 0.1,
          "Architecture or alpha mismatch")
    layers = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
    check(len(layers) == 1 and layers[0].in_features == layers[0].out_features == width
          and layers[0].bias is not None, "Linear shape or sharing mismatch")
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    check(count == item["trainable_parameters"] == width*(width+1), "Parameter count mismatch")


def load_frozen(item, factory):
    file = Path(item["checkpoint_path"])
    raw = file.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == item["checkpoint_sha256"], f"Checkpoint SHA-256 mismatch {file}")
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    metadata = state["metadata"]
    for field in ("trainable_parameters", "train_manifest_sha256", "validation_manifest_sha256",
                  "cosplace_checkpoint_sha256", "training", "mining"):
        check(metadata[field] == item[field], f"Checkpoint {field} mismatch")
    check(metadata["git_commit"] == item["source_git_commit"]
          and metadata["architecture"] == item["adapter_class"], "Checkpoint identity mismatch")
    epoch = item["best_epoch"]
    row = state["history"][-1]
    check(state["epoch"] == state["best_epoch"] == row["epoch"] == epoch,
          "Checkpoint epoch mismatch")
    check({m: row[m] for m in METRICS} == item["best_validation_metrics"], "Validation metric mismatch")
    model = factory(alpha=item["training"]["alpha"]).cpu().float()
    check_architecture(model, item)
    check(all(p.dtype == torch.float32 and torch.isfinite(p).all() for p in state["model"].values()),
          "Invalid weights")
    model.load_state_dict(state["model"], strict=True)
    model.requires_grad_(False).eval()
    return model, row


def verify_inputs(entries):
    hashes = {}
    for split in ("train", "val", "test_v1"):
        directory = CACHE / split
        path = directory / "manifest.json"
        digest = sha256_file(path)
        if split == "test_v1":
            check(digest == TEST_SHA, "Test V1 manifest SHA-256 mismatch")
        else:
            field = "train_manifest_sha256" if split == "train" else "validation_manifest_sha256"
            check(all(item[field] == digest for item in entries), f"{split} manifest mismatch")
        hashes[split] = {"manifest.json": digest}
        for name, value in read(path)["sha256"].items():
            check(sha256_file(directory / name) == value, f"Changed {split} archive {name}")
            hashes[split][name] = value
    m05 = read(M05)
    check(m05["status"] == "verified" and all(m05["checks"].values()), "M05 checks failed")
    for name, value in m05["input_sha256"].items():
        path = (CACHE / "test_v1" if name in hashes["test_v1"] else M04) / name
        check(sha256_file(path) == value, f"M05 input mismatch {name}")
    return hashes


def geography(train_xy, query_xy):
    distances = cKDTree(train_xy).query(query_xy, k=1)[0]
    return distances <= 25, np.floor(query_xy / 250).astype(np.int64)


def verify_test(data):
    truth = data.truth
    check((data.database.shape, data.queries.shape) == ((27191, 512), (1000, 512))
          and len(truth.indices) == 10473 and len(truth.queries_without_positives) == 34
          and RADIUS_M == 25 and DEPTH == 20 and FAISS_THREADS == 1, "Test protocol mismatch")
    with np.load(CACHE / "train/coordinates.npz", allow_pickle=False) as archive:
        near, cells = geography(archive["utms"], truth.query_utms)
    check(len(near) == 1000 and near.sum() == 270, "Unexpected train overlap")
    return near, cells


def verify_baseline(metrics, predictions):
    old = read(M04 / "metrics.json")
    official = read(M05)
    check(metrics["mrr_at_20"] == old["mrr_at_20"] == official["m04_only_truncated_mrr_at_20"]
          == 0.7233605245030167 and metrics["theoretical_max_recall_percent"] == 96.6,
          "Frozen MRR or denominator mismatch")
    check(metrics["recall_at_k"] == old["recall_at_k"], "M04 Recall differs")
    for k, expected in zip(("1", "5", "10", "20"), (677, 778, 818, 850)):
        record = metrics["recall_at_k"][k]
        match = official["recall_at_k"][k]
        check(record["successful_queries"] == match["official_successes"] == expected
              and record["recall_percent"] == match["official_percent"] == expected/10
              and match["different_prediction_rows"] == 0, f"Frozen Recall@{k} mismatch")
    with np.load(M04 / "predictions.npz", allow_pickle=False) as old:
        check(np.array_equal(old["query_indices"], np.arange(1000))
              and np.array_equal(old["database_indices"], predictions.database_indices)
              and np.array_equal(old["squared_l2_distances"], predictions.squared_l2_distances),
              "M04 query order, top-20 ordering or distances changed")


@torch.inference_mode()
def transform(model, rows):
    check(not any(m.training for m in model.modules())
          and not any(p.requires_grad for p in model.parameters()), "Expected a frozen eval adapter")
    outputs, residuals = [], []
    for batch in rows.split(256):
        y, details = model(batch, return_diagnostics=True)
        outputs.append(y)
        residuals.append(details["residual"])
    return torch.cat(outputs), torch.cat(residuals)


def diagnostics(x, y, residual):
    validate_descriptors(y, len(x))
    check(residual.shape == x.shape and torch.isfinite(residual).all(), "Invalid residual")
    variance, rank = descriptor_spread(y)
    return {"rows": len(x), "dimension": y.shape[1], "mean_norm": y.norm(dim=1).mean().item(),
            "descriptor_variance": variance, "effective_rank": rank,
            "original_adapted_cosine": (x*y).sum(dim=1).mean().item(),
            "residual_norm": residual.norm(dim=1).mean().item(),
            "scaled_residual_norm": (0.1*residual).norm(dim=1).mean().item(),
            "max_descriptor_change": (y-x).abs().max().item(),
            "max_l2_change": (y-x).norm(dim=1).max().item(),
            "nonfinite": int((~torch.isfinite(y)).sum()),
            "possible_collapse": variance < 1e-8 or rank < 2}


@torch.inference_mode()
def measure(data, model):
    elapsed = {}
    adapted, stats = {}, {}
    for name in ("database", "queries"):
        x = getattr(data, name)
        if model is not None:
            start = perf_counter()
            y, correction = transform(model, x)
            elapsed[name + "_transform_seconds"] = perf_counter() - start
        else:
            y, correction = x, torch.zeros_like(x)
            elapsed[name + "_transform_seconds"] = 0.
        adapted[name] = y
        start = perf_counter()
        stats[name] = diagnostics(x, y, correction)
        elapsed[name + "_diagnostic_seconds"] = perf_counter() - start
    start = perf_counter()
    metrics, predictions, result = evaluate_descriptors(replace(data, **adapted))
    scoring = perf_counter() - start
    elapsed["transform_seconds"] = elapsed["database_transform_seconds"] + elapsed["queries_transform_seconds"]
    elapsed["retrieval_seconds"] = metrics["retrieval_time_seconds"]
    elapsed["index_seconds"] = metrics["index_build_seconds"]
    elapsed["search_seconds"] = metrics["search_seconds"]
    elapsed["evaluation_seconds"] = elapsed["transform_seconds"] + scoring
    elapsed["with_diagnostics_seconds"] = (elapsed["evaluation_seconds"] +
        elapsed["database_diagnostic_seconds"] + elapsed["queries_diagnostic_seconds"])
    metrics["timing"] = elapsed
    return metrics, predictions, result, stats


def verify_models(entries, scratch):
    """Validate all nine identities and validation scores before any trained test inference."""
    validation = load_validation()
    metrics, _, _, original = measure(validation, None)
    val_reference = scores(read(ROOT / "val/baseline/metrics.json"))
    check(scores(metrics) == val_reference, "Frozen validation scores changed")
    factories, models = {}, {}
    for item in entries:
        revision = item["source_git_commit"]
        if revision not in factories:
            factories[revision] = adapter_source(item, scratch)
        model, row = load_frozen(item, factories[revision])
        metrics, _, _, stats = measure(validation, model)
        check(scores(metrics) == item["best_validation_metrics"], f"Validation mismatch {key(item)}")
        for field in ("descriptor_variance", "effective_rank", "scaled_residual_norm",
                      "residual_norm", "original_adapted_cosine"):
            check(np.isclose(stats["database"][field], row[field], atol=1e-6, rtol=1e-6),
                  f"Validation diagnostic mismatch {key(item)} {field}")
        models[key(item)] = model, stats
    print("All nine model identities, validation scores and diagnostics verified.", flush=True)
    return models, original, val_reference


def write_run(out, item, measured, val_stats, truth, common, reference):
    metrics, predictions, result, stats = measured
    identity = ({"architecture": "frozen", "seed": None, "trainable_parameters": 0}
                if item is None else item)
    metrics["adapter"] = identity
    metrics["changes"] = deltas(scores(metrics), reference)

    def extra(staged):
        put(staged / "descriptor_diagnostics.json", {"test_v1": stats, "validation": val_stats})
        put(staged / "provenance.json", {**common, "adapter": identity,
            "predictions_sha256": sha256_file(staged / "predictions.npz"),
            "per_query_sha256": sha256_file(staged / "per_query.csv")})

    write_results(out, metrics, predictions, result, truth, write_extra=extra)
    print(out.name if item is None else key(item), scores(metrics), flush=True)


def evaluate(output):
    check(not output.exists(), f"Use a new output directory, already exists: {output}")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    entries = load_plan()
    hashes = verify_inputs(entries)
    test = load_evaluation_data()
    near, cells = verify_test(test)
    common = {"frozen_plan_sha256": PLAN_SHA, "cache_sha256": hashes,
              "m05_report_sha256": sha256_file(M05), "torch_threads": torch.get_num_threads(),
              "device": "cpu", "dtype": "float32", "batch_size": 256, "faiss_threads": FAISS_THREADS,
              "evaluator_sha256": sha256_file(Path(__file__)), "test_manifest_sha256": TEST_SHA,
              "cosplace_checkpoint_sha256": test.model["checkpoint_sha256"]}
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory() as sources, TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp)
        models, val_original, val_scores = verify_models(entries, Path(sources))
        common["validation_baseline"] = val_scores
        baseline = measure(test, None)
        verify_baseline(*baseline[:2])
        reference = scores(baseline[0])
        common["test_baseline"] = reference
        common["m04_ordered_predictions_and_distances_match"] = True
        write_run(stage / "baseline", None, baseline, val_original, test.truth, common, reference)
        for item in entries:
            model, val_stats = models[key(item)]
            measured = measure(test, model)
            write_run(stage / key(item), item, measured, val_stats, test.truth, common, reference)
        check(verify_inputs(load_plan()) == hashes, "Cache changed during evaluation")
        for item in entries:
            check(sha256_file(Path(item["checkpoint_path"])) == item["checkpoint_sha256"],
                  "Checkpoint changed during evaluation")
        put(stage / "evaluation.json", {**common, "near_queries": int(near.sum()),
            "spatial_cells": len(np.unique(cells, axis=0)), "runs": [key(e) for e in entries]})
        check(not output.exists(), "Output directory appeared during evaluation")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    evaluate(parser.parse_args().output)
