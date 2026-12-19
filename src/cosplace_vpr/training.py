"""Train a supplied residual adapter exclusively on the two M07 development caches."""

import csv
import hashlib
import json
import math
import os
import platform
import random
import subprocess
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .evaluate import EvaluationData, evaluate_descriptors
from .extractor import resolve_device, sha256_file
from .mining import FrozenPool, compare_sampling, cosine_terms, epoch_loader, update_fingerprint
from .mlp import MODELS as MLP_MODELS, verify_initialization
from .train_val import TRAIN_CACHE, VAL, VAL_CACHE, load_validation
from .triplets import TripletDataset


@dataclass(frozen=True)
class TrainConfig:
    strategy: str = "semi-hard"
    pool_size: int = 128
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    margin: float = 0.2
    alpha: float = 0.1
    batch_size: int = 256
    max_epochs: int = 30
    patience: int = 5
    seed: int = 42
    device: str = "cpu"

    def __post_init__(self):
        if self.strategy not in ("random", "semi-hard"):
            raise ValueError("Choose random or semi-hard sampling")
        if min(self.pool_size, self.batch_size, self.max_epochs, self.patience) <= 0:
            raise ValueError("Pool, batch, epoch and patience settings must be positive")
        if not (0 <= self.seed < 2**32 and 0 < self.margin < math.inf
                and 0 < self.learning_rate < math.inf and 0 <= self.weight_decay < math.inf
                and math.isfinite(self.alpha)):
            raise ValueError("Invalid training configuration")


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def describe_run(model, cfg, train_hash, validation, device):
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {
        "git_commit": commit, "architecture": type(model).__name__, "module": str(model),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "training": {**asdict(cfg), "optimizer": "AdamW", "dtype": "float32",
                     "num_workers": 0, "drop_last": False, "shuffle": True},
        "mining": {"strategy": cfg.strategy, "pool_size": cfg.pool_size, "positive_radius_m": 25,
                   "negative_min_distance_m": 50, "index": "faiss.IndexFlatIP, frozen train only",
                   "fallback": "uniform geographic negative", "faiss_threads": 1},
        "train_manifest_sha256": train_hash, "validation_manifest_sha256": validation.manifest_hash,
        "cosplace_checkpoint_sha256": validation.model["checkpoint_sha256"],
        "software": {"python": platform.python_version(), **{
            pkg: version(pkg) for pkg in ("torch", "numpy", "scipy", "scikit-learn", "faiss-cpu")}},
        "hardware": {
            "platform": platform.platform(), "machine": platform.machine(), "cpu_count": os.cpu_count(),
            "device": str(device), "torch_threads": torch.get_num_threads(),
            "cuda_available": torch.cuda.is_available(), "mps_available": torch.backends.mps.is_available(),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        },
    }


def descriptor_spread(rows: torch.Tensor) -> tuple[float, float]:
    """Population variance per coordinate and entropy rank of the centered covariance."""
    x = rows.detach().cpu().double()
    x = x - x.mean(0)
    covariance = x.T @ x / len(x)
    variance = covariance.diag().mean().item()
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0)
    positive = eigenvalues[eigenvalues > 0]
    if not len(positive):
        return variance, 0.0
    p = positive / positive.sum()
    return variance, float(torch.exp(-(p * p.log()).sum()))


def _scores(metrics):
    return {**{f"recall_{k}": row["recall_percent"] for k, row in metrics["recall_at_k"].items()},
            "mrr_20": metrics["mrr_at_20"]}


def selection_key(row):
    return row["recall_1"], row["mrr_20"]


def select_epoch(history, patience):
    """max retains the earliest row when both unrounded scores tie."""
    best = max(history, key=selection_key)
    return best, history[-1]["epoch"] - best["epoch"] >= patience


@torch.inference_mode()
def validate_adapter(model: nn.Module, data: EvaluationData, cfg: TrainConfig):
    """Measure residual diagnostics on the validation database and score every query."""
    if data.dataset != VAL:
        raise ValueError("Expected Small Validation for checkpoint selection")
    model.eval()
    start = perf_counter()
    device = next(model.parameters()).device
    norms, scaled, cosine = [], [], []
    max_change = 0.0

    def transform(rows, measure):
        nonlocal max_change
        outputs = []
        for batch in rows.split(cfg.batch_size):
            x = batch.to(device)
            if measure:
                y, details = model(x, return_diagnostics=True)
                correction = details["residual"]
                norms.append(correction.norm(dim=1).cpu())
                scaled.append((cfg.alpha * correction).norm(dim=1).cpu())
                cosine.append((x * y).sum(dim=1).cpu())
            else:
                y = model(x)
            outputs.append(y.cpu())
        adapted = torch.cat(outputs)
        if not torch.isfinite(adapted).all():
            raise FloatingPointError("Nonfinite validation descriptors")
        max_change = max(max_change, (adapted - rows).abs().max().item())
        return adapted

    db = transform(data.database, True)
    q = transform(data.queries, False)
    metrics, _, scores = evaluate_descriptors(replace(data, database=db, queries=q))
    variance, rank = descriptor_spread(db)
    report = {
        **_scores(metrics), "residual_norm": torch.cat(norms).mean().item(),
        "scaled_residual_norm": torch.cat(scaled).mean().item(),
        "original_adapted_cosine": torch.cat(cosine).mean().item(),
        "descriptor_variance": variance, "effective_rank": rank,
        "max_descriptor_change": max_change, "validation_seconds": perf_counter() - start,
    }
    return report, scores.first_ranks


def _vector(parameters):
    return torch.nn.utils.parameters_to_vector([p.detach() for p in parameters])


def train_epoch(model, dataset, optimizer, selector, epoch, cfg):
    start = perf_counter()
    seed_all(cfg.seed + epoch)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    start_weights = previous = _vector(params)
    digest = hashlib.sha256()
    n = steps = zero_gradients = zero_updates = 0
    loss_sum = pos_sum = neg_sum = active = grad_sum = update_sum = 0.0
    for batch in epoch_loader(dataset, selector, epoch, cfg.batch_size):
        update_fingerprint(digest, batch["indices"])
        inputs = torch.cat([batch[key] for key in ("anchor", "positive", "negative")])
        optimizer.zero_grad(set_to_none=True)
        a, p, neg = model(inputs.to(params[0].device)).chunk(3)
        losses, pos, negative = cosine_terms(a, p, neg, cfg.margin)
        loss = losses.mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, step {steps}")
        loss.backward()
        if any(p.grad is None for p in params):
            raise RuntimeError("Missing gradient for a trainable adapter parameter")
        grad = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in params])).item()
        if not math.isfinite(grad):
            raise FloatingPointError(f"Nonfinite gradient at epoch {epoch}, step {steps}")
        optimizer.step()
        current = _vector(params)
        update = (current - previous).norm().item()
        if not math.isfinite(update):
            raise FloatingPointError(f"Nonfinite update at epoch {epoch}, step {steps}")
        previous = current
        zero_gradients += grad == 0
        zero_updates += update == 0
        grad_sum += grad
        update_sum += update
        steps += 1
        n += len(losses)
        loss_sum += losses.detach().sum().item()
        pos_sum += pos.detach().sum().item()
        neg_sum += negative.detach().sum().item()
        active += (losses.detach() > 0).sum().item()
    if n != len(dataset):
        raise RuntimeError("Missing eligible anchors")
    return {
        "triplets": n, "steps": steps, "triplets_sha256": digest.hexdigest(),
        "train_loss": loss_sum / n, "active_ratio": active / n,
        "positive_similarity": pos_sum / n, "negative_similarity": neg_sum / n,
        "gradient_norm": grad_sum / steps, "zero_gradient_batches": zero_gradients,
        "zero_update_batches": zero_updates, "mean_step_update": update_sum / steps,
        "parameter_update_norm": (current - start_weights).norm().item(),
        "weight_norm": current.norm().item(), "train_seconds": perf_counter() - start,
        "learning_rate": optimizer.param_groups[0]["lr"],
        **(selector.stats() if selector is not None else {}),
    }


def warnings_for(row, baseline):
    if any(isinstance(v, float) and not math.isfinite(v) for v in row.values()):
        raise FloatingPointError("Nonfinite epoch statistic")
    flags = []
    if row["descriptor_variance"] < 1e-8 or row["effective_rank"] < 2:
        flags.append("possible collapse")
    if row["scaled_residual_norm"] > 1:
        flags.append("scaled correction exceeds input norm")
    if selection_key(row) < selection_key(baseline):
        flags.append("validation below initialization")
    if row["epoch"]:
        if row["gradient_norm"] < 1e-10:
            flags.append("vanishing gradients")
        if row["parameter_update_norm"] == 0:
            flags.append("zero epoch update")
        if row["active_ratio"] < 0.01:
            flags.append("under 1% active")
        for field in ("zero_gradient_batches", "zero_update_batches"):
            if row[field]:
                flags.append(f"{field}={row[field]}")
    return flags


def _write_json(path: Path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _save_epoch(directory, model, optimizer, metadata, history, status):
    row = history[-1]
    best, _ = select_epoch(history, metadata["training"]["patience"])
    state = {"epoch": row["epoch"], "model": model.state_dict(), "optimizer": optimizer.state_dict(),
             "history": history, "metadata": metadata, "status": status, "best_epoch": best["epoch"]}
    summary = {
        "status": status, "best_epoch": best["epoch"], "final_epoch": row["epoch"],
        "improved_over_epoch_zero": best["epoch"] != 0,
        "best_recall_1_delta_pp": best["recall_1"] - history[0]["recall_1"],
        "train_seconds": sum(r.get("train_seconds", 0) for r in history),
        "validation_seconds": sum(r["validation_seconds"] for r in history),
        "initial": history[0], "best": best, "final": row,
        "warnings": {str(r["epoch"]): r["warnings"] for r in history if r["warnings"]},
    }
    with TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp)
        torch.save(state, stage / "final_checkpoint.pt")
        if best["epoch"] == row["epoch"]:
            torch.save(state, stage / "best_checkpoint.pt")
        _write_json(stage / "summary.json", summary)
        _write_json(stage / "validation_metrics.json", [
            {k: r[k] for k in ("epoch", "recall_1", "recall_5", "recall_10", "recall_20", "mrr_20")}
            for r in history
        ])
        fields = list(dict.fromkeys(k for r in history for k in r))
        with (stage / "training_history.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(history)
        for path in stage.iterdir():
            if path.name != "final_checkpoint.pt":
                path.replace(directory / path.name)
        (stage / "final_checkpoint.pt").replace(directory / "final_checkpoint.pt")
    print(f"Epoch {row['epoch']:02d} | R@1 {row['recall_1']:.5f} | MRR {row['mrr_20']:.7f} | "
          f"loss {row.get('train_loss', 0):.6g} | grad {row.get('gradient_norm', 0):.5g} | "
          f"update {row.get('parameter_update_norm', 0):.5g} | best {best['epoch']} | "
          f"{status} {row['warnings']}", flush=True)
    return summary


def load_checkpoint(path, model, optimizer=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
    return state


def fit(model: nn.Module, directory: Path, cfg: TrainConfig, *, train_dir=TRAIN_CACHE,
        val_dir=VAL_CACHE, pilot=False, resume=False):
    """Run a fresh experiment or continue the last committed epoch of a paused run."""
    directory = Path(directory)
    for path in (train_dir, val_dir, directory):
        parts = Path(path).expanduser().resolve().parts
        if any(part.lower() in {"test", "test_v1", "queries_v1"} for part in parts):
            raise ValueError("Test V1 paths are reserved")
    if not resume:
        directory.mkdir(parents=True, exist_ok=False)
    if cfg.device.startswith("cuda"):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = resolve_device(cfg.device)
    seed_all(cfg.seed)
    model.to(device=device, dtype=torch.float32)
    parameters = [p for p in model.parameters() if p.requires_grad]
    is_mlp = type(model) in MLP_MODELS.values()
    if is_mlp:
        initial_digest = verify_initialization(model, cfg.seed)
    elif not parameters or any(torch.count_nonzero(p) for p in parameters):
        raise ValueError("Supply a fresh zero-initialized adapter")
    if getattr(model, "alpha", cfg.alpha) != cfg.alpha:
        raise ValueError("Adapter and training residual scales disagree")
    optimizer = torch.optim.AdamW(parameters, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    train_manifest = Path(train_dir) / "manifest.json"
    train_hash = sha256_file(train_manifest)
    training = TripletDataset(train_dir, seed=cfg.seed, positive_radius=25, negative_min_distance=50)
    if sha256_file(train_manifest) != train_hash:
        raise ValueError("Training manifest changed while loading")
    val = load_validation(val_dir)
    metadata = describe_run(model, cfg, train_hash, val, device)
    if is_mlp:
        metadata["initialization"] = {"fc1": "seeded torch.nn.Linear default", "fc2": "zeros",
                                      "parameters_sha256": initial_digest}
    metadata["eligible_anchors"] = len(training)
    metadata["directed_positive_pairs"] = int(training.geography.positive_counts.sum())
    metadata["validation_counts"] = [len(val.database), len(val.queries), len(val.truth.indices)]
    if resume:
        state = load_checkpoint(directory / "final_checkpoint.pt", model, optimizer)
        if state["status"] not in ("running", "paused"):
            raise ValueError("This run has already finished")
        if state["metadata"] != metadata:
            raise ValueError("Resume requires the original code, configuration, caches and hardware")
        history = state["history"]
        diagnostics = json.loads((directory / "sampling_diagnostics.json").read_text())
        if is_mlp:
            _, _, truth = evaluate_descriptors(val)
    else:
        _write_json(directory / "config.json", metadata)
        print(f"Run directory {directory}", flush=True)
        reference, _, truth = evaluate_descriptors(val)
        metrics, ranks = validate_adapter(model, val, cfg)
        if (metrics["max_descriptor_change"] > 1e-6 or not np.array_equal(ranks, truth.first_ranks)
                or _scores(reference) != {key: metrics[key] for key in _scores(reference)}):
            raise ValueError("Epoch 0 failed validation baseline equivalence")
        initial = {"epoch": 0, "weight_norm": _vector(parameters).norm().item(), **metrics}
        if is_mlp:
            initial.update(corrected=0, broken=0)
        initial["warnings"] = warnings_for(initial, initial)
        history = [initial]

    pool = None
    if not resume or cfg.strategy == "semi-hard":
        pool = FrozenPool.build(training, cfg.pool_size, cfg.margin)
    selector = pool if cfg.strategy == "semi-hard" else None
    if not resume:
        diagnostics = compare_sampling(training, pool, cfg.batch_size)
        _write_json(directory / "sampling_diagnostics.json", diagnostics)
        _save_epoch(directory, model, optimizer, metadata, history, "running")

    for epoch in range(history[-1]["epoch"] + 1, cfg.max_epochs + 1):
        try:
            row = train_epoch(model, training, optimizer, selector, epoch, cfg)
            if epoch == 1 and row["triplets_sha256"] != diagnostics[cfg.strategy]["triplets_sha256"]:
                raise RuntimeError("Training order differs from the frozen pilot")
            metrics, ranks = validate_adapter(model, val, cfg)
            if is_mlp:
                before, after = truth.first_ranks == 1, ranks == 1
                row.update(corrected=int((~before & after).sum()), broken=int((before & ~after).sum()))
            row.update(epoch=epoch, **metrics)
            row["warnings"] = warnings_for(row, history[0])
        except (FloatingPointError, ValueError, RuntimeError) as exc:
            _write_json(directory / "failure.json", {"epoch": epoch, "error": str(exc)})
            raise
        history.append(row)
        _, stop = select_epoch(history, cfg.patience)
        status = "running"
        if stop:
            status = "early_stopped"
        elif epoch == cfg.max_epochs:
            status = "max_epochs"
        elif pilot and epoch == 1:
            status = "paused"
        summary = _save_epoch(directory, model, optimizer, metadata, history, status)
        if status != "running":
            return summary
