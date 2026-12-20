"""Matched Small Linear and Small MLP ablations on M07 train and validation only."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import resource
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from cosplace_vpr.contrastive import contrastive_terms, geographic_masks, grouped_indices, validate_groups
from cosplace_vpr.evaluate import evaluate_descriptors
from cosplace_vpr.extractor import sha256_file
from cosplace_vpr.mining import FrozenPool
from cosplace_vpr.mlp import seeded_mlp, verify_initialization
from cosplace_vpr.training import (
    TrainConfig, _save_epoch, _vector, describe_run, seed_all, select_epoch, validate_adapter,
)
from cosplace_vpr.train_val import load_validation
from cosplace_vpr.triplets import TripletDataset
from scripts.m09a_evaluate import adapter_source, check_architecture, load_plan, scores
from scripts.mlp_report import changes
from scripts.mlp_study import ARCHIVE, SEEDS, check_protocol, read, table

ROOT = Path("results/sf_xl/small/contrastive_loss_study")
MLP = ROOT.parent / "mlp_study"
ARMS = {"B": (1, 1), "C": (4, 1), "D": (4, 4)}
MODELS = ("linear", "mlp")
TEMPS = (.07, .1, .2)
PILOT_EPOCHS = 3


def save(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def peak_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


def fingerprint(ids):
    return hashlib.sha256(ids.numpy().astype("<i8", copy=False).tobytes()).hexdigest()


class Schedule:
    """One nested train-only schedule per seed, shared unchanged by all comparisons."""

    def __init__(self, root, cfg):
        archive = check_protocol(cfg)
        self.cfg = cfg
        self.manifest = archive["common"]["train_manifest_sha256"]
        self.folder = root / "schedules" / str(cfg.seed)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.data = TripletDataset(seed=cfg.seed)
        self.pool = None
        self.orders = {int(r["epoch"]): r["triplets_sha256"]
                       for r in table(ARCHIVE / "ordering_digests.csv") if int(r["seed"]) == cfg.seed}
        for row in table(MLP / "comparison/epochs.csv"):
            if row["model"] == "small_mlp" and int(row["seed"]) == cfg.seed and int(row["epoch"]):
                e = int(row["epoch"])
                if self.orders.setdefault(e, row["triplets_sha256"]) != row["triplets_sha256"]:
                    raise ValueError("Archived linear and MLP draws disagree")

    def get(self, epoch):
        path = self.folder / f"{epoch}.npy"
        info = path.with_suffix(".json")
        if not path.exists():
            start = perf_counter()
            cfg = self.cfg
            if self.pool is None:
                self.pool = FrozenPool.build(self.data, cfg.pool_size, cfg.margin)
            build = perf_counter() - start
            groups, mined = grouped_indices(self.data, self.pool, epoch, cfg.batch_size)
            meta = dict(seed=cfg.seed, epoch=epoch, train_manifest=self.manifest,
                        groups_sha256=fingerprint(groups), first_triplets_sha256=fingerprint(groups[:, [0, 1, 5]]),
                        extra_mined=mined, first_fallback=self.pool.stats()["fallback_count"],
                        build_seconds=build, sampling_seconds=perf_counter()-start-build,
                        peak_mib=peak_mib())
            with path.open("xb") as stream:
                np.save(stream, groups.numpy())
            save(info, meta)
        else:
            groups = torch.from_numpy(np.load(path, allow_pickle=False))
            meta = read(info)
        first = fingerprint(groups[:, [0, 1, 5]])
        if (groups.shape != (len(self.data), 9) or meta["train_manifest"] != self.manifest
                or (meta["seed"], meta["epoch"]) != (self.cfg.seed, epoch)
                or fingerprint(groups) != meta["groups_sha256"] or first != meta["first_triplets_sha256"]
                or self.orders.get(epoch, first) != first
                or not np.array_equal(np.sort(groups[:, 0].numpy()), self.data.geography.eligible)):
            raise ValueError("Mismatched or corrupted epoch draws")
        validate_groups(groups, self.data.geography, 4)
        return groups, meta


def fresh_model(name, seed):
    if name == "mlp":
        model = seeded_mlp("small", seed)
        return model, {"initial_sha256": verify_initialization(model, seed)}
    if name != "linear":
        raise ValueError(name)
    item = next(i for i in load_plan() if i["architecture"] == "small" and i["seed"] == seed)
    with TemporaryDirectory() as tmp:
        model = adapter_source(item, Path(tmp))(alpha=.1)
    check_architecture(model, item)
    if any(torch.count_nonzero(p) for p in model.parameters()):
        raise ValueError("Expected the original zero-initialized Small Linear")
    return model, {"adapter_commit": item["source_git_commit"]}


def train_epoch(model, optimizer, data, ids, pc, temperature, cfg, epoch):
    """Update using only the explicitly sampled group of each anchor."""
    start = perf_counter()
    seed_all(cfg.seed + epoch)
    model.train()
    params = list(model.parameters())
    initial = previous = _vector(params)
    validate_groups(ids, data.geography, pc)
    positive, negative = geographic_masks(ids, data.geography.utms)
    nc = ids.size(1) - 1 - pc
    for mask, counts, requested in ((positive, data.geography.positive_counts, pc),
                                     (negative, data.geography.negative_counts, nc)):
        if not np.array_equal(mask.sum(1).numpy(), np.minimum(counts[ids[:, 0].numpy()], requested)):
            raise ValueError("Duplicate row when distinct geographic candidates were available")
    totals = torch.zeros(3, dtype=torch.float64)
    steps = zero_grad = zero_update = 0
    grad_sum = update_sum = 0.
    for offset in range(0, len(ids), cfg.batch_size):
        batch = slice(offset, offset+cfg.batch_size)
        index = ids[batch]
        optimizer.zero_grad(set_to_none=True)
        z = model(data.descriptors[index.flatten()]).view(*index.shape, -1)
        terms = contrastive_terms(z, positive[batch], negative[batch], temperature)
        loss = terms[0].mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite mean loss")
        loss.backward()
        if any(p.grad is None for p in params):
            raise RuntimeError("Missing gradient")
        grad = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in params])).item()
        if not math.isfinite(grad):
            raise FloatingPointError("Nonfinite gradient before step")
        optimizer.step()
        current = _vector(params)
        update = (current - previous).norm().item()
        if not math.isfinite(update):
            raise FloatingPointError("Nonfinite update")
        previous = current
        zero_grad += grad == 0
        zero_update += update == 0
        grad_sum += grad
        update_sum += update
        steps += 1
        totals += torch.stack([x.detach().double().sum() for x in terms])
    avg, pos, neg = (totals / len(ids)).tolist()
    return dict(epoch=epoch, train_loss=avg, steps=steps, anchors=len(ids),
                sampled_positives=len(ids)*pc, sampled_negatives=len(ids)*nc,
                valid_positives=int(positive.sum()), valid_negatives=int(negative.sum()),
                temperature=temperature, positive_similarity=pos, negative_similarity=neg,
                similarity_gap=pos-neg, gradient_norm=grad_sum/steps, mean_step_update=update_sum/steps,
                parameter_update_norm=(current-initial).norm().item(), weight_norm=current.norm().item(),
                zero_gradient_steps=zero_grad, zero_update_steps=zero_update, nonfinite_steps=0,
                draws_sha256=fingerprint(ids), train_seconds=perf_counter()-start)


@dataclass(frozen=True)
class Spec:
    model: str
    arm: str
    temperature: float
    pilot: bool = False

    def path(self, root, seed):
        stage = f"pilot/t{self.temperature}" if self.pilot else "full"
        return root / "runs" / stage / self.arm / self.model / f"seed{seed}"


class Run:
    def __init__(self, spec, cfg, directory, schedule, val, baseline, ranks):
        self.spec, self.directory = spec, directory
        directory.mkdir(parents=True, exist_ok=False)
        seed_all(cfg.seed)
        model, origin = fresh_model(spec.model, cfg.seed)
        self.model = model
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                                           weight_decay=cfg.weight_decay)
        self.meta = describe_run(model, cfg, schedule.manifest, val, torch.device("cpu"))
        self.meta["mining"]["margin"] = self.meta["training"].pop("margin")
        pc, nc = ARMS[spec.arm]
        self.meta.update(**origin, arm=spec.arm, pilot=spec.pilot, temperature=spec.temperature,
                         objective="SupCon Eq. 2, anchor-local, positive-averaged",
                         positives=pc, negatives=nc, pilot_epochs=PILOT_EPOCHS if spec.pilot else None)
        save(directory / "config.json", self.meta)
        metrics, initial = validate_adapter(model, val, cfg)
        if (metrics["max_descriptor_change"] > 1e-6 or not np.array_equal(initial, ranks)
                or any(metrics[k] != v for k, v in baseline.items())):
            raise ValueError("Initialization differs from frozen validation")
        self.history = [dict(epoch=0, **metrics, weight_norm=_vector(model.parameters()).norm().item(),
                             corrected=0, broken=0, warnings=[])]
        self.persist("running")

    def persist(self, status):
        _save_epoch(self.directory, self.model, self.optimizer, self.meta, self.history, status)

    def advance(self, groups, schedule, epoch, cfg, data, val, ranks):
        pc, nc = ARMS[self.spec.arm]
        ids = torch.cat((groups[:, :pc+1], groups[:, 5:5+nc]), dim=1)
        try:
            row = train_epoch(self.model, self.optimizer, data, ids, pc, self.spec.temperature, cfg, epoch)
            metrics, adapted = validate_adapter(self.model, val, cfg)
        except (FloatingPointError, RuntimeError, ValueError) as error:
            save(self.directory / "failure.json", dict(epoch=epoch, error=str(error)))
            raise
        row.update(**metrics, **changes(ranks, adapted), warnings=[], process_peak_mib=peak_mib(),
                   first_triplets_sha256=schedule["first_triplets_sha256"])
        if row["zero_gradient_steps"]:
            row["warnings"].append("zero gradient")
        if row["recall_1"] < self.history[0]["recall_1"]:
            row["warnings"].append("R@1 below frozen")
        self.history.append(row)
        _, stop = select_epoch(self.history, cfg.patience)
        status = "running"
        if self.spec.pilot and epoch == PILOT_EPOCHS:
            status = "pilot_complete"
        elif stop:
            status = "early_stopped"
        elif epoch == cfg.max_epochs:
            status = "max_epochs"
        self.persist(status)
        if status != "running":
            save(self.directory / "verified.json", {kind: sha256_file(self.directory / f"{kind}_checkpoint.pt")
                                                   for kind in ("best", "final")})
        return status == "running"


def select_temperature(root):
    records = []
    for temp in TEMPS:
        summaries = [read(Spec(m, "C", temp, True).path(root, 42) / "summary.json") for m in MODELS]
        if any(s["status"] != "pilot_complete" or s["final_epoch"] != PILOT_EPOCHS for s in summaries):
            raise ValueError("Incomplete pilot")
        records.append(dict(temperature=temp, **{k: sum(s["best"][k] for s in summaries)/len(MODELS)
                                                for k in ("recall_1", "mrr_20")}))
    winner = max(records, key=lambda x: (x["recall_1"], x["mrr_20"], -x["temperature"]))
    return dict(seed=42, arm="C", epochs=PILOT_EPOCHS, scores=records, temperature=winner["temperature"],
                rule="Maximize mean selected validation R@1 over both adapters, then mean MRR@20, then smaller T")


def run(root, seed, pilot):
    torch.set_num_threads(4)
    cfg = TrainConfig(seed=seed)
    if pilot:
        specs = [Spec(m, "C", t, True) for t in TEMPS for m in MODELS]
    else:
        selection = read(root / "selection.json")
        if selection != select_temperature(root):
            raise ValueError("Pilot selection changed")
        specs = [Spec(m, arm, selection["temperature"]) for arm in ARMS for m in MODELS]
    paths = [s.path(root, seed) for s in specs]
    if any(p.exists() for p in paths):
        raise FileExistsError("Use a fresh study root or a different seed")
    schedule = Schedule(root, cfg)
    val = load_validation()
    metrics, _, reference = evaluate_descriptors(val)
    baseline = scores(metrics)
    if baseline != read(ARCHIVE / "provenance.json")["baseline"]:
        raise ValueError("Changed validation baseline")
    ranks = reference.first_ranks
    active = [Run(s, cfg, p, schedule, val, baseline, ranks) for s, p in zip(specs, paths)]
    for epoch in range(1, cfg.max_epochs+1):
        groups, meta = schedule.get(epoch)
        active = [job for job in active if job.advance(groups, meta, epoch, cfg, schedule.data, val, ranks)]
        print(f"Seed {seed}, epoch {epoch}, {len(active)} runs remaining", flush=True)
        if not active:
            break
    if pilot:
        selection = select_temperature(root)
        save(root / "selection.json", selection)
        print(selection)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--pilot", action="store_true")
    choice.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    run(args.root, args.seed or 42, args.pilot)
