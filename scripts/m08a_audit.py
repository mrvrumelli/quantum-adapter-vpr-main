"""Re-score the original checkpoints from one isolated M08-A source checkout."""

import argparse
import csv
import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import torch

from cosplace_vpr import adapters
from cosplace_vpr.evaluate import evaluate_descriptors
from cosplace_vpr.train_val import load_validation
from cosplace_vpr.training import TrainConfig, load_checkpoint, seed_all, validate_adapter

ROOT = Path("results/sf_xl/small/classical")
SCORES = ("recall_1", "recall_5", "recall_10", "recall_20", "mrr_20")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def scores(row):
    return {key: row[key] for key in SCORES}


def verify_history(directory, history, summary, cfg, baseline):
    metrics = read(directory / "validation_metrics.json")
    with (directory / "training_history.csv").open(newline="") as stream:
        logged = list(csv.DictReader(stream))
    last = history[-1]["epoch"]
    check(len(metrics) == len(history) == len(logged) == last + 1, "Missing epochs")
    check(history[0]["weight_norm"] == 0 and history[0]["max_descriptor_change"] <= 1e-6
          and scores(history[0]) == baseline, "Initialization mismatch")
    best = 0
    for epoch, row in enumerate(history):
        check(row["epoch"] == epoch and metrics[epoch] == {"epoch": epoch, **scores(row)},
              "Validation history mismatch")
        check(all(logged[epoch].get(key) == str(value) for key, value in row.items()),
              "CSV differs from checkpoint")
        check(all(math.isfinite(x) for x in row.values() if isinstance(x, float)),
              "Nonfinite measurement")
        if epoch:
            check(row["triplets"] == 59650 and row["steps"] == 234
                  and row["learning_rate"] == cfg.learning_rate, "Training schedule changed")
            if (row["recall_1"], row["mrr_20"]) > (history[best]["recall_1"], history[best]["mrr_20"]):
                best = epoch
        if epoch < last:
            check(epoch - best < cfg.patience, "Continued beyond early stopping")
    stopped = last - best == cfg.patience
    check((stopped or last == cfg.max_epochs) and last <= cfg.max_epochs
          and summary["status"] == ("early_stopped" if stopped else "max_epochs"),
          "Stopping policy mismatch")
    check(summary["best_epoch"] == best and summary["final_epoch"] == last
          and summary["initial"] == history[0] and summary["best"] == history[best]
          and summary["final"] == history[last], "Selection mismatch")
    for key in ("train_seconds", "validation_seconds"):
        check(summary[key] == sum(row.get(key, 0) for row in history), "Duration mismatch")


def audit(branch, seed, directory, original, validation, baseline, frozen_ranks):
    expected = original["experiments"][branch]
    config = read(directory / "config.json")
    common = original["common"]
    reference = {**common, "training": {**common["training"], "seed": seed}}
    for key in ("architecture", "module", "trainable_parameters", "git_commit"):
        reference[key] = expected[key]
    check(config == reference, f"Protocol mismatch in {directory}")
    cfg = TrainConfig(seed=seed)
    summary = read(directory / "summary.json")
    seed_all(seed)
    factory = getattr(adapters, config["architecture"])
    fresh = factory(alpha=cfg.alpha)
    check(sum(p.numel() for p in fresh.parameters() if p.requires_grad)
          == config["trainable_parameters"] and str(fresh) == config["module"]
          and all(torch.count_nonzero(p) == 0 for p in fresh.parameters()), "Architecture mismatch")
    initial, ranks = validate_adapter(fresh, validation, cfg)
    check(scores(initial) == baseline and np.array_equal(ranks, frozen_ranks), "Epoch zero mismatch")
    checkpoints = {}
    for kind in ("final", "best"):
        file = directory / f"{kind}_checkpoint.pt"
        sha = digest(file)
        if seed == 42:
            check(sha == expected["checkpoints"][kind]["sha256"], "Seed 42 checkpoint changed")
        model = factory(alpha=cfg.alpha)
        state = load_checkpoint(file, model)
        check(state["metadata"] == config and state["epoch"] == summary[kind]["epoch"]
              and state["best_epoch"] == summary["best_epoch"], "Checkpoint identity mismatch")
        if kind == "final":
            history = state["history"]
            verify_history(directory, history, summary, cfg, baseline)
        check(state["history"] == history[:state["epoch"] + 1], "Different checkpoint histories")
        check(all(torch.isfinite(p).all() for p in model.parameters()), "Nonfinite weights")
        replay, ranks = validate_adapter(model, validation, cfg)
        check(scores(replay) == scores(summary[kind]), f"Metric mismatch in {file}")
        check(len(ranks) == 7993 and digest(file) == sha, "Incomplete replay or changed checkpoint")
        checkpoints[kind] = {"path": str(file), "sha256": sha, "epoch": state["epoch"],
                             "metrics": scores(replay), "verified": True}
    print(branch, seed, "both checkpoints reproduced", checkpoints["best"]["metrics"], flush=True)
    return {"architecture": branch, "seed": seed, "directory": str(directory),
            "checkpoints": checkpoints, "history": history, "status": summary["status"],
            "best_first_ranks": ranks.tolist(),
            "sampling": read(directory / "sampling_diagnostics.json"),
            "files": {name: digest(directory / name) for name in (
                "summary.json", "config.json", "validation_metrics.json",
                "training_history.csv", "sampling_diagnostics.json")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("branch", choices=("global", "large", "small"))
    parser.add_argument("output", type=Path, help="Scratch directory outside tracked results")
    parser.add_argument("--paths", type=Path, help="Use the directories frozen in provenance.json")
    args = parser.parse_args()
    original = read(ROOT / "m08a/provenance.json")
    expected = original["experiments"][args.branch]
    src = Path(adapters.__file__).resolve().parent

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=src, text=True).strip()

    check(git("rev-parse", "HEAD") == expected["git_commit"] and not git("status", "--porcelain"),
          "Use a clean worktree at the recorded training revision")
    check(torch.get_num_threads() == 4, "Expected four PyTorch threads")
    val = load_validation()
    check(val.manifest_hash == original["common"]["validation_manifest_sha256"]
          and val.model["checkpoint_sha256"] == original["common"]["cosplace_checkpoint_sha256"],
          "Wrong validation data")
    metrics, _, frozen = evaluate_descriptors(val)
    recorded = read(ROOT.parent / "val/baseline/metrics.json")
    for k in ("recall_at_k", "mrr_at_20", "prepared_manifest_sha256"):
        check(metrics[k] == recorded[k], "Frozen reference changed")
    baseline = {f"recall_{k}": v["recall_percent"] for k, v in metrics["recall_at_k"].items()}
    baseline["mrr_20"] = metrics["mrr_at_20"]
    results = []
    for seed in (42, 123, 456):
        if args.paths:
            paths = [Path(r["directory"]) for r in read(args.paths)["runs"]
                     if (r["architecture"], r["seed"]) == (args.branch, seed)]
            directory, = paths
        elif seed == 42:
            directory = Path(expected["directory"])
        else:
            directory, = (ROOT / args.branch).glob(f"seed{seed}-*")
        check(directory.resolve().parent == (ROOT / args.branch).resolve(), "Unexpected run path")
        results.append(audit(args.branch, seed, directory, original, val, baseline, frozen.first_ranks))
    args.output.mkdir(exist_ok=True, parents=True)
    audit_data = {"baseline": baseline, "baseline_first_ranks": frozen.first_ranks.tolist(),
                  "runs": results}
    (args.output / f"{args.branch}.json").write_text(json.dumps(audit_data, allow_nan=False))


if __name__ == "__main__":
    main()
