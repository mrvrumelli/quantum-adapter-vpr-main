"""Audit the MLP study and compare selected models only on SF-XL Small Validation."""

import argparse
import csv
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median, stdev
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.stats import t
import torch

from cosplace_vpr.evaluate import evaluate_descriptors
from cosplace_vpr.extractor import sha256_file
from cosplace_vpr.mining import FrozenPool, epoch_loader, update_fingerprint
from cosplace_vpr.mlp import MODELS, seeded_mlp, verify_initialization
from cosplace_vpr.train_val import load_validation
from cosplace_vpr.training import (
    TrainConfig, descriptor_spread, load_checkpoint, select_epoch, validate_adapter,
)
from cosplace_vpr.triplets import TripletDataset
from scripts.m08a_plots import Chart, COLORS, PANELS, WIDTH, limits
from scripts.m09a_evaluate import (
    METRICS, PLAN_SHA, adapter_source, check, load_frozen, load_plan, scores,
)
from scripts.mlp_study import ARCHIVE, ROOT, SEEDS, check_draws, check_protocol, read, table

DIAGNOSTICS = ("effective_rank", "descriptor_variance", "original_adapted_cosine",
               "residual_norm", "scaled_residual_norm")
FIELDS = (*METRICS, "corrected", "broken", "train_loss", "active_ratio", *DIAGNOSTICS,
          "train_seconds", "validation_seconds", "adapter_ms", "retrieval_ms", "final_recall_1")
REPEATS = 7


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def changes(before, after):
    return {"corrected": int(((before != 1) & (after == 1)).sum()),
            "broken": int(((before == 1) & (after != 1)).sum())}


def verify_schedule(history, cfg):
    check(1 < len(history) <= cfg.max_epochs + 1, "Invalid run length")
    for e, row in enumerate(history):
        check(row["epoch"] == e, "Epoch gap")
        if e:
            check(row["triplets"] == 59650 and row["steps"] == 234
                  and row["learning_rate"] == cfg.learning_rate, "Training schedule changed")
        best, stop = select_epoch(history[:e+1], cfg.patience)
        check(not stop or e == len(history)-1, "Continued after stopping")
    check(stop or e == cfg.max_epochs, "Incomplete training")
    return best


def replay_extra_epochs(paired):
    """Rebuild draws if an MLP continues past the corresponding M08-A history."""
    known = {(int(r["seed"]), int(r["epoch"])) for r in table(ARCHIVE / "ordering_digests.csv")}
    extra = sorted(set(paired) - known)
    if extra:
        cfg = TrainConfig()
        data = TripletDataset()
        pool = FrozenPool.build(data, cfg.pool_size, cfg.margin)
        for seed, epoch in extra:
            data.seed = seed
            fingerprint = hashlib.sha256()
            for batch in epoch_loader(data, pool, epoch, cfg.batch_size):
                update_fingerprint(fingerprint, batch["indices"])
            check(fingerprint.hexdigest() == paired[seed, epoch], "Extra epoch replay failed")
    return extra


def verify_mlp(path, name, cfg, archive, val, frozen):
    config = read(path / "config.json")
    verified = read(path / "verified.json")
    summary = read(path / "summary.json")
    model = seeded_mlp(name, cfg.seed)
    check(config["architecture"] == type(model).__name__ and config["module"] == str(model)
          and config["trainable_parameters"] == sum(p.numel() for p in model.parameters())
          and config["initialization"]["parameters_sha256"] == verify_initialization(model, cfg.seed),
          "Unexpected architecture or initialization")
    original = archive["common"]
    check(config["training"] == dict(original["training"], seed=cfg.seed), "Optimizer changed")
    for key in ("mining", "train_manifest_sha256", "validation_manifest_sha256",
                "cosplace_checkpoint_sha256", "eligible_anchors", "validation_counts"):
        check(config[key] == original[key], f"Changed {key}")
    initial, ranks = validate_adapter(model, val, cfg)
    check(np.array_equal(ranks, frozen) and initial["max_descriptor_change"] <= 1e-6
          and all(initial[m] == archive["baseline"][m] for m in METRICS),
          "Initial model differs from frozen validation")
    for kind in ("final", "best"):
        file = path / f"{kind}_checkpoint.pt"
        check(sha256_file(file) == verified[kind + "_sha256"], "Checkpoint digest mismatch")
        state = load_checkpoint(file, model)
        if kind == "final":
            history = state["history"]
            selected = verify_schedule(history, cfg)
            check_draws(path, cfg.seed, history)
            check(summary["best"] == selected and summary["final"] == history[-1]
                  and summary["initial"] == history[0] and history[0]["weight_norm"] > 0
                  and all(history[0][m] == initial[m] for m in METRICS), "Run summary mismatch")
            for key in ("train_seconds", "validation_seconds"):
                check(summary[key] == sum(r.get(key, 0) for r in history), "Duration mismatch")
        check(state["metadata"] == config and state["epoch"] == summary[kind]["epoch"]
              and state["best_epoch"] == selected["epoch"] == summary["best_epoch"]
              and state["history"] == history[:state["epoch"]+1], "Checkpoint identity mismatch")
        replay, ranks = validate_adapter(model, val, cfg)
        replay.update(changes(frozen, ranks))
        check(all(replay[k] == summary[kind][k] for k in (*METRICS, "corrected", "broken")),
              f"{kind} checkpoint failed to reproduce validation")
    return model, history, ranks, dict(config=config, **verified, status=summary["status"])


@torch.inference_mode()
def benchmark(model, val, expected):
    """Time warm CPU inference over all cached descriptors separately from retrieval."""
    if model is not None:
        model.eval()

    def apply(rows):
        if model is None:
            return rows
        return torch.cat([model(x) for x in rows.split(TrainConfig().batch_size)])

    forward, retrieval = [], []
    for i in range(REPEATS + 1):
        start = perf_counter()
        db, q = apply(val.database), apply(val.queries)
        elapsed = (perf_counter() - start) * 1000
        if i:
            forward.append(elapsed)
        if i <= 3:
            metrics, _, result = evaluate_descriptors(replace(val, database=db, queries=q))
            check(np.array_equal(result.first_ranks, expected), "Inference and validation ranks differ")
            if i:
                retrieval.append(1000 * metrics["retrieval_time_seconds"])
    times = {"retrieval_ms": median(retrieval)}
    if model is not None:
        times["adapter_ms"] = median(forward)
    return times


def summarize(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["model"], {})[r["seed"]] = r
    for model, runs in groups.items():
        check(set(runs) == set(SEEDS), "Every adapter requires three seeds")
        for field in FIELDS:
            if not all(field in runs[s] for s in SEEDS):
                continue
            values = [runs[s][field] for s in SEEDS]
            stat = dict(model=model, metric=field, mean=mean(values), sd=stdev(values))
            if model.endswith("_mlp"):
                linear = groups[model.replace("_mlp", "_linear")]
                if all(field in linear[s] for s in SEEDS):
                    diffs = [runs[s][field] - linear[s][field] for s in SEEDS]
                    delta, sd = mean(diffs), stdev(diffs)
                    half = float(t.ppf(.975, len(SEEDS)-1)) * sd / math.sqrt(len(SEEDS))
                    stat.update(mlp_minus_linear=delta, paired_sd=sd,
                                paired_low=delta-half, paired_high=delta+half)
            yield stat


def linear_baseline(item, val, cfg, frozen, published, counts):
    path = Path(item["checkpoint_path"])
    name, seed = item["architecture"], item["seed"]
    row = dict(model=name + "_linear", seed=seed, parameters=item["trainable_parameters"],
               epoch=item["best_epoch"])
    logged = [r for r in published if r["architecture"] == name and int(r["seed"]) == seed]
    selected = logged[row["epoch"]]
    row.update({k: float(selected[k]) for k in (*METRICS, *DIAGNOSTICS, "train_loss", "active_ratio")})
    check(all(row[k] == item["best_validation_metrics"][k] for k in METRICS), "Archive mismatch")
    row.update(stop_epoch=int(logged[-1]["epoch"]), final_recall_1=float(logged[-1]["recall_1"]),
               train_seconds=sum(float(r["train_seconds"]) for r in logged[1:]),
               validation_seconds=sum(float(r["validation_seconds"]) for r in logged))
    count = next(r for r in counts if r["architecture"] == name and int(r["seed"]) == seed)
    row.update(corrected=int(count["corrected"]), broken=int(count["broken"]))
    if not path.is_file():
        print(f"Using published metrics only for {path}. No adapter timing or paired query counts.")
        return row, None
    with TemporaryDirectory() as tmp:
        model, _ = load_frozen(item, adapter_source(item, Path(tmp)))
    metrics, ranks = validate_adapter(model, val, cfg)
    metrics.update(changes(frozen, ranks))
    check(all(metrics[k] == row[k] for k in (*METRICS, "corrected", "broken")),
          "Linear checkpoint replay mismatch")
    row.update(benchmark(model, val, ranks))
    return row, ranks


def plot(out, architecture, logs, selected):
    """Reuse the M08-A SVG layout and seed colors for one model at a time."""
    chart = Chart(architecture.title() + " MLP  ·  SF-XL Small Validation",
                  "Dots mark selected epochs. Dashed lines show frozen scores. Each curve ends at early stopping.")
    end = max(row["epoch"] for row in logs)
    for i, (metric, title, digits) in enumerate((
        ("train_loss", "Train hinge loss", 5),
        ("recall_1", "Validation R@1 (%)", 3),
        ("mrr_20", "Validation MRR@20", 5),
    )):
        values = [r[metric] for r in logs if metric in r]
        y = chart.axes(i, title, limits(values), digits, "Epoch", logs[0].get(metric))
        left = PANELS[i]

        def x(epoch):
            return left + WIDTH * epoch / end

        stride = math.ceil(end / 6)
        for tick in [n for n in range(0, end, stride) if end-n >= stride*.6] + [end]:
            chart.text(x(tick), 395, tick)
        markers = []
        for seed, color in COLORS.items():
            series = [r for r in logs if r["seed"] == seed and metric in r]
            points = " ".join(f'{x(r["epoch"]):.2f},{y(r[metric]):.2f}' for r in series)
            chart.items.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2.5" '
                               f'fill="none" stroke-linejoin="round"><title>Seed {seed}</title></polyline>')
            for r in series:
                if r["epoch"] == selected[seed]:
                    markers.append((x(r["epoch"]), y(r[metric]), color,
                                    f'Seed {seed}, epoch {r["epoch"]}, {r[metric]:.6f}'))
        for marker in markers:
            chart.dot(*marker)
    chart.save(out / f"{architecture}.svg")


def report(root):
    out = root / "comparison"
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(4)
    cfg = TrainConfig()
    archive = check_protocol(cfg)
    entries = {(i["architecture"], i["seed"]): i for i in load_plan()}
    val = load_validation()
    metrics, _, reference = evaluate_descriptors(val)
    frozen = reference.first_ranks
    check(scores(metrics) == archive["baseline"], "Frozen validation scores changed")
    variance, rank = descriptor_spread(val.database)
    baseline = dict(model="frozen", parameters=0, **scores(metrics), corrected=0, broken=0,
                    effective_rank=rank, descriptor_variance=variance, original_adapted_cosine=1.,
                    residual_norm=0., scaled_residual_norm=0., **benchmark(None, val, frozen))
    published = table(ARCHIVE / "epoch_metrics.csv")
    counts = table(ARCHIVE / "query_level_analysis.csv")
    runs, logs, rows, sampling = [], [], [], []
    paired = {}
    for name in MODELS:
        for seed in SEEDS:
            cfg = TrainConfig(seed=seed)
            item = entries[name, seed]
            linear, ref = linear_baseline(item, val, cfg, frozen, published, counts)
            rows.append(linear)
            path = root / "runs" / name / f"seed{seed}"
            model, history, ranks, record = verify_mlp(path, name, cfg, archive, val, frozen)
            for r in history[1:]:
                key = (seed, r["epoch"])
                check(paired.setdefault(key, r["triplets_sha256"]) == r["triplets_sha256"],
                      "Draws differ across models")
            selected, _ = select_epoch(history, cfg.patience)
            identity = dict(model=name + "_mlp", seed=seed)
            logs.extend({**identity, **r} for r in history)
            runs.append(dict(**identity, **record, best_epoch=selected["epoch"],
                             linear_checkpoint_sha256=item["checkpoint_sha256"],
                             linear_replayed=ref is not None, adapter_commit=item["source_git_commit"]))
            sampling.append(dict(**identity, **read(path / "sampling_diagnostics.json")["semi-hard"]))
            row = dict(**identity, parameters=record["config"]["trainable_parameters"],
                       epoch=selected["epoch"], stop_epoch=history[-1]["epoch"],
                       final_recall_1=history[-1]["recall_1"],
                       train_seconds=sum(r.get("train_seconds", 0) for r in history),
                       validation_seconds=sum(r["validation_seconds"] for r in history),
                       **{k: selected[k] for k in (*METRICS, *DIAGNOSTICS, "corrected", "broken",
                                                   "train_loss", "active_ratio") if k in selected},
                       **benchmark(model, val, ranks))
            if ref is not None:
                row.update({k + "_vs_linear": v for k, v in changes(ref, ranks).items()})
            rows.append(row)
            print(name, seed, "selected", row["epoch"], "R@1", row["recall_1"], flush=True)
    extra = replay_extra_epochs(paired)
    stats = list(summarize(rows))
    out.mkdir(exist_ok=False)
    for filename, records in (("per_seed", [baseline, *rows]), ("aggregate", stats),
                              ("epochs", logs), ("sampling", sampling)):
        write_csv(out / f"{filename}.csv", records)
    for name in MODELS:
        plot(out, name, [r for r in logs if r["model"] == name + "_mlp"],
             {r["seed"]: r["epoch"] for r in rows if r["model"] == name + "_mlp"})
    with (out / "provenance.json").open("x") as stream:
        json.dump(dict(dataset=val.dataset, cache_sha256=archive["cache_sha256"],
                       archive_manifest_sha256=PLAN_SHA, frozen=baseline, runs=runs,
                       replayed_seed_epochs=extra, inference_repeats=REPEATS, retrieval_repeats=3,
                       selection="Maximum validation R@1 then MRR@20 then earliest including epoch 0"),
                  stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    report(parser.parse_args().root)
