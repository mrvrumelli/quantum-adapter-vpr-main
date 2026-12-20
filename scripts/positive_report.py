"""Verify Small Linear checkpoints, ordered schedules and paired validation results."""

import argparse
import math
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import t
import torch

from cosplace_vpr.evaluate import evaluate_descriptors
from cosplace_vpr.extractor import sha256_file
from cosplace_vpr.train_val import load_validation
from cosplace_vpr.training import (
    TrainConfig, descriptor_spread, load_checkpoint, select_epoch, validate_adapter,
)
from scripts.m08a_plots import Chart, COLORS, PANELS, WIDTH, limits
from scripts.m09a_evaluate import (
    METRICS, PLAN_SHA, adapter_source, check, check_architecture, scores,
)
from scripts.mlp_report import (
    DIAGNOSTICS, benchmark, changes, linear_baseline, verify_schedule, write_csv,
)
from scripts.mlp_study import ARCHIVE, SEEDS, check_protocol, read, table
from scripts.positive_audit import ROOT, save_json
from scripts.positive_study import small_item

POLICIES = ("A", "B", "C")
EXPOSURE = ("mean_frozen_cosine", "mean_distance_m")
TRAIN = ("train_loss", "active_ratio", "gradient_norm", "positive_similarity", "negative_similarity")
COUNTS = tuple(f"{source}_{level}" for source in ("mined", "fallback")
               for level in ("semi", "easy", "hard"))
DISTRIBUTIONS = (("rank", 9), ("geo_rank", 9), ("decile", 10))


def interval(values):
    avg, sd = mean(values), stdev(values)
    half = float(t.ppf(.975, len(values)-1)) * sd / math.sqrt(len(values))
    return dict(mean=avg, sd=sd, low95=avg-half, high95=avg+half)


def comparisons(rows, frozen):
    by_key = {(r["policy"], r["seed"]): r for r in rows}
    check(len(by_key) == len(rows) == len(POLICIES)*len(SEEDS), "Unexpected runs")
    aggregate, paired = [], []
    for p in POLICIES:
        runs = [by_key[p, s] for s in SEEDS]
        for field in runs[0]:
            if field in ("policy", "seed") or not all(field in r for r in runs):
                continue
            values = [r[field] for r in runs]
            result = dict(policy=p, metric=field, **interval(values))
            if field in frozen:
                result["minus_frozen"] = mean(values) - frozen[field]
            if p != "A" and all(field in by_key["A", s] for s in SEEDS):
                diffs = [by_key[p, s][field] - by_key["A", s][field] for s in SEEDS]
                paired.append(dict(policy=p, metric=field,
                                   **{f"delta_{s}": d for s,d in zip(SEEDS, diffs)},
                                   **interval(diffs), positive_deltas=sum(v > 0 for v in diffs)))
            aggregate.append(result)
    return aggregate, paired


def mixture_gate(paired):
    diffs = {(r["policy"], r["metric"]): r for r in paired}
    eligible = [p for p in ("B", "C") if diffs[p, "recall_1"]["positive_deltas"] >= 2
                and diffs[p, "recall_1"]["mean"] > 0
                and all(diffs[p, m]["mean"] >= 0 for m in ("recall_5", "recall_10", "mrr_20"))]
    return max(eligible, key=lambda p: (diffs[p, "recall_1"]["mean"], diffs[p, "mrr_20"]["mean"]),
               default=None)


def verify_run(folder, p, item, cfg, audit, val, frozen):
    with TemporaryDirectory() as tmp:
        model = adapter_source(item, Path(tmp))(alpha=cfg.alpha)
    check_architecture(model, item)
    config, summary, digests = [read(folder / f"{name}.json") for name in ("config", "summary", "verified")]
    check(config["training"] == item["training"] and config["positive_policy"] == p
          and config["adapter_commit"] == item["source_git_commit"]
          and config["pairs_sha256"] == audit["pairs_sha256"], "Study provenance changed")
    for key in ("architecture", "trainable_parameters", "mining", "train_manifest_sha256",
                "validation_manifest_sha256", "cosplace_checkpoint_sha256"):
        expected = item["adapter_class"] if key == "architecture" else item[key]
        check(config[key] == expected, f"Changed {key}")
    for kind in ("final", "best"):
        file = folder / f"{kind}_checkpoint.pt"
        check(sha256_file(file) == digests[kind+"_sha256"], "Changed checkpoint")
        state = load_checkpoint(file, model)
        if kind == "final":
            history = state["history"]
            selected = verify_schedule(history, cfg)
            check(summary["best"] == selected and summary["final"] == history[-1]
                  and summary["initial"] == history[0] and history[0]["weight_norm"] == 0,
                  "Checkpoint selection mismatch")
        check(state["metadata"] == config and state["epoch"] == summary[kind]["epoch"]
              and state["best_epoch"] == selected["epoch"] == summary["best_epoch"]
              and state["history"] == history[:state["epoch"]+1], "Changed checkpoint history")
        replay, ranks = validate_adapter(model, val, cfg)
        replay.update(changes(frozen, ranks))
        check(all(replay[k] == summary[kind][k] for k in (*METRICS, "corrected", "broken")),
              f"{kind} checkpoint failed to reproduce validation")
        check(all(math.isclose(replay[k], summary[kind][k], abs_tol=1e-8, rel_tol=1e-6)
                  for k in DIAGNOSTICS), "Descriptor diagnostics changed")
    return history, ranks, benchmark(model, val, ranks), dict(config=config, **digests)


def archived_history(published, seed):
    rows = []
    for r in published:
        if r["architecture"] != "small" or int(r["seed"]) != seed:
            continue
        row = dict(epoch=int(r["epoch"]))
        for key in (*METRICS, *DIAGNOSTICS, *TRAIN, "train_seconds", "validation_seconds",
                    "zero_gradient_batches", "zero_update_batches", "weight_norm"):
            if r[key]:
                row[key] = float(r[key])
        row.update(triplets_sha256=r["triplets_sha256"], warnings=r["warnings"])
        rows.append(row)
    return rows


def match_schedule(rows, histories, seed):
    orders = {int(r["epoch"]): r for r in table(ARCHIVE/"ordering_digests.csv")
              if int(r["seed"]) == seed}
    lookup = {(r["policy"], int(r["epoch"])): r for r in rows}
    check(len(lookup) == len(rows), "Repeated schedule")
    for (p, epoch), r in lookup.items():
        a = lookup["A", epoch]
        check(int(r["seed"]) == seed and all(r[k] == a[k] for k in
              ("anchor_order_sha256", "negative_order_sha256")), "Unmatched schedules")
        if epoch in orders:
            check(all(a[k] == orders[epoch][k] for k in ("triplets_sha256", "anchor_order_sha256"))
                  and int(a["mined_semi"]) == int(orders[epoch]["available"]), "Archive mismatch")
        check(sum(int(r[k]) for k in COUNTS) == int(r["draws"]) == 59650, "Missing triplets")
        for group, n in DISTRIBUTIONS:
            check(sum(int(r[f"{group}_{i}"]) for i in range(1, n+1)) == 59650,
                  "Incomplete histogram")
        if r["trained"] == "True":
            check(r["triplets_sha256"] == histories[p][epoch]["triplets_sha256"], "Training mismatch")
    for p, history in histories.items():
        for h in history[1:]:
            r = lookup[p, h["epoch"]]
            check(r["trained"] == "True", "Missing training exposure")
            h.update({k: float(r[k]) for k in EXPOSURE})
    return lookup


def exposure(rows):
    for p in POLICIES:
        for period in ("epochs_1_5", "trained"):
            selected = [r for r in rows if r["policy"] == p and r["trained"] == "True"
                        and (period == "trained" or int(r["epoch"]) <= 5)]
            if period == "epochs_1_5":
                check(len(selected) == 5*len(SEEDS), "Unmatched exposure period")
            n = sum(int(r["draws"]) for r in selected)
            result = dict(policy=p, period=period, draws=n)
            for k in EXPOSURE:
                result[k] = mean(float(r[k]) for r in selected)
            for k in ("changed", *COUNTS):
                result[k] = sum(int(r[k]) for r in selected)
            mined = sum(result[k] for k in COUNTS[:3])
            result["lost_among_mined"] = 1-result["mined_semi"]/mined
            for group, size in DISTRIBUTIONS:
                for i in range(1, size+1):
                    k = f"{group}_{i}"
                    result[k] = sum(int(r[k]) for r in selected)/n
            yield result


def plot(out, logs, selected, metric, title, precision):
    chart = Chart(title, "Small Validation   /   Dots mark the selected checkpoints. Curves end at early stopping.")
    end = max(row["epoch"] for row in logs)
    bounds = limits([r[metric] for r in logs if metric in r])
    for i, label in enumerate(("A   Uniform", "B   Distance", "C   Cosine")):
        y = chart.axes(i, label, bounds, precision, "Epoch", logs[0].get(metric))

        def x(epoch):
            return PANELS[i] + WIDTH * epoch / end

        for tick in range(0, end+1, math.ceil(end/7)):
            chart.text(x(tick), 395, tick)
        for seed, color in COLORS.items():
            series = [r for r in logs if r["policy"] == label[0] and r["seed"] == seed and metric in r]
            points = " ".join(f'{x(r["epoch"]):.2f},{y(r[metric]):.2f}' for r in series)
            chart.items.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2.5" '
                               f'fill="none" stroke-linejoin="round"><title>Seed {seed}</title></polyline>')
            for r in series:
                if r["epoch"] == selected[label[0], seed]:
                    chart.dot(x(r["epoch"]), y(r[metric]), color,
                              f'Seed {seed}, epoch {r["epoch"]}, {r[metric]:.6f}')
    chart.save(out / f"{metric}.svg")


def report(root):
    out = root / "comparison"
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(4)
    archive = check_protocol(TrainConfig())
    audit = read(root / "audit/search.json")
    val = load_validation()
    metrics, _, reference = evaluate_descriptors(val)
    frozen = reference.first_ranks
    check(scores(metrics) == archive["baseline"], "Frozen validation scores changed")
    variance, rank = descriptor_spread(val.database)
    baseline = dict(policy="frozen", parameters=0, **scores(metrics), corrected=0, broken=0,
                    effective_rank=rank, descriptor_variance=variance, original_adapted_cosine=1.,
                    residual_norm=0., scaled_residual_norm=0., **benchmark(None, val, frozen))
    published = table(ARCHIVE/"epoch_metrics.csv")
    counts = table(ARCHIVE/"query_level_analysis.csv")
    records, logs, rows, schedules = [], [], [], []
    selected, timing = {}, {}
    for seed in SEEDS:
        folder = root / "runs" / f"seed{seed}"
        cfg = TrainConfig(seed=seed)
        item = small_item(seed)
        linear, ref = linear_baseline(item, val, cfg, frozen, published, counts)
        histories = {"A": archived_history(published, seed)}
        ranks = {"A": ref}
        times = {"A": {k: linear[k] for k in ("adapter_ms", "retrieval_ms") if k in linear}}
        records.append(dict(policy="A", seed=seed, best_sha256=item["checkpoint_sha256"],
                            replayed=ref is not None, adapter_commit=item["source_git_commit"]))
        timing[seed] = read(folder/"timing.json")
        for p in POLICIES[1:]:
            histories[p], ranks[p], times[p], record = verify_run(folder/p, p, item, cfg, audit, val, frozen)
            records.append(dict(policy=p, seed=seed, **record))
        schedule = table(folder/"schedules.csv")
        lookup = match_schedule(schedule, histories, seed)
        schedules.extend(schedule)
        for p, history in histories.items():
            best, stop = select_epoch(history, cfg.patience)
            check(stop or history[-1]["epoch"] == cfg.max_epochs, "Incomplete history")
            if p == "A":
                check(best["epoch"] == item["best_epoch"], "Archived selection changed")
            selected[p, seed] = best["epoch"]
            logs.extend(dict(policy=p, seed=seed, **h) for h in history)
            row = dict(policy=p, seed=seed, parameters=1056, epoch=best["epoch"],
                       stop_epoch=history[-1]["epoch"], **{k: best[k] for k in (
                           *METRICS, *DIAGNOSTICS, *TRAIN, *EXPOSURE) if k in best},
                       **{"final_"+k: history[-1][k] for k in (*METRICS, *TRAIN)},
                       **{"first5_"+k: mean(r[k] for r in history[1:6]) for k in (*TRAIN, *EXPOSURE)},
                       train_seconds=sum(r.get("train_seconds", 0) for r in history),
                       validation_seconds=sum(r["validation_seconds"] for r in history),
                       **times[p])
            if p == "A":
                row.update(corrected=linear["corrected"], broken=linear["broken"])
            else:
                row.update(changes(frozen, ranks[p]))
                if ref is not None:
                    row.update({k+"_vs_A": v for k,v in changes(ref, ranks[p]).items()})
                row["matched_sampling_seconds"] = sum(
                    float(lookup[p, e][k]) for e in range(1, len(history))
                    for k in ("schedule_seconds", "prepare_policy_seconds"))
            row["train_with_sampling_seconds"] = row["train_seconds"] + row.get("matched_sampling_seconds", 0.)
            rows.append(row)
            print(p, seed, best["epoch"], history[-1]["epoch"], best["recall_1"], flush=True)
    aggregate, paired = comparisons(rows, baseline)
    gate = mixture_gate(paired)
    print("Mixture candidate", gate)
    out.mkdir()
    write_csv(out/"per_seed.csv", [baseline, *rows])
    write_csv(out/"epochs.csv", logs)
    write_csv(out/"aggregate.csv", aggregate)
    write_csv(out/"paired.csv", paired)
    write_csv(out/"schedules.csv", schedules)
    write_csv(out/"exposure.csv", list(exposure(schedules)))
    save_json(out/"provenance.json", dict(archive_manifest_sha256=PLAN_SHA, runs=records,
              cache_sha256=archive["cache_sha256"], timing=timing, mixture_candidate=gate))
    for metric, title, precision in (("train_loss", "Training hinge loss", 5),
                                     ("active_ratio", "Active triplet fraction", 3),
                                     ("recall_1", "Recall@1 (%)", 3), ("mrr_20", "MRR@20", 5)):
        plot(out, logs, selected, metric, title, precision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    report(parser.parse_args().root)
