"""Re-score study checkpoints on Small Validation, audit draws and export paired tables."""

import argparse
from collections import defaultdict
import math
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import t
import torch

from cosplace_vpr.extractor import sha256_file
from cosplace_vpr.training import TrainConfig, descriptor_spread, load_checkpoint, select_epoch, validate_adapter
from cosplace_vpr.train_val import load_validation
from cosplace_vpr.evaluate import evaluate_descriptors
from scripts.contrastive_study import (
    ARMS, ARCHIVE, MLP, MODELS, PILOT_EPOCHS, ROOT, SEEDS, TEMPS, Spec, check_protocol,
    fingerprint, fresh_model, read, save, select_temperature, table,
)
from scripts.m08a_plots import Chart, COLORS, PANELS, WIDTH, limits
from scripts.m09a_evaluate import METRICS, adapter_source, check, load_frozen, load_plan, scores
from scripts.mlp_report import DIAGNOSTICS, benchmark, changes, replay_extra_epochs, write_csv

RETRIEVAL = (*METRICS, "corrected", "broken")
SECONDARY = tuple(f"{stage}_{metric}" for stage in ("epoch5", "final") for metric in METRICS)
FIELDS = (*RETRIEVAL, *DIAGNOSTICS, "epoch", "final_epoch", "train_seconds", "validation_seconds",
          "adapter_ms", "retrieval_ms", "peak_mib", *SECONDARY,
          "final_corrected", "final_broken", "final_scaled_residual_norm",
          "final_effective_rank", "final_descriptor_variance", "final_original_adapted_cosine",
          "final_train_loss", "final_positive_similarity", "final_negative_similarity",
          "final_similarity_gap", "final_gradient_norm", "final_mean_step_update")


def summarize(rows, baseline=None):
    by_key = {(r["model"], r["arm"], r["seed"]): r for r in rows}
    check(len(by_key) == len(rows) == 2*4*len(SEEDS), "Expected all matched full runs")
    aggregate, paired = [], []
    for model in MODELS:
        for arm in ("A", *ARMS):
            runs = [by_key[model, arm, seed] for seed in SEEDS]
            for field in FIELDS:
                if all(field in r for r in runs):
                    x = [r[field] for r in runs]
                    half = float(t.ppf(.975, len(x)-1)) * stdev(x) / math.sqrt(len(x))
                    aggregate.append(dict(model=model, arm=arm, metric=field, mean=mean(x), sd=stdev(x),
                                          low=mean(x)-half, high=mean(x)+half))
            if baseline is not None:
                for field in METRICS:
                    paired.append(interval(model, arm + "-frozen", field,
                                           [r[field] - baseline[field] for r in runs]))
            if arm == "A":
                continue
            # Always compare with A and additionally isolate each change of sample count.
            for base in dict(B=["A"], C=["A", "B"], D=["A", "C"])[arm]:
                for field in (*RETRIEVAL, *DIAGNOSTICS, *SECONDARY, "adapter_ms", "train_seconds"):
                    if not all(field in by_key[model, base, s] for s in SEEDS):
                        continue
                    diffs = [by_key[model, arm, s][field] - by_key[model, base, s][field] for s in SEEDS]
                    paired.append(interval(model, arm + "-" + base, field, diffs))
    for arm in ARMS:
        for field in METRICS:
            def effect(model, seed):
                return by_key[model, arm, seed][field] - by_key[model, "A", seed][field]
            paired.append(interval("mlp_minus_linear", arm + "-A", field,
                                   [effect("mlp", s) - effect("linear", s) for s in SEEDS]))
            paired.append(interval("mlp_minus_linear", arm, field,
                                   [by_key["mlp", arm, s][field] - by_key["linear", arm, s][field]
                                    for s in SEEDS]))
    return aggregate, paired


def interval(model, comparison, metric, x):
    delta, sd = mean(x), stdev(x)
    half = float(t.ppf(.975, len(x)-1)) * sd / math.sqrt(len(x))
    return dict(model=model, comparison=comparison, metric=metric,
                **{f"seed{s}": v for s, v in zip(SEEDS, x, strict=True)},
                mean=delta, sd=sd, low=delta-half, high=delta+half)


def archive_row(name, seed, val, frozen):
    """Use historical selection, never fit A again."""
    cfg = TrainConfig(seed=seed)
    logged = next(r for r in table(MLP / "comparison/per_seed.csv")
                  if r["model"] == "small_" + name and r["seed"] == str(seed))
    if name == "linear":
        item = next(i for i in load_plan() if i["architecture"] == "small" and i["seed"] == seed)
        digest, path = item["checkpoint_sha256"], Path(item["checkpoint_path"])
    else:
        source = read(MLP / "comparison/provenance.json")
        entry = next(r for r in source["runs"] if r["model"] == "small_mlp" and r["seed"] == seed)
        digest, path = entry["best_sha256"], MLP / "runs/small" / f"seed{seed}" / "best_checkpoint.pt"
    row = dict(model=name, arm="A", seed=seed, epoch=int(logged["epoch"]),
               final_epoch=int(logged["stop_epoch"]), parameters=int(logged["parameters"]),
               **{k: float(logged[k]) for k in (*RETRIEVAL, *DIAGNOSTICS, "final_recall_1",
                                                "train_seconds", "validation_seconds")})
    historical = (table(ARCHIVE / "epoch_metrics.csv") if name == "linear"
                  else table(MLP / "comparison/epochs.csv"))
    epochs = {int(r["epoch"]): r for r in historical if int(r["seed"]) == seed
              and r.get("architecture", r.get("model")) in ("small", "small_mlp")}
    for label, e in (("epoch5", 5), ("final", row["final_epoch"])):
        row.update({label + "_" + m: float(epochs[e][m]) for m in METRICS})
    if not path.exists():
        return row, None, dict(checkpoint=str(path), sha256=digest, replayed=False)
    check(sha256_file(path) == digest, "Changed archived weights")
    if name == "linear":
        with TemporaryDirectory() as tmp:
            model, _ = load_frozen(item, adapter_source(item, Path(tmp)))
    else:
        model, _ = fresh_model(name, seed)
        state = load_checkpoint(path, model)
        check(state["epoch"] == row["epoch"] == state["best_epoch"], "MLP epoch mismatch")
    metrics, ranks = validate_adapter(model, val, cfg)
    metrics.update(changes(frozen, ranks))
    check(all(metrics[k] == row[k] for k in RETRIEVAL), "Archived score mismatch")
    row.update(benchmark(model, val, ranks))
    return row, ranks, dict(checkpoint=str(path), sha256=digest, replayed=True)


def audit_run(root, spec, seed, val, frozen, schedule):
    directory = spec.path(root, seed)
    cfg = TrainConfig(seed=seed)
    model, source = fresh_model(spec.model, seed)
    config, hashes = read(directory / "config.json"), read(directory / "verified.json")
    pc, nc = ARMS[spec.arm]
    protocol = read(ARCHIVE / "provenance.json")["common"]
    training = dict(protocol["training"], seed=seed)
    mining = dict(protocol["mining"], margin=training.pop("margin"))
    expect = dict(**source, training=training, mining=mining, architecture=type(model).__name__,
                  module=str(model), trainable_parameters=sum(p.numel() for p in model.parameters()),
                  arm=spec.arm, pilot=spec.pilot, temperature=spec.temperature, positives=pc, negatives=nc,
                  train_manifest_sha256=protocol["train_manifest_sha256"],
                  validation_manifest_sha256=val.manifest_hash)
    check(all(config[k] == v for k, v in expect.items()), "Changed settings")
    initial, ranks = validate_adapter(model, val, cfg)
    check(np.array_equal(frozen, ranks) and initial["max_descriptor_change"] <= 1e-6,
          "Epoch zero failed identity check")
    for kind in ("final", "best"):
        file = directory / f"{kind}_checkpoint.pt"
        check(sha256_file(file) == hashes[kind], "Changed checkpoint")
        state = load_checkpoint(file, model)
        if kind == "final":
            history = state["history"]
            selected, stopped = select_epoch(history, cfg.patience)
            end = history[-1]
            done = (end["epoch"] == PILOT_EPOCHS if spec.pilot else
                    stopped or end["epoch"] == cfg.max_epochs)
            check(end["epoch"] == len(history)-1 and done and end["epoch"] <= cfg.max_epochs,
                  "Incomplete history")
            summary = read(directory / "summary.json")
            check(summary["best"] == selected and summary["final"] == end, "Summary mismatch")
            check(all(history[0][m] == initial[m] for m in METRICS), "Wrong epoch zero")
            for epoch, log in enumerate(history[1:], 1):
                check(not select_epoch(history[:epoch], cfg.patience)[1], "Past early stopping")
                check(log["epoch"] == epoch and log["nonfinite_steps"] == 0 and log["steps"] == 234
                      and log["sampled_positives"] == log["valid_positives"] == pc*59650
                      and log["sampled_negatives"] == log["valid_negatives"] == nc*59650,
                      "Invalid training data")
                record = schedule[seed, epoch]
                check(log["draws_sha256"] == record[spec.arm] and
                      log["first_triplets_sha256"] == record["first_triplets_sha256"], "Draw mismatch")
        saved = end if kind == "final" else selected
        check(state["metadata"] == config and state["best_epoch"] == selected["epoch"]
              and state["epoch"] == saved["epoch"] and state["history"] == history[:saved["epoch"]+1],
              "Wrong checkpoint selection")
        replay, ranks = validate_adapter(model, val, cfg)
        if kind == "final":
            final_ranks = ranks
        replay.update(changes(frozen, ranks))
        check(all(replay[k] == saved[k] for k in RETRIEVAL), "Replay mismatch")
        check(all(math.isclose(replay[k], saved[k], rel_tol=1e-6, abs_tol=1e-8)
                  for k in DIAGNOSTICS), "Descriptor replay mismatch")
    identity = dict(model=spec.model, arm=spec.arm, seed=seed, temperature=spec.temperature,
                    stage="pilot" if spec.pilot else "full")
    row = dict(**identity, parameters=config["trainable_parameters"], epoch=selected["epoch"],
               final_epoch=end["epoch"], **{k: selected[k] for k in (*RETRIEVAL, *DIAGNOSTICS)},
               **{"final_" + k: end[k] for k in (*RETRIEVAL, *DIAGNOSTICS, "train_loss", "positive_similarity",
                                                   "negative_similarity", "similarity_gap",
                                                   "gradient_norm", "mean_step_update")},
               train_seconds=sum(r.get("train_seconds", 0) for r in history),
               validation_seconds=sum(r["validation_seconds"] for r in history),
               peak_mib=end["process_peak_mib"], **benchmark(model, val, ranks))
    if not spec.pilot:
        row.update({"epoch5_" + m: history[5][m] for m in METRICS})
    info = dict(**identity, best_epoch=selected["epoch"], final_epoch=end["epoch"],
                config=config, checkpoint_sha256=hashes, replayed=True)
    return row, ranks, final_ranks, info, [dict(**identity, **{k: v for k, v in log.items() if k != "temperature"})
                              for log in history]


def schedules(root):
    """Check all persisted first draws against the original linear and MLP logs."""
    archived = {(int(r["seed"]), int(r["epoch"])): r["triplets_sha256"]
                for r in table(ARCHIVE / "ordering_digests.csv")}
    archived.update({(int(r["seed"]), int(r["epoch"])): r["triplets_sha256"]
                     for r in table(MLP / "comparison/epochs.csv")
                     if r["model"] == "small_mlp" and int(r["epoch"])})
    records = {}
    for path in sorted((root / "schedules").glob("*/*.json")):
        row = read(path)
        key = (row["seed"], row["epoch"])
        indices = torch.from_numpy(np.load(path.with_suffix(".npy"), allow_pickle=False))
        check(fingerprint(indices) == row["groups_sha256"], "Schedule hash mismatch")
        for arm, (pc, nc) in ARMS.items():
            row[arm] = fingerprint(torch.cat((indices[:, :pc+1], indices[:, 5:5+nc]), dim=1))
        row["archived"] = key in archived
        check(row["B"] == row["first_triplets_sha256"] == archived.get(key, row["B"]),
              "Changed original sampler")
        records[key] = row
    return records


def curves(out, model, logs, selected, metric, title, digits):
    chart = Chart(f"Small {model.upper() if model == 'mlp' else 'Linear'}  ·  {title}",
                  "Each panel has its own scale. Dots mark selections. Dashed lines show frozen scores."
                  if metric != "train_loss" else
                  "Each panel has its own loss scale. Compare trends within a panel only.")
    for i, (arm, (pc, nc)) in enumerate(ARMS.items()):
        panel = [r for r in logs if r["stage"] == "full" and r["model"] == model
                 and r["arm"] == arm and metric in r]
        end = max(r["epoch"] for r in panel)
        baseline = panel[0][metric] if metric != "train_loss" else None
        y = chart.axes(i, f"{arm}  ·  {pc}P / {nc}N", limits([r[metric] for r in panel]),
                       digits, "Epoch", baseline)

        def x(e):
            return PANELS[i] + WIDTH * e / end

        stride = math.ceil(end/6)
        for e in [e for e in range(0, end, stride) if end-e >= .6*stride] + [end]:
            chart.text(x(e), 395, e)
        for seed, color in COLORS.items():
            series = [r for r in panel if r["seed"] == seed]
            points = " ".join(f'{x(r["epoch"]):.2f},{y(r[metric]):.2f}' for r in series)
            chart.items.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2.5" '
                               f'fill="none"><title>Seed {seed}</title></polyline>')
        if baseline is not None:
            # Combine ties at initialization so all three seeds remain identifiable.
            points = defaultdict(list)
            for r in panel:
                if r["epoch"] == selected[model, arm, r["seed"]]:
                    points[r["epoch"], r[metric]].append(r["seed"])
            for (e, value), seeds in points.items():
                chart.dot(x(e), y(value), COLORS[seeds[0]] if len(seeds) == 1 else "#192D45",
                          f"Seeds {seeds}, epoch {e}, {value:.6f}")
    chart.save(out / f"{model}_{metric}.svg")


def comparison_tables(out, stats, rows):
    """Keep displayed precision and units consistent with the raw CSV tables."""
    data = {(r["model"], r["arm"], r["metric"]): r for r in stats}
    lines = ["# Small Validation comparison tables", "",
             "Means ± sample SD across seeds 42, 123 and 456. Recall is in percent. "
             "A is the archived triplet control. B, C and D use contrastive loss with "
             "1P/1N, 4P/1N and 4P/4N respectively. An em dash marks unavailable data.", ""]
    retrieval = [("R@"+str(k), "recall_"+str(k), 4) for k in (1, 5, 10, 20)] + [("MRR@20", "mrr_20", 6)]
    tables = [
        ("Selected checkpoints", retrieval),
        ("Epoch five for every run", [(k, "epoch5_"+m, d) for k, m, d in retrieval]),
        ("Final checkpoints", [(k, "final_"+m, d) for k, m, d in retrieval]),
        ("Top-1 changes against frozen and stopping", [
            ("Corrected", "corrected", 2), ("Broken", "broken", 2),
            ("Selected epoch", "epoch", 2), ("Final epoch", "final_epoch", 2)]),
        ("Selected descriptor diagnostics", [
            ("Rank", "effective_rank", 2), ("Variance", "descriptor_variance", 8),
            ("Cosine", "original_adapted_cosine", 5), ("Raw norm", "residual_norm", 5),
            ("Scaled norm", "scaled_residual_norm", 5)]),
        ("Final contrastive descriptor diagnostics", [
            ("Rank", "final_effective_rank", 2), ("Variance", "final_descriptor_variance", 8),
            ("Cosine", "final_original_adapted_cosine", 5), ("Scaled norm", "final_scaled_residual_norm", 5)]),
        ("Final training epoch within each contrastive setting", [
            ("Loss", "final_train_loss", 5), ("Positive", "final_positive_similarity", 5),
            ("Negative", "final_negative_similarity", 5), ("Gap", "final_similarity_gap", 5),
            ("Gradient", "final_gradient_norm", 6), ("Step", "final_mean_step_update", 6)]),
        ("Runtime and process high-water marks", [
            ("Training s", "train_seconds", 2), ("Validation s", "validation_seconds", 2),
            ("Adapter ms", "adapter_ms", 2), ("FAISS ms", "retrieval_ms", 2),
            ("Peak MiB", "peak_mib", 1)])]
    for title, columns in tables:
        lines += ["## "+title, "", "| Model | Arm | " + " | ".join(c[0] for c in columns) + " |",
                  "| --- | --- |" + " ---: |"*len(columns)]
        for model in MODELS:
            for arm in ("A", *ARMS):
                cells = []
                for _, key, digits in columns:
                    item = data.get((model, arm, key))
                    cells.append(f'{item["mean"]:.{digits}f} ± {item["sd"]:.{digits}f}' if item else "—")
                if any(c != "—" for c in cells):
                    lines.append(f"| {model} | {arm} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Individual selections", "",
              "Corrected and broken counts compare with frozen rankings. Final R@1 uses the stopping epoch.", "",
              "| Model | Arm | Seed | Best epoch | End | R@1 | R@5 | R@10 | R@20 | MRR@20 | Corrected | Broken | Final R@1 |",
              "| --- | --- |" + " ---: |"*11]
    for r in rows:
        values = [str(r[k]) for k in ("model", "arm", "seed", "epoch", "final_epoch")]
        values += [f"{r[k]:.{d}f}" for _, k, d in retrieval]
        values += [str(int(r[k])) for k in ("corrected", "broken")] + [f'{r["final_recall_1"]:.4f}']
        lines.append("| " + " | ".join(values) + " |")
    (out / "tables.md").write_text("\n".join(lines)+"\n")


def report(root):
    out = root / "comparison"
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(4)
    archive = check_protocol(TrainConfig())
    choice = read(root / "selection.json")
    check(choice == select_temperature(root), "Changed pilot selection")
    schedule = schedules(root)
    val = load_validation()
    metrics, _, reference = evaluate_descriptors(val)
    frozen = reference.first_ranks
    check(scores(metrics) == archive["baseline"], "Unexpected frozen scores")
    variance, rank = descriptor_spread(val.database)
    baseline = dict(model="frozen", arm="frozen", parameters=0, **scores(metrics), corrected=0,
                    broken=0, effective_rank=rank, descriptor_variance=variance,
                    original_adapted_cosine=1., residual_norm=0., scaled_residual_norm=0.,
                    **benchmark(None, val, frozen))
    ranks = {"frozen": frozen}
    rows, pilots, histories, configs, references = [], [], [], [], []
    for model in MODELS:
        for seed in SEEDS:
            row, ref, provenance = archive_row(model, seed, val, frozen)
            rows.append(row)
            references.append(dict(model=model, seed=seed, **provenance))
            if ref is not None:
                ranks[f"{model}_A_{seed}"] = ref
    plans = [(Spec(m, "C", t, True), 42) for m in MODELS for t in TEMPS]
    plans += [(Spec(m, arm, choice["temperature"]), s) for m in MODELS for arm in ARMS for s in SEEDS]
    for spec, seed in plans:
        row, selected, last, config, history = audit_run(root, spec, seed, val, frozen, schedule)
        name = f"{spec.model}_{spec.arm}_{seed}"
        if spec.pilot:
            name += f"_pilot_{spec.temperature}"
            pilots.append(row)
        else:
            rows.append(row)
        ref = ranks.get(f"{spec.model}_A_{seed}")
        if ref is not None:
            row.update({k + "_vs_A": value for k, value in changes(ref, selected).items()})
        ranks[name] = selected
        ranks[name + "_final"] = last
        histories.extend(history)
        configs.append(config)
        print(name, "best", row["epoch"], "R@1", row["recall_1"], flush=True)
    stats, paired = summarize(rows, baseline)
    extra = replay_extra_epochs({key: record["B"] for key, record in schedule.items()
                                 if not record["archived"]})
    out.mkdir(exist_ok=False)
    comparison_tables(out, stats, rows)
    for name, items in (("per_seed", [baseline, *rows]), ("pilots", pilots), ("aggregate", stats),
                        ("paired", paired), ("epochs", histories), ("sampling", list(schedule.values()))):
        write_csv(out / f"{name}.csv", items)
    np.savetxt(out / "query_ranks.csv", np.column_stack((np.arange(len(frozen)), *ranks.values())),
               fmt="%d", delimiter=",", comments="", header="query_index," + ",".join(ranks))
    selected = {(r["model"], r["arm"], r["seed"]): r["epoch"] for r in rows}
    for model in MODELS:
        for metric, title, digits in (("recall_1", "Validation R@1 (%)", 3),
                                      ("mrr_20", "Validation MRR@20", 5),
                                      ("train_loss", "Mean contrastive loss", 5)):
            curves(out, model, histories, selected, metric, title, digits)
    save(out / "provenance.json", dict(dataset=val.dataset, cache_sha256=archive["cache_sha256"],
         validation_counts=archive["common"]["validation_counts"], pilot=choice,
         selection="Maximum validation R@1, then MRR@20, then earliest epoch including zero",
         independently_replayed_seed_epochs=extra, archive=references, runs=configs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    report(parser.parse_args().root)
