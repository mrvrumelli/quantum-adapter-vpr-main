"""Evaluate the zero-initialized large classical adapter on prepared Small Test V1 descriptors."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import torch

from .adapters import LargeResidualAdapter, count_trainable_parameters
from .evaluate import (
    DEFAULT_OUTPUT as BASELINE_OUTPUT,
    DEFAULT_PREPARED,
    evaluate_descriptors,
    load_evaluation_data,
    print_summary,
    write_results,
)
from .experiment import (
    BLOCK_COUNT, BLOCK_SIZE, DEFAULT_ALPHA, DEFAULT_OUTPUT, EXPERIMENT, IDENTITY_ATOL,
)


def evaluate_adapter(
    *,
    alpha: float = DEFAULT_ALPHA,
    prepared_dir: str | Path = DEFAULT_PREPARED,
    output_dir: str | Path = DEFAULT_OUTPUT,
    dump_diagnostics: bool = False,
) -> dict:
    """Evaluate both splits with one adapter, checking against the same unmodified cache."""
    adapter = LargeResidualAdapter(alpha).eval()
    output = Path(output_dir).expanduser()
    previous = output / "metrics.json"
    if output.resolve() == BASELINE_OUTPUT.resolve() or (
        previous.exists() and json.loads(previous.read_text(encoding="utf-8")).get("adapter") != EXPERIMENT
    ):
        raise ValueError("Choose a separate output directory for the adapter and the baseline")

    data = load_evaluation_data(prepared_dir)
    _, reference, baseline = evaluate_descriptors(data)
    with torch.inference_mode():
        adapted = replace(data, database=adapter(data.database), queries=adapter(data.queries))
        max_change = max(
            (adapted.database - data.database).abs().max().item(),
            (adapted.queries - data.queries).abs().max().item(),
        )
    if max_change > IDENTITY_ATOL:
        raise ValueError("Zero-initialized adapter changed the frozen descriptors beyond tolerance")

    metrics, predictions, scores = evaluate_descriptors(adapted)
    if not np.array_equal(scores.first_ranks, baseline.first_ranks):
        raise ValueError("Zero-initialized adapter changed baseline first-hit ranks")
    metrics.update(adapter=EXPERIMENT, alpha=adapter.alpha)
    different_rows = np.any(reference.database_indices != predictions.database_indices, axis=1)
    distance_delta = reference.squared_l2_distances - predictions.squared_l2_distances
    info = {
        "adapter_type": EXPERIMENT,
        "block_size": BLOCK_SIZE,
        "block_count": BLOCK_COUNT,
        "alpha": adapter.alpha,
        "trainable_parameters": count_trainable_parameters(adapter),
        "initialization": "zeros",
        "weights_all_zero": not torch.count_nonzero(adapter.linear.weight).item(),
        "bias_all_zero": not torch.count_nonzero(adapter.linear.bias).item(),
        "software": metrics["software"],
        "baseline_equivalence": {
            "max_abs_descriptor_difference": max_change,
            "identical_first_hit_ranks": True,
            "different_top20_rows": int(different_rows.sum()),
            "max_abs_squared_l2_difference": float(np.max(np.abs(distance_delta))),
        },
    }

    def write_extra(staged: Path) -> None:
        if dump_diagnostics:
            with torch.inference_mode():
                sample = torch.cat((data.database[:1], data.queries[:1]))
                result, details = adapter(sample, return_diagnostics=True)
            np.savez(
                staged / "diagnostics.npz", adapted=result.numpy(),
                **{key: value.numpy() for key, value in details.items()}, allow_pickle=False,
            )
        (staged / "adapter_info.json").write_text(
            json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    write_results(output, metrics, predictions, scores, data.truth, write_extra=write_extra)
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA,
                        help=f"Residual scale (default {DEFAULT_ALPHA})")
    parser.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED,
                        help=f"Prepared cache directory ({DEFAULT_PREPARED})")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help=f"Result directory ({DEFAULT_OUTPUT})")
    parser.add_argument("--dump-diagnostics", action="store_true",
                        help="Save intermediates for the first database and first query row")
    args = parser.parse_args(argv)
    try:
        metrics = evaluate_adapter(
            alpha=args.alpha, prepared_dir=args.prepared_dir,
            output_dir=args.output_dir, dump_diagnostics=args.dump_diagnostics,
        )
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, BadZipFile) as exc:
        parser.error(str(exc))
    print(f"{metrics['adapter']} | alpha {metrics['alpha']} | baseline first-hit ranks matched")
    print_summary(metrics, args.output_dir)


if __name__ == "__main__":
    main()
