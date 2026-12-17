# M08-A · SF-XL Small Validation · seed 42

All models start from the same frozen CosPlace descriptors. The reported gains are from one seed on the validation split used for checkpoint selection. Test V1 was reserved.

![Training and validation curves](learning_curves.svg)

## Validation results

Recall is in percent. Parentheses give changes from epoch 0 in percentage points, computed before rounding. MRR@20 is a fraction.

| Adapter | Epoch | First hits | R@1 | R@5 | R@10 | R@20 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen and all initializations | 0 | 7,251 | 90.7169 | 95.7713 | 96.7597 | 97.6730 | 0.929237 |
| Global best | 1 | 7,259 | 90.8170 (+0.1001) | 95.8339 (+0.0626) | 96.9098 (+0.1501) | 97.8106 (+0.1376) | 0.930189 |
| Large best | 9 | 7,263 | 90.8670 (+0.1501) | 95.7838 (+0.0125) | 96.9473 (+0.1877) | 97.7230 (+0.0500) | 0.930348 |
| Small best | 5 | 7,261 | 90.8420 (+0.1251) | 95.7338 (-0.0375) | 96.8472 (+0.0876) | 97.6605 (-0.0125) | 0.930039 |
| Global final | 6 | 7,236 | 90.5292 (-0.1877) | 95.7463 (-0.0250) | 96.8097 (+0.0500) | 97.8106 (+0.1376) | 0.928258 |
| Large final | 14 | 7,259 | 90.8170 (+0.1001) | 95.7338 (-0.0375) | 96.9348 (+0.1752) | 97.6855 (+0.0125) | 0.929850 |
| Small final | 10 | 7,257 | 90.7919 (+0.0751) | 95.7087 (-0.0626) | 96.8472 (+0.0876) | 97.6479 (-0.0250) | 0.929769 |

All 7,993 queries were scored against 8,015 database rows with 74,326 positive pairs. Every initial adapter matched all frozen first-correct ranks through 20. Both checkpoints for each adapter were reloaded with their optimizer states and all five scores were reproduced on validation.

## Optimizer and descriptor diagnostics

Times sum the per-epoch measurements in seconds. Validation includes epoch 0. Setup, pool building, initial sampling analysis, checkpoint writes and later verification are excluded. Select an adapter name to open its complete per-epoch CSV.

| Adapter | Parameters | Epochs | Training s | Validation s | First gradient norm | First update norm | Zero-gradient batches / total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Global](global.csv) | 262,656 | 6 | 29.55 | 2.00 | 0.005015 | 10.6261 | 2 / 1,404 |
| [Large](large.csv) | 16,512 | 14 | 61.65 | 4.06 | 0.003374 | 2.8750 | 9 / 3,276 |
| [Small](small.csv) | 1,056 | 10 | 42.54 | 3.09 | 0.002746 | 0.6973 | 6 / 2,340 |

Gradient norms are step means within epoch 1. Update norms are net parameter displacements over that epoch. The following measurements track the first and final training epochs. Scaled residuals, input/output cosine, mean coordinate variance and effective rank use the final validation database.

| Adapter | Loss | Active % | Scaled norm | Cosine | Variance | Effective rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Global | 0.012267 → 0.006607 | 21.22 → 12.98 | 0.2244 | 0.97484 | 0.0019404 | 339.56 |
| Large | 0.013391 → 0.010925 | 23.31 → 18.14 | 0.2076 | 0.97862 | 0.0019407 | 344.50 |
| Small | 0.013648 → 0.013287 | 23.90 → 22.62 | 0.0842 | 0.99647 | 0.0019363 | 360.53 |

Initial effective rank was 363.56. It is the exponential of the Shannon entropy of the normalized positive eigenvalues of the centered population covariance.

All three runs stopped after five epochs without improvement. Large tied its epoch 6 Recall@1 at epoch 9 and won the tie on MRR@20 (0.930348 versus 0.930145). Its selected result represents 12 additional correct first matches over the 7,251 frozen hits. Small gained 10 first matches, with slight reductions at ranks 5 and 20. Global gained 8 first matches at epoch 1, then fell below frozen Recall@1 at epochs 3–6 even as training loss declined. Its final Recall@1 was 0.1877 points below initialization.

All 7,020 optimizer steps changed parameters. Seventeen batches had zero gradients. No epoch met the vanishing-gradient, low-activity, excessive-correction or collapse thresholds. No nonfinite values were reported. The validation gains are small, and uncertainty across seeds is unmeasured.

## Sampling decision

The pilot compared both policies before training on the same ordered 59,650 anchor–positive pairs. Values below use frozen descriptors. The active fraction is the proportion with strictly positive hinge loss.

| Policy | Positive cosine | Negative cosine | Active % | Easy % | Semi-hard % | Hard % | Mean loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 0.694742 | 0.010236 | 1.884 | 98.116 | 1.700 | 0.184 | 0.001801 |
| Semi-hard | 0.694742 | 0.090657 | 24.250 | 75.750 | 24.069 | 0.181 | 0.013718 |

Frozen semi-hard sampling provided more active triplets, so all three runs used it. Exact top-128 training neighbors were filtered by geography and the strict cosine interval. In epoch 1, 13,557 anchors (22.73%) had a candidate. The remaining 46,093 (77.27%) used the seeded M07 uniform geographic fallback. Fallback draws can also be active. A limited pool can miss qualifying negatives further down the ranking.

The [initial sampling reports](sampling_diagnostics.json) were byte-identical across branches. The ordered triplet SHA-256 digests, candidate availability and fallback counts matched at every common epoch. Every epoch used 59,650 anchors over 234 steps, including the final batch of two. Epoch 1 was paused to inspect gradients and updates before continuing the same AdamW state.

## Reproduction

The [run provenance](provenance.json) records the configuration, hardware, software, manifest and archive hashes, source commits, output directories and checkpoint hashes. Each local run also contains both checkpoint files and the complete JSON and CSV logs. Checkpoints stay out of Git.

From the repository root with the pinned editable installation and the two M07 caches, use these commands to repeat the run at each measured commit. Copy the commands before switching commits, as the measured revisions predate this report. The resume command reads the directory printed by the pilot. Review its training history before continuing. Each pilot creates a new run directory.

```bash
source .venv/bin/activate
export OMP_NUM_THREADS=4
export TORCH_HOME="$PWD/.torch"

# Global
git switch --detach 6054392b9a17bb655437507476f9c3290497a8f3
python -m pytest -o addopts="" -q -rs
PILOT_LOG=$(mktemp)
python -u -m cosplace_vpr.train_adapter --device cpu --seed 42 --pilot | tee "$PILOT_LOG"
RUN_DIR=$(sed -n 's/^Run directory //p' "$PILOT_LOG")
cat "$RUN_DIR/sampling_diagnostics.json" "$RUN_DIR/training_history.csv"
python -u -m cosplace_vpr.train_adapter --device cpu --seed 42 --resume "$RUN_DIR"

# Large
git switch --detach d20255459197dd7632f8d37d3b95d0d9cb6366fa
python -m pytest -o addopts="" -q -rs
PILOT_LOG=$(mktemp)
python -u -m cosplace_vpr.train_adapter --device cpu --seed 42 --pilot | tee "$PILOT_LOG"
RUN_DIR=$(sed -n 's/^Run directory //p' "$PILOT_LOG")
cat "$RUN_DIR/sampling_diagnostics.json" "$RUN_DIR/training_history.csv"
python -u -m cosplace_vpr.train_adapter --device cpu --seed 42 --resume "$RUN_DIR"

# Small
git switch --detach d259c9f79b2704d2086c067dcd42176a18075317
python -m pytest -o addopts="" -q -rs
PILOT_LOG=$(mktemp)
python -u -m cosplace_vpr.train_adapter --device cpu --seed 42 --pilot | tee "$PILOT_LOG"
RUN_DIR=$(sed -n 's/^Run directory //p' "$PILOT_LOG")
cat "$RUN_DIR/sampling_diagnostics.json" "$RUN_DIR/training_history.csv"
python -u -m cosplace_vpr.train_adapter --device cpu --seed 42 --resume "$RUN_DIR"

git switch main
```

The measured training runs used four PyTorch CPU threads. The full suites included the separate frozen-model integration tests. Each experiment branch passed 99 tests with zero failures and one skipped CUDA test. The shared trainer on main passed 90 with zero failures and the same skip. CUDA was unavailable. The suites emitted three FAISS SWIG deprecation warnings each.
