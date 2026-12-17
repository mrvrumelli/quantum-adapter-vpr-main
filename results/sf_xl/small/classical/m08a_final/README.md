# M08-A · Three-seed verification on SF-XL Small Validation

**Ready for M09-A.** The [frozen manifest](evaluation_manifest.json) retains all nine validation-selected checkpoints. Each reproduced its recorded scores, as did each of the nine final checkpoints. The M09-A evaluation has not run. The checkpoint files are local and must accompany the manifest on a new machine.

Each selected checkpoint gained **7–12 correct first matches** over 7,251 frozen hits in 7,993 queries. Small led mean Recall@1 by one correct match per seed on average over Large. Global led mean Recall@5, @10, @20 and MRR@20, yet its final Recall@1 fell below the frozen result for every seed. Three seeds and validation-based checkpoint selection limit what these differences establish.

![Paired seed scores, mean gain with sample standard deviation and parameter counts](plots/comparison.svg)

## Selected checkpoints

Recall is a percentage. Gains are percentage points (pp) from the frozen baseline. MRR@20 is a fraction. The baseline was **90.7169 / 95.7713 / 96.7597 / 97.6730** at ranks 1 / 5 / 10 / 20 with MRR@20 **0.929237**. It was reproduced at epoch 0 in all nine runs, including first-hit ranks through 20.

Averages below use three seeds with sample standard deviation (SD, divisor 2). Counts compare Recall@1 with the unrounded frozen score. Values were rounded only for display.

| Adapter | R@1 | ΔR@1 (pp) | R@5 | R@10 | R@20 | MRR@20 | Improved / tied / worse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global | 90.8295 ± 0.0331 | +0.1126 ± 0.0331 | 95.9339 ± 0.0867 | 96.9640 ± 0.0474 | 97.8148 ± 0.0072 | 0.930359 ± 0.000197 | 3 / 0 / 0 |
| Large | 90.8336 ± 0.0315 | +0.1168 ± 0.0315 | 95.8130 ± 0.0260 | 96.9098 ± 0.0331 | 97.7355 ± 0.0125 | 0.930145 ± 0.000179 | 3 / 0 / 0 |
| Small | 90.8462 ± 0.0191 | +0.1293 ± 0.0191 | 95.7463 ± 0.0217 | 96.8556 ± 0.0072 | 97.6605 ± 0.0250 | 0.930126 ± 0.000139 | 3 / 0 / 0 |

| Adapter | Seed | Epoch | R@1 | ΔR@1 (pp) | R@5 | R@10 | R@20 | MRR@20 | Net hits | Stop | Train s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global | 42 | 1 | 90.8170 | +0.1001 | 95.8339 | 96.9098 | 97.8106 | 0.930189 | +8 | 6 | 29.55 |
| Global | 123 | 1 | 90.8670 | +0.1501 | 95.9840 | 96.9974 | 97.8106 | 0.930575 | +12 | 6 | 28.99 |
| Global | 456 | 1 | 90.8045 | +0.0876 | 95.9840 | 96.9849 | 97.8231 | 0.930314 | +7 | 6 | 29.09 |
| Large | 42 | 9 | 90.8670 | +0.1501 | 95.7838 | 96.9473 | 97.7230 | 0.930348 | +12 | 14 | 61.65 |
| Large | 123 | 13 | 90.8295 | +0.1126 | 95.8213 | 96.8848 | 97.7480 | 0.930012 | +9 | 18 | 78.10 |
| Large | 456 | 3 | 90.8045 | +0.0876 | 95.8339 | 96.8973 | 97.7355 | 0.930076 | +7 | 8 | 35.49 |
| Small | 42 | 5 | 90.8420 | +0.1251 | 95.7338 | 96.8472 | 97.6605 | 0.930039 | +10 | 10 | 42.54 |
| Small | 123 | 7 | 90.8670 | +0.1501 | 95.7713 | 96.8598 | 97.6855 | 0.930286 | +12 | 12 | 51.68 |
| Small | 456 | 8 | 90.8295 | +0.1126 | 95.7338 | 96.8598 | 97.6354 | 0.930051 | +9 | 13 | 56.28 |

All nine runs improved on initialization. Small had the highest average Recall@1 with 1,056 parameters. Its mean Recall@5 and Recall@20 were slightly below the frozen baseline. Large selected epochs 3–13, the broadest range. All three Global runs selected epoch 1.

[Selected results](per_seed_results.csv) · [Means, sample SDs, medians, minima and maxima](aggregate_metrics.csv) · [Structured aggregates](aggregate_metrics.json)

## Final checkpoints

The final row of each training history came five epochs after its selected checkpoint. These rows show what continued optimization did to validation performance. They are excluded from the M09-A selection manifest.

| Adapter | R@1 | ΔR@1 (pp) | R@5 | R@10 | R@20 | MRR@20 | Improved / tied / worse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global | 90.4833 ± 0.0506 | -0.2335 ± 0.0506 | 95.8464 ± 0.1069 | 96.9015 ± 0.0833 | 97.7939 ± 0.0764 | 0.928236 ± 0.000069 | 0 / 0 / 3 |
| Large | 90.7753 ± 0.0382 | +0.0584 ± 0.0382 | 95.7379 ± 0.0439 | 96.8973 ± 0.0650 | 97.6855 ± 0.0626 | 0.929752 ± 0.000336 | 3 / 0 / 0 |
| Small | 90.8211 ± 0.0402 | +0.1043 ± 0.0402 | 95.7046 ± 0.0191 | 96.8556 ± 0.0072 | 97.6563 ± 0.0144 | 0.929854 ± 0.000206 | 3 / 0 / 0 |

| Adapter | Seed | Epoch | R@1 | ΔR@1 (pp) | R@5 | R@10 | R@20 | MRR@20 | Net hits | Stop | Train s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global | 42 | 6 | 90.5292 | -0.1877 | 95.7463 | 96.8097 | 97.8106 | 0.928258 | -15 | 6 | 29.55 |
| Global | 123 | 6 | 90.4291 | -0.2878 | 95.9590 | 96.9724 | 97.8606 | 0.928158 | -23 | 6 | 28.99 |
| Global | 456 | 6 | 90.4917 | -0.2252 | 95.8339 | 96.9223 | 97.7105 | 0.928291 | -18 | 6 | 29.09 |
| Large | 42 | 14 | 90.8170 | +0.1001 | 95.7338 | 96.9348 | 97.6855 | 0.929850 | +8 | 14 | 61.65 |
| Large | 123 | 18 | 90.7419 | +0.0250 | 95.6962 | 96.8222 | 97.6229 | 0.929379 | +2 | 18 | 78.10 |
| Large | 456 | 8 | 90.7669 | +0.0500 | 95.7838 | 96.9348 | 97.7480 | 0.930028 | +4 | 8 | 35.49 |
| Small | 42 | 10 | 90.7919 | +0.0751 | 95.7087 | 96.8472 | 97.6479 | 0.929769 | +6 | 10 | 42.54 |
| Small | 123 | 12 | 90.8670 | +0.1501 | 95.6837 | 96.8598 | 97.6730 | 0.930089 | +12 | 12 | 51.68 |
| Small | 456 | 13 | 90.8045 | +0.0876 | 95.7213 | 96.8598 | 97.6479 | 0.929704 | +7 | 13 | 56.28 |

[Final results](final_checkpoint_results.csv) · [All measured epochs](epoch_metrics.csv)

## Paired comparisons

Each entry is the first adapter’s selected Recall@1 minus the second adapter’s at the same seed. One query corresponds to approximately 0.01251 pp. Small and Global tied at seed 123, and Global and Large tied at seed 456. These are descriptive differences.

| First − second | Seed 42 | Seed 123 | Seed 456 | Mean ± SD (pp) |
| --- | ---: | ---: | ---: | ---: |
| Global − Large | -0.0500 | +0.0375 | +0.0000 | -0.0042 ± 0.0439 |
| Global − Small | -0.0250 | +0.0000 | -0.0250 | -0.0167 ± 0.0144 |
| Large − Small | +0.0250 | -0.0375 | -0.0250 | -0.0125 ± 0.0331 |

[All paired retrieval metrics, including final checkpoints](paired_seed_comparisons.csv)

## Query-level changes

Each row compares the same 7,993 validation queries in cache order at rank 1. Corrected means the frozen model missed and the selected checkpoint succeeded. Broken means the frozen model succeeded and the checkpoint missed.

| Adapter | Seed | Both correct | Both wrong | Corrected | Broken | Net | Exploratory 95% interval (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global | 42 | 7233 | 716 | 26 | 18 | 8 | [-0.0626, +0.2627] |
| Global | 123 | 7234 | 713 | 29 | 17 | 12 | [-0.0125, +0.3128] |
| Global | 456 | 7231 | 715 | 27 | 20 | 7 | [-0.0751, +0.2502] |
| Large | 42 | 7222 | 701 | 41 | 29 | 12 | [-0.0500, +0.3503] |
| Large | 123 | 7202 | 684 | 58 | 49 | 9 | [-0.1376, +0.3628] |
| Large | 456 | 7238 | 722 | 20 | 13 | 7 | [-0.0500, +0.2252] |
| Small | 42 | 7244 | 725 | 17 | 7 | 10 | [+0.0125, +0.2502] |
| Small | 123 | 7242 | 721 | 21 | 9 | 12 | [+0.0125, +0.2878] |
| Small | 456 | 7241 | 723 | 19 | 10 | 9 | [-0.0125, +0.2502] |

Small changed fewer top-1 outcomes than either other adapter at each matching seed. The largest turnover was Large seed 123, which corrected 58 and broke 49 for a net gain of 9. Seven of the nine intervals include zero.

The exploratory paired bootstrap used 100,000 replicates and NumPy's default generator with seed 20261217, restarted for each comparison. Each query contributes +1, −1 or 0 to the paired change. Drawing 7,993 observations from these three empirical categories by multinomial sampling is equivalent to resampling paired queries with replacement for this statistic. The interval spans the 2.5th and 97.5th percentiles of the change in percentage points. Checkpoints were chosen on these same queries and geographically nearby queries may be correlated. These intervals omit selection effects, spatial dependence and across-seed uncertainty. They do not establish significance or predict Test V1 performance.

[Query counts and intervals](query_level_analysis.csv)

## Optimization and descriptor stability

| Adapter | Parameters | Selected epoch | Train s | Validation s | Effective rank | Scaled norm | Cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global | 262,656 | 1.00 ± 0.00 | 29.21 ± 0.30 | 1.97 ± 0.04 | 361.28 ± 0.08 | 0.1154 ± 0.0005 | 0.9932 ± 0.0001 |
| Large | 16,512 | 8.33 ± 5.03 | 58.41 ± 21.49 | 3.88 ± 1.36 | 353.96 ± 8.07 | 0.1484 ± 0.0542 | 0.9881 ± 0.0078 |
| Small | 1,056 | 6.67 ± 1.53 | 50.17 ± 6.99 | 3.48 ± 0.38 | 361.91 ± 0.43 | 0.0677 ± 0.0067 | 0.9977 ± 0.0004 |

Durations sum all epochs of a run. Training includes sampling and optimization. Validation includes epoch 0, descriptor transformation, retrieval and descriptor diagnostics. Setup, frozen pool construction, initial sampling analysis, checkpoint writes and later audits are excluded. Descriptor columns refer to the selected checkpoint on the validation database.

Across 93 training epochs, 54 of 21,762 batches had zero gradient and all 21,762 optimizer steps changed parameters. The smallest epoch-mean gradient norm was 0.00261. Mean loss was lower at the final epoch than at the first in every run. Recall@1 fell below initialization in 15 epochs, including epochs 3–6 in all Global runs, Large seed 123 epoch 17, Small seed 123 epoch 2 and Small seed 456 epoch 1.

There were no nonfinite logged values, zero epoch updates, or warnings for vanishing gradients, collapse, large corrections or low activity. The minimum effective rank was 336.17 versus 363.56 initially. The minimum mean coordinate variance exceeded 0.00193. Mean scaled correction peaked at 0.2450 and the smallest original–adapted cosine was 0.9703. Effective rank is the exponential of entropy of the normalized positive eigenvalues of the centered population covariance. The fixed checks flag variance below 1e-8, effective rank below 2, mean scaled norm above 1, mean gradient below 1e-10 and under 1% active triplets.

[Per-run diagnostics](training_diagnostics.csv) · [Ordered triplet and anchor digests](ordering_digests.csv) · [Initial mining statistics](sampling.csv)

### Measured learning curves

One line per seed, ending at that run’s stopping epoch. A dot on a validation curve marks the selected epoch. Metrics with an initial value show the frozen reference. Training measurements begin at epoch 1.

![Recall at 1](plots/recall_1.svg)
![MRR at 20](plots/mrr_20.svg)
![Training loss](plots/train_loss.svg)
![Active triplet ratio](plots/active_ratio.svg)
![Mean scaled correction](plots/scaled_residual_norm.svg)
![Effective rank](plots/effective_rank.svg)
![Cosine between original and adapted descriptors](plots/original_adapted_cosine.svg)

## Frozen protocol and integrity checks

The [seed 42 runs](../m08a/README.md) and their checkpoint hashes were retained. Six new processes started the corresponding original zero-initialized adapter at seeds 123 and 456. Only the seed changed within each architecture. Training was CPU float32 with four PyTorch threads and AdamW (learning rate 0.001, weight decay 0.0001). The cosine hinge was the mean of `relu(s_neg - s_pos + 0.2)` with residual scale 0.1. The DataLoader used batch size 256, zero workers and included the last two anchors. Each epoch sampled all 59,650 eligible anchors once.

Positives exclude self and lie within 25 m. Negatives are at least 50 m away. Frozen training descriptors provide 128 exact nearest candidates including self before filtering. The strict semi-hard interval is `s_pos - 0.2 < s_neg < s_pos`. An empty pool uses the seeded uniform geographic draw. Fallback rates over individual runs ranged from 77.35% to 77.39%. No model-dependent mining or feature extraction was used.

Small Validation contains 8,015 database rows, 7,993 queries and 74,326 positive pairs. The adapter transformed both splits. FAISS CPU searched exact squared L2 distances. Selection maximized unrounded Recall@1 and then MRR@20, retaining the earliest full tie including epoch 0. The stopping limits were 5 consecutive epochs without improvement or 30 total. No trained adapter accessed Test V1.

The audit regenerated the draws once per seed and epoch from the unchanged training cache. It verified complete anchor coverage, candidate counts and ordered triplets against each run's recorded digest. It separately hashed the replayed anchor sequence. Both digests use SHA-256 on little-endian int64 indices in DataLoader order. All 93 recorded epochs matched the 45 distinct seed–epoch sequences. No epochs were extrapolated.

The [provenance record](provenance.json) includes all archive and checkpoint identities, software versions, hardware and paths. The [M09-A manifest](evaluation_manifest.json) SHA-256 is `9e0a3bd26a8a926e34a003b8654fd8a895ed5e131ce3023a9e663b8a81a2ac74`. The actual checkpoints are ignored by Git. Keep the nine original run directories available and verify each file against the manifest before future use.

## Reproduction

Use the repository root on the report revision of `main`, the pinned editable installation, the unchanged M07 caches and the original run directories. These commands create temporary, detached worktrees for the three exact training commits. The original source, test suite and dependency files were identical at those commits and the tested experiment branch tips.

```bash
source .venv/bin/activate
export OMP_NUM_THREADS=4
work=$(mktemp -d)
report=results/sf_xl/small/classical/m08a_final
git worktree add --detach "$work/global" 6054392b9a17bb655437507476f9c3290497a8f3
git worktree add --detach "$work/large" d20255459197dd7632f8d37d3b95d0d9cb6366fa
git worktree add --detach "$work/small" d259c9f79b2704d2086c067dcd42176a18075317
```

### Verify existing runs without retraining

The validation audit checks each branch’s Git revision, parameter count, zero initialization, baseline ranks, configuration, training history, stopping rule, checkpoint selection and all five reloaded validation metrics. The ordering audit performs a separate training-only neighbor search. The report builder requires a new output directory.

```bash
for branch in global large small
do
  PYTHONPATH="$work/$branch/src" python -u scripts/m08a_audit.py \
    "$branch" "$work/audit" --paths "$report/provenance.json"
done
python -u scripts/m08a_orders.py "$work/audit"
python scripts/m08a_report.py "$work/audit" "$work/rebuilt"
python scripts/m08a_plots.py "$work/rebuilt"
diff -r -x README.md "$report" "$work/rebuilt"
```

### Repeat the six additional experiments in separate directories

Only use this block to perform new training. The published audit above refers to the original files. The [seed 42 report](../m08a/README.md) records its separate pilot and resume procedure.

```bash
for branch in global large small
do
  for seed in 123 456
  do
    PYTHONPATH="$work/$branch/src" python -u -m cosplace_vpr.train_adapter \
      --device cpu --seed "$seed" --output-root "$work/new-runs/$branch"
  done
done
```

The measured runs used the default output root under `results/sf_xl/small/classical/<branch>/`. The command redirects repeats to prevent mixing them with the original runs. Wall-clock durations and checkpoint byte hashes can differ on a repeat. To release just the temporary source checkouts after use, run

```bash
for branch in global large small
do
  git worktree remove "$work/$branch"
done
```

### Tests

Run `TORCH_HOME="$PWD/.torch" python -m pytest -o addopts="" -q -rs` on each branch. The integration suite includes separate frozen CosPlace checks. No trained checkpoints are scored on Test V1. CUDA was unavailable for one test per branch. The other tests passed, with three FAISS SWIG deprecation warnings per suite.

| Branch | Revision tested or content | Passed | Failed | Skipped |
| --- | --- | ---: | ---: | ---: |
| main | Shared pipeline and four report tests | 94 | 0 | 1 |
| global | `52e21c22a72b092188e472593ed42ae702c5f914` | 99 | 0 | 1 |
| large | `a36d45682dff5e66477cdfa5bf83f0ad4db00e04` | 99 | 0 | 1 |
| small | `7a02e9a9abbc59fdfd3516af28dbd8b8dcc881a3` | 99 | 0 | 1 |
