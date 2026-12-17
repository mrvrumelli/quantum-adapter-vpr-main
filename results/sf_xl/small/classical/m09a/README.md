# M09-A · Do classical residual adapters generalize to SF-XL Small Test V1?

**The rank-1 improvement transferred, with a trade-off at larger cutoffs.** Global and Small improved Recall@1 for every seed. Large improved twice and tied once. Small was the only adapter that also improved MRR@20 for all three seeds. Every checkpoint reduced Recall@5 and Recall@10. Small also reduced Recall@20 in all three runs.

Small averaged three additional first matches per 1,000 queries with 1,056 parameters. Its mean Recall@1 was 68.000%, compared with 67.700% for frozen CosPlace. All three architecture-level 95% paired intervals for the change include zero. These observations describe SF-XL **Small** Test V1. Full Test V1 and the published full benchmark have a different database.

![Recall at 1 per seed, sample standard deviation and paired uncertainty](plots/first_matches.svg)

## Frozen protocol

The [M08-A plan](../m08a_final/evaluation_manifest.json) fixed all three architectures, three seeds and the selected epoch for each run before testing. The evaluator checked its SHA-256, every checkpoint hash, the source commit, model class, linear shape, parameter count, seed, epoch, training configuration, validation scores and cache identities. It imported the original adapter modules from the exact Git commits and replayed the validation scores before applying any trained adapter to test data. No checkpoint was substituted.

The M04 replay reproduced **677 / 778 / 818 / 850** hits at 1 / 5 / 10 / 20 with MRR@20 **0.7233605245030167**. The saved ordered indices and squared distances matched all 20,000 M04 entries exactly. The [M05 comparison](../../test_v1/verification/comparison.json) linked those files to the official evaluator through matching hashes and ordered predictions. MRR is the M04 extension.

All runs used 27,191 cached database descriptors and 1,000 cached queries, each 512-D and L2-normalized. The 25 m ground truth contains 10,473 pairs. All 34 queries without positives stayed in the denominator, limiting attainable recall to 96.6%. M04 searches the full database with exact CPU FAISS IndexFlatL2, squared L2, one FAISS thread and the unmodified top-20 order including ties. First-hit ranks are one-based. A miss through 20 scores zero reciprocal rank.

The same frozen adapter with α = 0.1 transformed both splits under PyTorch inference mode in batches of 256 on four CPU threads at float32. Evaluation used cached descriptors throughout. No backbone execution, training, fine-tuning, mining or test-based selection took place.

## Test results

Recall is a percentage. Recall changes are absolute percentage points (pp), and MRR changes are differences between fractions. The table gives mean ± sample standard deviation across seeds 42, 123 and 456, using a divisor of 2. The single frozen replay has no seed variation estimate.

| Adapter | R@1 | R@5 | R@10 | R@20 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 67.7 | 77.8 | 81.8 | 85.0 | 0.723361 |
| Global | 67.933 ± 0.058 | 77.633 ± 0.115 | 81.567 ± 0.058 | 85.067 ± 0.115 | 0.723369 ± 0.000370 |
| Large | 67.967 ± 0.306 | 77.467 ± 0.208 | 81.633 ± 0.058 | 85.067 ± 0.231 | 0.724057 ± 0.001880 |
| Small | 68.000 ± 0.173 | 77.467 ± 0.058 | 81.267 ± 0.115 | 84.833 ± 0.058 | 0.724294 ± 0.001105 |

**Mean changes from frozen CosPlace**

| Adapter | ΔR@1 | ΔR@5 | ΔR@10 | ΔR@20 | ΔMRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Global | +0.233 | -0.167 | -0.233 | +0.067 | +0.000008 |
| Large | +0.267 | -0.333 | -0.167 | +0.067 | +0.000696 |
| Small | +0.300 | -0.333 | -0.533 | -0.167 | +0.000933 |

**Seeds improving / tying / declining** for each metric

| Adapter | R@1 | R@5 | R@10 | R@20 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Global | 3 / 0 / 0 | 0 / 0 / 3 | 0 / 0 / 3 | 1 / 2 / 0 | 2 / 0 / 1 |
| Large | 2 / 1 / 0 | 0 / 0 / 3 | 0 / 0 / 3 | 2 / 0 / 1 | 2 / 0 / 1 |
| Small | 3 / 0 / 0 | 0 / 0 / 3 | 0 / 0 / 3 | 0 / 0 / 3 | 3 / 0 / 0 |

![Recall at all cutoffs, differences in percentage points and MRR by seed](plots/rank_cutoffs.svg)

### Individual checkpoints

| Checkpoint | Epoch | R@1 | R@5 | R@10 | R@20 | MRR@20 | ΔR@1 | ΔMRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Global 42](global/seed42/metrics.json) | 1 | 68.0 | 77.5 | 81.5 | 85.2 | 0.723486 | +0.3 | +0.000125 |
| [Global 123](global/seed123/metrics.json) | 1 | 67.9 | 77.7 | 81.6 | 85.0 | 0.723666 | +0.2 | +0.000305 |
| [Global 456](global/seed456/metrics.json) | 1 | 67.9 | 77.7 | 81.6 | 85.0 | 0.722954 | +0.2 | -0.000407 |
| [Large 42](large/seed42/metrics.json) | 9 | 67.9 | 77.4 | 81.6 | 85.2 | 0.723732 | +0.2 | +0.000371 |
| [Large 123](large/seed123/metrics.json) | 13 | 67.7 | 77.3 | 81.7 | 84.8 | 0.722360 | +0.0 | -0.001000 |
| [Large 456](large/seed456/metrics.json) | 3 | 68.3 | 77.7 | 81.6 | 85.2 | 0.726078 | +0.6 | +0.002717 |
| [Small 42](small/seed42/metrics.json) | 5 | 67.9 | 77.5 | 81.4 | 84.9 | 0.723792 | +0.2 | +0.000432 |
| [Small 123](small/seed123/metrics.json) | 7 | 68.2 | 77.5 | 81.2 | 84.8 | 0.725560 | +0.5 | +0.002200 |
| [Small 456](small/seed456/metrics.json) | 8 | 67.9 | 77.4 | 81.2 | 84.8 | 0.723528 | +0.2 | +0.000168 |

Global had the lowest seed-to-seed variation in Recall@1. Large ranged from no net first matches to six additional matches. Small averaged 0.067 pp higher Recall@1 than Global and 0.033 pp higher than Large. Those gaps are less than one query per seed on average. No individual run was chosen to represent its architecture.

[Per-seed scores and hit counts](per_seed_results.csv) · [Paired first-minus-second differences by seed](paired_seed_comparisons.csv) · [Means, sample SDs, medians, minima and maxima](aggregate_metrics.csv) · [Structured aggregates](aggregate_metrics.json)

## Query changes

Corrected means a frozen first-match failure became a success. Broken means the reverse. Net is corrected minus broken. Each net query contributes 0.1 pp to Recall@1. The rank columns treat an absent top-20 positive as worse than every observed rank. They include transitions into or out of the top 20. The [paired analysis](query_level_analysis.csv) also gives changes restricted to queries with top-20 hits in both runs.

| Checkpoint | Both correct | Both wrong | Corrected | Broken | Net | Rank ↑ | Rank ↓ | Gained top 20 | Lost top 20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global 42 | 673 | 316 | 7 | 4 | 3 | 46 | 49 | 3 | 1 |
| Global 123 | 675 | 319 | 4 | 2 | 2 | 42 | 45 | 4 | 4 |
| Global 456 | 674 | 318 | 5 | 3 | 2 | 36 | 46 | 3 | 3 |
| Large 42 | 670 | 314 | 9 | 7 | 2 | 56 | 62 | 4 | 2 |
| Large 123 | 666 | 312 | 11 | 11 | 0 | 60 | 69 | 4 | 6 |
| Large 456 | 676 | 316 | 7 | 1 | 6 | 46 | 37 | 3 | 1 |
| Small 42 | 674 | 318 | 5 | 3 | 2 | 26 | 37 | 0 | 1 |
| Small 123 | 675 | 316 | 7 | 2 | 5 | 33 | 44 | 0 | 2 |
| Small 456 | 675 | 319 | 4 | 2 | 2 | 29 | 45 | 0 | 2 |

Large seed 123 tied the baseline on Recall@1 while correcting 11 queries and breaking 11 others. Small seed 123 gained five first matches yet lost two top-20 positives. These transitions explain why first-match gains can coexist with lower recall at other cutoffs.

![Corrected and broken top-1 matches](plots/query_changes.svg)

### Exploratory paired uncertainty

| Adapter mean | Query ΔR@1 | Spatial ΔR@1 | Query ΔMRR@20 | Spatial ΔMRR@20 |
| --- | ---: | ---: | ---: | ---: |
| Global | [-0.233, +0.733] | [-0.227, +0.696] | [-0.003070, +0.003053] | [-0.002934, +0.002951] |
| Large | [-0.333, +0.900] | [-0.356, +0.919] | [-0.003241, +0.004695] | [-0.003202, +0.004704] |
| Small | [-0.167, +0.833] | [-0.185, +0.825] | [-0.001790, +0.003801] | [-0.001811, +0.003821] |

The standard deviations above describe three training seeds. These percentile intervals describe query sampling conditional on the three fixed checkpoints per architecture. The analysis used 100,000 paired replicates with NumPy SeedSequence 20261217 and separate child streams for individual queries and spatial groups. The same resampled units were used for all checkpoints, with the frozen result subtracted on each query. The mean intervals average the three per-query changes before bootstrapping. This preserves pairing across seeds on one set of 1,000 test queries.

The spatial sensitivity analysis assigned queries to 250 m square cells using the floor of each UTM coordinate divided by 250. It resampled all 537 occupied cells with replacement, keeping members together and dividing each replicate by its actual query count. There were 308 singleton cells and at most 13 queries per cell. Nearby queries may be correlated across cell boundaries. Neither analysis captures the full uncertainty from training, geographic dependence or generalization to other cities. These intervals are exploratory. Three training seeds do not establish statistical significance.

[All paired intervals by checkpoint and architecture](bootstrap_intervals.csv)

## Geographic sensitivity

A nearest-neighbor calculation on the 59,650 cached training UTM coordinates identified 270 queries within 25 m of training and 730 farther away. A direct distance calculation confirmed the partition. The near group contained 10 queries without positives and the far group 24. Both groups used the original complete database. Subgroup rows are descriptive means of the same three seeds.

| Group | Adapter | R@1 | R@5 | R@10 | R@20 | MRR@20 | ΔR@1 | ΔMRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Near | Frozen | 70.741 | 79.630 | 82.222 | 87.407 | 0.745400 | — | — |
| Near | Global | 70.370 | 78.765 | 82.099 | 87.654 | 0.741336 | -0.370 | -0.004064 |
| Near | Large | 70.494 | 78.642 | 82.346 | 87.407 | 0.744251 | -0.247 | -0.001149 |
| Near | Small | 70.741 | 78.519 | 81.728 | 87.407 | 0.745484 | +0.000 | +0.000084 |
| Far | Frozen | 66.575 | 77.123 | 81.644 | 84.110 | 0.715209 | — | — |
| Far | Global | 67.032 | 77.215 | 81.370 | 84.110 | 0.716723 | +0.457 | +0.001514 |
| Far | Large | 67.032 | 77.032 | 81.370 | 84.201 | 0.716588 | +0.457 | +0.001379 |
| Far | Small | 66.986 | 77.078 | 81.096 | 83.881 | 0.716456 | +0.411 | +0.001247 |

All nine runs improved far-group Recall@1. Their net gains were between two and four queries each. Near training locations, Global lost one first match in every run, Large varied from −3 to +2, and Small ranged from −1 to +1. The observed mean rank-1 gains therefore came from the far group.

Distance from training is a secondary query grouping. It does not establish a geographically disjoint benchmark. The [M07 split audit](../../split_audit.json) found 400 shared training and Test V1 database panorama identifiers and 7,878 database views within 25 m of a training view. One basename recurred with different pixels. The audit found no shared JPEG hashes. The M07 train and test splits have been preserved.

[All subgroup metrics and changes from each subgroup baseline](geographic_subgroup_analysis.csv)

## Validation to Test V1

Both changes below use the frozen score from the corresponding split. Eight of nine positive validation Recall@1 changes remained positive on Test V1. One became a tie. Seven of the nine positive validation MRR changes remained positive. The absolute scores on the two splits measure different retrieval problems.

| Checkpoint | Validation ΔR@1 | Test ΔR@1 | Validation ΔMRR@20 | Test ΔMRR@20 |
| --- | ---: | ---: | ---: | ---: |
| Global 42 | +0.100 | +0.300 | +0.000952 | +0.000125 |
| Global 123 | +0.150 | +0.200 | +0.001338 | +0.000305 |
| Global 456 | +0.088 | +0.200 | +0.001077 | -0.000407 |
| Large 42 | +0.150 | +0.200 | +0.001111 | +0.000371 |
| Large 123 | +0.113 | +0.000 | +0.000775 | -0.001000 |
| Large 456 | +0.088 | +0.600 | +0.000839 | +0.002717 |
| Small 42 | +0.125 | +0.200 | +0.000802 | +0.000432 |
| Small 123 | +0.150 | +0.500 | +0.001049 | +0.002200 |
| Small 456 | +0.113 | +0.200 | +0.000814 | +0.000168 |

![Changes relative to each split and near versus far changes](plots/transfer.svg)

[Full transfer table](validation_test_comparison.csv)

## Descriptor stability

All 20 Test V1 descriptor collections were finite, float32 and 512-D. Norms passed the M04 unit-length tolerance of 1e-5. The minimum effective rank across them was 248.39 and the minimum mean coordinate variance was 0.0018909. No collection triggered the M08-A collapse checks of rank below 2 or variance below 1e-8.

| Model | Collection | Test rank | Validation rank | Test cosine | Validation cosine | Test scaled norm | Validation scaled norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | database | 329.30 | 363.56 | 1.00000 | 1.00000 | 0.00000 | 0.00000 |
| Frozen | queries | 258.94 | 363.38 | 1.00000 | 1.00000 | 0.00000 | 0.00000 |
| Global | database | 326.96 | 361.28 | 0.99344 | 0.99324 | 0.11396 | 0.11537 |
| Global | queries | 257.27 | 361.06 | 0.99343 | 0.99323 | 0.11415 | 0.11545 |
| Large | database | 320.78 | 353.96 | 0.98816 | 0.98807 | 0.14798 | 0.14845 |
| Large | queries | 253.23 | 353.66 | 0.98811 | 0.98808 | 0.14834 | 0.14838 |
| Small | database | 327.85 | 361.91 | 0.99770 | 0.99770 | 0.06776 | 0.06775 |
| Small | queries | 257.93 | 361.72 | 0.99772 | 0.99770 | 0.06748 | 0.06773 |

Effective rank uses the M08-A definition, the exponential of entropy of the normalized positive eigenvalues of the centered population covariance. Variance is the mean population variance over the 512 coordinates. Correction norms and original–adapted cosine are per-row means. Maximum coordinate change and maximum per-row L2 change are recorded separately. Validation diagnostics were recomputed for the same selected checkpoints. The database statistics agree with the M08-A checkpoint histories. Small stayed closest to the original descriptors on both splits.

![Effective rank, cosine and scaled residuals](plots/stability.svg)

[Descriptor diagnostics by seed, split and collection](descriptor_diagnostics.csv)

## Inference cost

Elapsed times are in milliseconds, reported as mean ± sample SD across the three original checkpoint passes. Frozen times are from the single baseline pass. Retrieval is index construction plus FAISS search. Total includes transformation of both sets, retrieval and M04 scoring and checks. It excludes loading, validation replay, separate descriptor diagnostics, result serialization and bootstrap analysis. The [timing CSV](inference_timing.csv) uses seconds and includes separate query and database passes and a total with descriptor diagnostics.

| Model | Parameters | Transform | Index build | Search | Retrieval | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0 | 0.00 | 7.03 | 64.34 | 71.37 | 77.50 |
| Global | 262,656 | 71.87 ± 2.54 | 7.10 ± 0.07 | 64.14 ± 0.21 | 71.23 ± 0.14 | 149.52 ± 2.65 |
| Large | 16,512 | 55.59 ± 2.75 | 7.16 ± 0.22 | 64.70 ± 0.48 | 71.86 ± 0.43 | 133.42 ± 3.05 |
| Small | 1,056 | 58.48 ± 4.38 | 7.15 ± 0.21 | 64.79 ± 0.26 | 71.95 ± 0.38 | 136.45 ± 4.49 |

Small used the fewest parameters, while Large had the lowest mean transform time on this CPU. Parameter count alone does not determine latency. These are elapsed times on the recorded host, with one pass per checkpoint and no repeated latency benchmark. Original CosPlace extraction and training are outside these times.

![Parameters, adapter transformation and total evaluation time](plots/cost.svg)

## Integrity and artifacts

- Evaluation manifest SHA-256 `9e0a3bd26a8a926e34a003b8654fd8a895ed5e131ce3023a9e663b8a81a2ac74`
- Test V1 cache manifest SHA-256 `dda128fd9ccdb31db53c4d07179553357923c5982ab5e07b345f8df45a801097`
- [Evaluation environment and verified hashes](evaluation.json) · [File provenance, bootstrap settings and spatial overlap](provenance.json)
- Each run has `metrics.json`, `descriptor_diagnostics.json` and `provenance.json`. The two larger outputs, `predictions.npz` and `per_query.csv`, stay local alongside them. The original weights, images and descriptor archives stay outside Git.
- A separate replay reproduced every prediction archive, ordered per-query CSV and descriptor diagnostic file byte for byte. It also reproduced the retrieval metrics and paired intervals. The timing table retains the original measurements. A second scoring pass checked the predictions directly against the original ground truth.

## Reproduction

From the repository root, use the pinned editable installation and a Git checkout containing the three recorded source commits. Keep the local train, validation and Test V1 caches, the original M04 baseline files, the M05 comparison and the nine selected M08-A weights in their recorded locations. A Git-only clone lacks the local data, weights and arrays. No remote model access is necessary.

The first command below creates a fresh destination for the replay. The evaluator refuses an existing output directory and checks all frozen inputs before trained Test V1 inference. It reads the pinned adapter sources with `git show`, so it works from the shared branch without switching architectures or modifying any branch.

```bash
work=$(mktemp -d)
source .venv/bin/activate
export OMP_NUM_THREADS=4
python -u -m scripts.m09a_evaluate --output "$work/m09a"
python -W error::RuntimeWarning -m scripts.m09a_report --output "$work/m09a"
python -m scripts.m09a_plots --output "$work/m09a"
```

The following command runs the evaluation-compatible suites. It excludes cases that execute the backbone or optimizer updates, including tests of synthetic training. The remaining suites include the M04 replay, archived adapter compatibility and independent scoring of the nine local predictions. The saved-prediction test checks the original project result directory.

```bash
python -m pytest -o addopts="" -q -rs --tb=short -k "not test_official_inference and not test_preparation_against_pinned_test_dataset and not test_official_verification_and_discrepancies and not test_cache_only_training_resume_and_epoch_zero and not test_active_cosine_triplet_updates_existing_adapter"
```
