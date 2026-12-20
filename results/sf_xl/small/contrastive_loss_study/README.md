# Geographic supervised contrastive loss on SF-XL Small Validation

**Retain the archived Small Linear triplet adapter as the primary classical control.** The loss-only change gained one net top-1 hit per seed on average for Linear, with lower R@5 in every seed. MLP lost top-1 matches on one seed and tied twice. Adding multiple positives consistently favored the untrained model. These results provide no convincing retrieval advantage that would justify moving the new objective into quantum training.

## Selected retrieval results

Six temperature pilots and eighteen full contrastive runs completed. A is the archived triplet control. B changes only the loss, C adds three positives to B and D adds three negatives to C. Values are means across seeds 42, 123 and 456. R@1 includes the sample standard deviation. Recall is in percent. [Full tables](comparison/tables.md) give the sample SD for every cutoff, MRR, individual seeds and selected versus trained scores.

| Model | Arm | P / N | R@1 | R@5 | R@10 | R@20 | MRR@20 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Frozen CosPlace | — | — | 90.7169 | 95.7713 | 96.7597 | 97.6730 | 0.929237 |
| Small Linear | A · triplet | 1 / 1 | 90.8462 ± 0.0191 | 95.7463 | 96.8556 | 97.6605 | 0.930126 |
| Small Linear | B · contrastive | 1 / 1 | 90.8587 ± 0.0072 | 95.7254 | 96.8889 | 97.6771 | 0.930174 |
| Small Linear | C · contrastive | 4 / 1 | 90.7169 ± 0 | 95.7713 | 96.7597 | 97.6730 | 0.929237 |
| Small Linear | D · contrastive | 4 / 4 | 90.7169 ± 0 | 95.7713 | 96.7597 | 97.6730 | 0.929237 |
| Small MLP | A · triplet | 1 / 1 | 90.8753 ± 0.0474 | 95.7254 | 96.8347 | 97.6438 | 0.929991 |
| Small MLP | B · contrastive | 1 / 1 | 90.8420 ± 0.0125 | 95.7504 | 96.8723 | 97.6938 | 0.929959 |
| Small MLP | C · contrastive | 4 / 1 | 90.7169 ± 0 | 95.7713 | 96.7597 | 97.6730 | 0.929237 |
| Small MLP | D · contrastive | 4 / 4 | 90.7169 ± 0 | 95.7713 | 96.7597 | 97.6730 | 0.929237 |

### Does changing just the loss help?

B minus A compares the same ordered anchors, first positives and first negatives at matching epochs. Recall differences are in percentage points. The net hit columns are the changes in correct first matches on 7,993 queries for each seed.

| Adapter | Net hits (42, 123, 456) | ΔR@1 | Paired 95% interval | ΔR@5 | ΔR@10 | ΔR@20 | ΔMRR@20 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear | +1, 0, +2 | +0.0125 | [−0.0186, +0.0436] | −0.0209 | +0.0334 | +0.0167 | +0.000048 |
| MLP | 0, −8, 0 | −0.0334 | [−0.1769, +0.1102] | +0.0250 | +0.0375 | +0.0500 | −0.000032 |

**Linear benefited more at R@1.** Its small mean R@1 gain came with a decline at R@5 and higher mean R@10, R@20 and MRR@20. MLP gained at the deeper recall cutoffs on average, while R@1 and MRR@20 declined. MLP's entire net loss at R@1 came from seed 123. Neither adapter had a consistent gain across the ranking metrics. The highest mean R@1 remained the archived triplet MLP. Small Linear remains a simpler same-layout reference for the 16-block quantum pilot.

The [paired intervals](comparison/paired.csv) use Student's t with two degrees of freedom and three seed differences. They describe training-seed variation on this one validation set. Both R@1 intervals include zero. The same queries recur across seeds and determined checkpoint selection. Intervals do not account for spatial dependence, multiple comparisons or selection, and cannot establish generalization. Degenerate intervals for identity selections reflect deterministic predictions.

### What changed when we added views?

All twelve four-positive runs (C and D) selected epoch zero and stopped at epoch five. Their selected retrieval scores are identical to frozen CosPlace and their selected corrected and broken counts are both zero. This fallback conceals the effect of training. Epoch five is the last epoch guaranteed to exist in every run by the patience rule. The following diagnostic compares the same training duration without changing any selection.

| Adapter | Arm | Epoch 5 R@1 | R@5 | R@10 | R@20 | MRR@20 | Train cosine gap | Scaled correction |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear | B | 90.8128 | 95.7880 | 96.8639 | 97.6938 | 0.929921 | 0.606 | 0.063 |
| Linear | C | 90.4625 | 95.7463 | 96.6971 | 97.4728 | 0.927366 | 0.149 | 1.634 |
| Linear | D | 90.5000 | 95.7129 | 96.6763 | 97.5103 | 0.927597 | 0.190 | 1.391 |
| MLP | B | 90.8128 | 95.7713 | 96.8764 | 97.6980 | 0.929876 | 0.606 | 0.091 |
| MLP | C | 90.4124 | 95.6545 | 96.8097 | 97.5645 | 0.926874 | 0.113 | 2.084 |
| MLP | D | 90.4041 | 95.7296 | 96.7805 | 97.5479 | 0.927007 | 0.185 | 1.531 |

**Multiple positives hurt retrieval here.** From B to C, mean R@1 fell by 0.3503 points for Linear and 0.4004 for MLP at epoch five. The other three recall cutoffs and MRR@20 fell for both architectures as well.

**Additional negatives had mixed effects.** D versus C raised Linear R@1 by 0.0375 points but reduced R@5 and R@10. For MLP, R@1 fell 0.0083 points, R@5 rose and R@10 fell. MRR@20 rose slightly for both. Neither model recovered the one-positive performance. The zero selected D−C difference reflects identical initialization, not equivalence of the trained models.

**Measured descriptor behavior.** With C, the Linear gap fell from 0.524 at epoch one to 0.149 at epoch five as its own training loss fell from 1.957 to 1.488. For MLP the gap fell from 0.241 to 0.113 while loss fell from 1.610 to 1.480. Both positives and negatives became highly similar. Mean per-coordinate variance fell from 0.001935 for frozen CosPlace to 0.000452 for Linear and 0.000361 for MLP at epoch five. Centered effective ranks remained about 362 and 354 respectively, so there was still variation in many directions.

**Hypothesis.** The positive-averaged objective can penalize a very similar positive if it receives much more than its equal share of probability. With few informative negatives, reducing the spread of similarities could lower this loss without preserving the ranking of locations. The gap, variance and correction measurements are consistent with that explanation. They do not establish its cause or show what would happen with different training settings.
## Design and controls

The only **loss-only comparison** is B against A within the same architecture. C against B adds three positives. D against C adds three negatives. Every new run uses the same temperature. Comparisons of C or D against A combine a new loss with changes to the sampled sets.

| Arm | Objective | Positives per anchor | Negatives per anchor | Pairs per complete epoch |
| --- | --- | ---: | ---: | ---: |
| A | Archived cosine triplet hinge, margin 0.2 | 1 | 1 | 59,650 positive and 59,650 negative |
| B | SupCon | 1 | 1 | 59,650 positive and 59,650 negative |
| C | SupCon | 4 | 1 | 238,600 positive and 59,650 negative |
| D | SupCon | 4 | 4 | 238,600 positive and 238,600 negative |

### Objective

We use the positive average **outside** the logarithm in [Khosla et al., NeurIPS 2020, Eq. 2](https://arxiv.org/pdf/2004.11362#page=5), with a sampled set for each geographic anchor. Let `s` be the vector of cosine similarities to that anchor's distinct valid positives and negatives. The loss is the batch mean of

```text
logsumexp(s / T) − mean(s[positive] / T)
```

All logits receive gradients through the shared adapter. The implementation normalizes 512-D descriptors, centers scores before scaling, uses double precision for the small log-probability calculation and rejects invalid norms, nonfinite losses, gradients or updates. B reduces to `softplus((negative_cosine − positive_cosine) / T)`. With four positives the objective also favors distributing probability across all four positive views. A lower bound of log(4) applies to C and D. Raw losses across different objectives or set sizes are unsuitable as quality rankings.

### Sampling

- All 59,650 train rows are eligible, each with exactly nine non-self positives at ≤25 m. Every negative must be ≥50 m away. Rows strictly between the two radii are ignored.
- The unchanged M07 loader draws the first positive and the original frozen top-128 semi-hard negative, with the original 0.2 mining margin and uniform geographic fallback. That margin is only a selection rule for B, C and D. The loss has no hinge margin.
- The sampler draws additional distinct positives without replacement. Extra negatives are uniform among the remaining eligible semi-hard candidates relative to the **first** positive. When depleted, uniform rejection sampling excludes all previously selected IDs and rows under 50 m away. There is no mixed hard-negative policy.
- Separate deterministic random streams keyed by seed, epoch and class extend the original ordered triples. Each group is built once, then sliced so B, C and D share the first triple and C and D share all positives. The two models see identical groups at matching epochs. The trainer checks every pair independently of the sampler and verifies the counts.
- Only each anchor's own candidates enter its denominator. Repeated row IDs and self-matches are masked within each group. Identical vectors with distinct IDs retain their geographic labels. Reuse across anchors is valid, even if a candidate changes class. No dataset-wide similarity matrix or in-batch negative assumption is used.

### Training and selection

We used the original M07 caches for frozen CosPlace ResNet18-512. Both Small adapters apply one shared correction to 16 contiguous 32-D blocks, add the residual at scale 0.1 and normalize the complete descriptor. Small Linear uses the pinned [M08-A source](../classical/m08a_final/evaluation_manifest.json), a zero-initialized 32-to-32 map with 1,056 parameters. [Small MLP](../mlp_study/README.md) uses 32 → 64 → 32, GELU, seeded default first-layer initialization and a zero output layer, with 4,192 parameters. No architecture definitions changed.

CPU float32, four PyTorch threads per seed, AdamW at 0.001 with weight decay 0.0001, 256 shuffled anchors per batch, 234 updates per epoch with no dropped rows. Each model and arm starts fresh with its own optimizer. The full runs use at most 30 epochs and patience five. Every epoch including zero is eligible. Selection maximizes unrounded validation R@1, breaks ties with MRR@20 and retains the earliest remaining epoch. An epoch-zero selection means **the identity adapter won**.

Evaluation uses all 7,993 Small Validation queries, 8,015 database rows and 74,326 geographic positive pairs, with the unchanged one-thread exact CPU FAISS IndexFlatL2 top-20 search. Small Test V1 was excluded. There was no image extraction, quantum training, Global or Large training, or additional hyperparameter search.

### Temperature pilot

Before the full runs we fixed a three-epoch pilot on C at seed 42. Each temperature was ranked by mean selected validation R@1 across both models, then mean selected MRR@20, then smaller temperature. The final pilot epochs below show what training did, separately from selection.

| Temperature | Linear epoch 3 R@1 | MLP epoch 3 R@1 | Linear epoch 3 MRR@20 | MLP epoch 3 MRR@20 | Selected epochs |
| ---: | ---: | ---: | ---: | ---: | --- |
| 0.07 | 90.3165 | 90.4917 | 0.926396 | 0.927497 | 0, 0 |
| 0.10 | 90.4041 | 90.4166 | 0.926806 | 0.926997 | 0, 0 |
| 0.20 | 90.5042 | 90.3916 | 0.927440 | 0.926502 | 0, 0 |

All six selections tied at frozen R@1 of 90.7169% and MRR@20 of 0.929237. The [predefined tie-break](selection.json) chose 0.07. **No temperature demonstrated superiority.** These pilots have one seed, so no across-seed SD or interval is estimable. Seed 42 is reused in the full runs. The pilots are excluded from three-seed estimates.

## Verification

- All six pilots and 18 full runs completed. We reloaded 48 new best/final checkpoint files and six archived best checkpoints. The selected and final scores and corrected/broken counts reproduced. Recomputing metrics from the exported ranks reproduced all four recall cutoffs and MRR@20. Both seed-42 full C runs reproduced their 0.07 pilot histories through epoch three, excluding timing and memory readings.
- Of 49 distinct seed and epoch schedules, 46 first-triple fingerprints matched archived ordered draws. Seed 456 epochs 17–19 exceeded the reference histories and matched a fresh replay of the original sampler. Across those 49 schedules, 77.36% of first negatives used geographic fallback. Of the three extra negative slots per group, 18.15% were filled by remaining semi-hard candidates. The rest were uniform valid negatives.
- Across the pilots and full runs there were 158 training epochs and 36,972 updates. Every one of the 23,382,800 positive pairs and 14,793,200 negative pairs passed geographic checks. There were zero nonfinite, zero-gradient or zero-update steps. The largest recorded process peak was 944.3 MiB. The [training logs](comparison/epochs.csv) separate the selected epoch from the trained epochs through stopping.
- The shared suite passed 180 tests including 14 new tests and 54 quantum tests. The local M07 Train and Validation integration test and 27 branch-specific checks also passed. No selected test failed or skipped. Eight other integration cases involving the real backbone or Test V1 were excluded. FAISS emitted three SWIG deprecation warnings.
- SHA-256 inventories were identical before and after for 491 prior files in the classical, MLP and quantum result directories and local mining and quantum pilot builds. The mining study remains on its own branch. The existing trainer, original loss, adapter definitions and quantum modules are unchanged.

## Learning curves and data

The panels use independent scales. Dots mark the selected checkpoints. Dark dots indicate overlapping selections, including ties at epoch zero. A dashed line marks the frozen baseline. The [full tables](comparison/tables.md) give selected, epoch-five and stopping-epoch metrics with sample SDs, diagnostics, timings and individual seeds.

![Small Linear R@1 over training](comparison/linear_recall_1.svg)

![Small MLP R@1 over training](comparison/mlp_recall_1.svg)

Additional curves cover [Linear MRR@20](comparison/linear_mrr_20.svg), [MLP MRR@20](comparison/mlp_mrr_20.svg), [Linear training loss](comparison/linear_train_loss.svg) and [MLP training loss](comparison/mlp_train_loss.svg).

- [Pilot metrics](comparison/pilots.csv) and [full results](comparison/per_seed.csv) record corrected and broken matches against frozen, with direct changes against A when archived weights are available. [Query ranks](comparison/query_ranks.csv) store the first positive rank per zero-based validation query index. Zero means no positive in the top 20. Columns without a `_final` suffix use selected models.
- [Aggregate statistics](comparison/aggregate.csv) and [paired differences](comparison/paired.csv) use three matched seeds. The latter includes each seed's difference and the sample SD. For `mlp_minus_linear`, an arm name alone compares architectures directly. A label such as `B-A` compares how much each architecture changed from its own triplet baseline.
- [All epoch histories](comparison/epochs.csv) include training loss and cosine gap, mean gradient and optimizer step norms, net epoch parameter movement, validity counts, warnings, retrieval and descriptor diagnostics. The training gap is mean positive minus mean negative cosine. Descriptor cosine compares adapted and frozen rows on the validation database. Effective rank is the exponential of entropy of the normalized covariance eigenvalues. Variance is the mean population variance per coordinate. Scaled residual norm measures the correction added before final normalization.
- [Sampling records](comparison/sampling.csv) contain original and expanded ordered row hashes, first-negative fallback counts, numbers of additional semi-hard negatives and schedule costs. [Provenance](comparison/provenance.json) records M07 hashes, software, hardware, seeds, initialization, protocol, checkpoint digests, selected/final epochs and verification status. Ratios and MRR are fractions. Recall is in percent.

### Timing definitions

Training and validation seconds sum the per-epoch wall times through stopping. Shared schedule generation (M07 loader, FAISS pool, sampling and pair checks), checkpoint I/O and setup are separate. A uses archived training and validation times, which included per-batch sampling. The new implementation shares schedules and interleaves separate optimizers in a process for each seed. The three seeds ran concurrently. These costs describe the runs and are unsuitable for inferring an objective-specific speedup. Peak MiB is the process high-water RSS through each run's last epoch, including shared caches, earlier work and other arms in the same process. It is not incremental model memory.

Adapter inference covers 16,008 cached validation rows, including concatenation, at batch size 256. The median of seven warm passes is reported separately from the median of three warm single-thread FAISS build and search times. Both use the selected checkpoints, including zero when selected. The frozen path needs no adapter. There is no image inference.

## Reproduce

Use Python 3.11 and a full clone of `contrastive-loss-study` with the original M07 Small Train and Validation caches under `cache/sf_xl/small/`. Keep the pinned Small Linear source revision available locally. Run from the repository root with a **fresh output directory** for each repetition. The serial example limits concurrent memory use.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-quantum.txt
export OMP_NUM_THREADS=4
python -m pytest -q tests/test_contrastive.py
study=results/sf_xl/small/contrastive_loss_study/reproduction-01
python -m scripts.contrastive_study --root "$study" --pilot
for seed in 42 123 456; do
  python -m scripts.contrastive_study --root "$study" --seed "$seed"
done
python -m scripts.contrastive_report --root "$study"
python -m pytest -q
python -m pytest -q -m integration tests/test_train_val.py
```

The contrastive trainer is separate from the [original triplet trainer](../../../../src/cosplace_vpr/training.py). The study CLI fixes the planned arms and pilot roster. For other synthetic group sizes the [sampling and loss module](../../../../src/cosplace_vpr/contrastive.py) exposes `grouped_indices(..., positive_count=4, negative_count=4)` and `multi_positive_loss(z, ids, utms, temperature)`. The first column holds the anchor. Grouped descriptors have shape `[batch, 1 + P + N, 512]`, and the corresponding integer IDs index the same training coordinates. The loss is independent of the order of the non-anchor columns.

Source revision `4b13b21cc754c9adf1a7b03e056e193d95ffc012` trained the models. The pilot used cached schedules for its first three epochs, which the full seed-42 runs reused. All weights, detailed run directories and sampled ID arrays stay local under `runs/` and `schedules/`. Expect timing values and serialized checkpoint hashes to depend on the machine, Git revision and logs. The original [Small Linear weights](../classical/m08a_final/evaluation_manifest.json) and [Small MLP weights](../mlp_study/comparison/provenance.json) enable direct A replays, rank comparisons and inference timings. Without those ignored weights the report retains the published A metrics and omits the corresponding replay-only measurements.

For the branch-specific regression checks, run these additional commands in the same shell after training. Each uses an isolated snapshot of the corresponding branch plus the study's shared training modules.

```bash
for rev in 938313ecd9fecac57b23135e2e65d34d43a944b0 e3adcffc32b4faa45bd6b896620b415ca5f32d92 4b857342faffb654b5cab23a479fd0a51e4667cf; do
  snapshot="$study/$rev"
  mkdir "$snapshot"
  git archive "$rev" src/cosplace_vpr tests/test_adapters.py tests/test_quantum_branch.py tests/test_train_adapter.py | tar -xf - -C "$snapshot"
  git archive HEAD src/cosplace_vpr/training.py src/cosplace_vpr/mlp.py src/cosplace_vpr/contrastive.py | tar -xf - -C "$snapshot"
  PYTHONPATH="$snapshot/src" python -m pytest -q "$snapshot/tests"
done
```
