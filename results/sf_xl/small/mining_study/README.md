# Static negative mining on SF-XL Small Validation

**Keep the original 128-candidate sampler as the reference for future quantum pilots.** Mixed mining lowered random fallback by 1.76 percentage points but increased active triplets by only 0.255 points. Its mean R@1 rose by 0.0167 points, about 1.3 extra correct first matches per 7,993 queries. Mean R@5, R@20 and MRR@20 declined slightly. This evidence is too weak to justify spending quantum training time on the change.

## Retrieval trade-offs

The comparison uses the [archived Small adapter](../classical/m08a_final/README.md) and nine new runs, three per policy. Values are validation means ± sample standard deviations across seeds 42, 123 and 456. Recall is in percent. All policies use one shared 32 × 32 linear layer plus bias over 16 contiguous blocks, with 1,056 trainable parameters.

| Small adapter | R@1 | R@5 | R@10 | R@20 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen CosPlace | 90.7169 | 95.7713 | 96.7597 | 97.6730 | 0.929237 |
| A · archived semi-hard 128 | 90.8462 ± 0.0191 | 95.7463 ± 0.0217 | 96.8556 ± 0.0072 | 97.6605 ± 0.0250 | 0.930126 ± 0.000139 |
| B · semi-hard 512 | 90.8587 ± 0.0072 | 95.7254 ± 0.0144 | 96.8723 ± 0.0250 | 97.6688 ± 0.0260 | 0.930101 ± 0.000032 |
| B · semi-hard 1,024 | 90.8545 ± 0.0250 | 95.7338 ± 0.0451 | 96.8848 ± 0.0125 | 97.6563 ± 0.0072 | 0.930093 ± 0.000066 |
| C · mixed 512 | 90.8628 ± 0.0072 | 95.7421 ± 0.0072 | 96.8598 ± 0.0250 | 97.6438 ± 0.0144 | 0.930116 ± 0.000039 |

| Compared with A | Net top-1 hits by seed (42, 123, 456) | ΔR@1 pp | Paired 95% interval, pp | ΔR@5 pp | ΔR@10 pp | ΔR@20 pp |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| B · 512 | +1, −1, +3 | +0.0125 | [−0.0496, +0.0747] | −0.0209 | +0.0167 | +0.0083 |
| B · 1,024 | +1, +1, 0 | +0.0083 | [−0.0096, +0.0263] | −0.0125 | +0.0292 | −0.0042 |
| C · 512 | +2, 0, +2 | +0.0167 | [−0.0192, +0.0526] | −0.0042 | +0.0042 | −0.0167 |

**Holding the pool fixed** at 512 isolates the effect of including hard negatives. Relative to B at 512, C gained one net top-1 hit across all three runs (+0.0042 pp, paired interval −0.0317 to +0.0401). R@5 rose by 0.0167 pp while R@10 and R@20 declined by 0.0125 and 0.0250 pp.

The rule set before training required a positive mean R@1 change, better R@1 on at least two seeds and no mean R@5 or R@10 drop against A. All three policies missed the R@5 criterion. For C that amounts to **one** lost top-5 hit across the three runs. This is a conservative stopping decision. The data do not establish a meaningful loss at R@5 or a reliable gain at R@1. Large and Global received synthetic training checks only.

Intervals use paired seed differences, Student's t with two degrees of freedom and no multiplicity correction. They describe seed variation on the same validation queries used to select epochs. They do not measure geographic generalization or account for checkpoint selection. No Small Test V1 evaluation was run. Any later comparison there would be exploratory because M09-A already inspected that split.

## What changed during training

The table shows selected-epoch means. Corrected and broken top-1 counts use frozen CosPlace as the reference. Cosine, covariance entropy rank and residual norms use validation database descriptors. Training and validation times include all epochs through stopping, in seconds per run.

| Policy | Epochs selected by seed | Train loss | Active % | Corrected / broken | Cosine | Rank | Residual norm / scaled | Train / validation s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · 128 | 5, 7, 8 | 0.01317 | 22.88 | 19.0 / 8.7 | 0.99770 | 361.91 | 0.677 / 0.0677 | 50.2 / 3.5 |
| B · 512 | 7, 8, 7 | 0.01216 | 22.79 | 20.0 / 8.7 | 0.99751 | 361.71 | 0.705 / 0.0705 | 84.0 / 5.7 |
| B · 1,024 | 6, 11, 7 | 0.01174 | 22.80 | 20.3 / 9.3 | 0.99730 | 361.37 | 0.724 / 0.0724 | 87.8 / 6.1 |
| C · 512 | 9, 11, 8 | 0.01638 | 22.70 | 23.0 / 11.3 | 0.99649 | 360.76 | 0.835 / 0.0835 | 133.5 / 7.6 |

C made larger corrections and changed more top-1 outcomes. Against A directly, it corrected 18 and broke 14 across the three matched runs. The extra active draws in frozen space did not persist as an increase in the selected-epoch active fraction. Each loss is measured on its own sampled triples, so a lower loss alone does not imply better retrieval.

All nine runs reached early stopping. Across 119 training epochs, 68 of 27,846 batches had zero gradient and none had zero parameter updates. Four epochs fell below initialization on the selection criterion. Peak training process RSS was 1,285.5 MiB. [Per-seed scores](per_seed.csv), [paired statistics](aggregate.csv) and [full epoch logs](epochs.csv) include these checks and timing details.

## Why the sampler falls back

CosPlace is frozen. Each anchor gets one uniform non-self positive within 25 m, using the M07 generator keyed by seed, epoch and anchor. The original sampler retrieves the top *k* frozen train inner products **before** excluding self and rows under 50 m away. It recomputes selected scores in PyTorch float32. Let *p* and *n* denote positive and negative cosine similarity.

- Easy negatives give zero hinge loss, `max(0, n - p + 0.2)`.
- Semi-hard negatives give nonzero loss with *n* below *p*.
- Hard negatives have *n* at least *p*, including ties.

A and B use the unchanged `FrozenPool` strict interval `p - 0.2 < n < p`, with uniform selection and a uniform full-split geographic draw if empty. Thus even A can **draw** hard negatives through fallback. C tests the float32 hinge directly. It chooses the hard class with probability 0.25 when both classes exist, uses the sole active class when just one exists, then draws uniformly within the class. The optional random fraction was zero. If enabled, that probability applies to anchors with a usable class and is logged separately from forced fallback. A hard fraction of zero or one disables the other class. Each returned triple passes M07 distance checks.

### Frozen sampling diagnostics

Each row averages three complete epoch-one draws of 59,650 triplets. Values below are percentages except the final two columns, which are mean cosines. [Per-seed data](sampling.csv) and [means and sample SDs](sampling_summary.csv) retain full precision and store proportions on a 0–1 scale.

| Policy | Active | Easy | Semi-hard | Hard | Random fallback | Positive | Negative |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · 128 | 24.149 | 75.851 | 23.946 | 0.203 | 77.356 | 0.69504 | 0.09030 |
| B · 512 | 24.355 | 75.645 | 24.155 | 0.199 | 76.782 | 0.69504 | 0.08917 |
| B · 1,024 | 24.388 | 75.612 | 24.189 | 0.198 | 76.540 | 0.69504 | 0.08873 |
| C · 512 | 24.403 | 75.597 | 21.817 | 2.586 | 75.597 | 0.69504 | 0.09340 |

The first four count columns below are means per anchor. The last three are mean counts of anchors, rounded to the nearest whole anchor. B and C share the 512 pool.

| Pool | Valid | Easy | Semi-hard | Hard | Any semi-hard | Any hard | Hard without semi-hard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 116.87 | 105.18 | 8.73 | 2.96 | 13,507 | 4,074 | 1,049 |
| 512 | 500.29 | 466.11 | 25.91 | 8.28 | 13,849 | 4,074 | 707 |
| 1,024 | 1,011.99 | 954.18 | 44.19 | 13.62 | 13,994 | 4,074 | 563 |

Every anchor had valid candidates. On average, 45,093 anchors had **only easy negatives** at all three pool sizes. For A, another 1,049 had hard negatives but no semi-hard options. These groups account for the 77.36% fallback rate. The median number of either active class per anchor was zero. Enlarging the pool mostly adds options to anchors that already have them. Switching to C recovers the hard-only cases, but many fallback draws were already active. The net increase in active triplets over A was just 0.255 percentage points. The larger change was in severity, with mean frozen hinge loss moving from 0.01368 to 0.01666.

### Visually ambiguous negatives

Among the roughly 4,074 anchors with a hard candidate, the highest-scoring valid negative was 50–75 m away for about 728, and reached cosine 0.90 or higher for about 23. I inspected the first six distinct unordered pairs in the [seed 42 list](extremes.csv), sorted by maximum valid cosine per anchor. All six showed repetitive tunnel walls. For anchor 54778, negative 54673 is 56.0 m away and visually very similar (0.9525), while positive 54765 shows an outdoor street (0.0605). Even at 254 m, rows 54568 and 54783 show similar tiling (0.9396). These are plausible sources of ambiguity in either label. This deliberately extreme sample cannot determine the prevalence of false negatives. The study retained the geographic labels. Row IDs index the M07 train archive from zero.

### Runtime and memory

| Pool | Build seconds | Arrays MiB | Build peak RSS MiB | Epoch-one sampling seconds | Sampling peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · 128 | 14.84 | 87.4 | 789 | 3.82 | 673 |
| B · 512 | 37.74 | 349.5 | 957 | 3.84 | 924 |
| B · 1,024 | 63.64 | 699.0 | 1,361 | 3.97 | 1,214 |
| C · 512 | shared with B | 349.5 | shared with B | 4.33 | 932 |

Each pool was built once using exact FAISS IndexFlatIP, one search thread and chunks of 512 queries. Score recomputation uses bounded chunks. Training reuses read-only memory maps. There is no full all-pairs matrix. Build time excludes reading the Train cache and writing the pool. Sampling time includes M07 loading of each batch, checks, fingerprints and loss statistics, excluding the subsequent candidate census. RSS is the process high-water mark including libraries and caches. Sampling times and high-water marks are means across the three seeds within each policy process. Training processes overlapped with each other and some checks, so wall times are descriptive and unsuitable for speed comparisons with the archive.

## Controls and verification

- The M08-A architecture, `train_epoch`, validation and checkpoint selection code are unchanged. Runs used CPU float32 with four PyTorch threads, zero initialization, residual scale 0.1, AdamW at 0.001 with weight decay 0.0001, and cosine triplet hinge margin 0.2. One shuffled epoch covers all 59,650 eligible anchors in batches of 256 with zero workers and no dropped rows.
- Epoch zero matched the frozen scores and ranks. The maximum was 30 epochs with patience five. Selection maximized unrounded validation R@1, then MRR@20, then favored the earliest epoch including zero. Validation uses 8,015 database rows, 7,993 queries and 74,326 positive pairs.
- All three A sampling records matched the archived metrics and hashes. [Replaying the original draws](archived_draws.csv) matched all 45 archived ordered triple fingerprints. Each of the 119 new training epochs matched the corresponding ordered anchor and positive fingerprint. Each new first epoch also matched the full diagnostic triple fingerprint for its policy. SHA-256 covers ordered little-endian 64-bit indices.
- All nine new selected checkpoints and all three archived Small selections reproduced their validation scores on reload. [Provenance](provenance.json) includes the adapter and training revisions, settings, software, device, memory, pool digests, cache hashes and best/final weight file hashes. Training used revision `46f7f126dbc66d7bcc6f1d6e00dd6eb649e7ded3`. Sampling used the same selection logic during implementation. Timings and checkpoint file hashes are specific to this run.
- Before and after hashes were identical for all 199 files under the prior classical results, quantum results and local quantum pilot build directory. No quantum training, descriptor extraction, model-dependent mining or data downloads were performed.

### Test results

The default suite passed 171 tests, including 18 new mining tests and 54 existing quantum tests. The local M07 Train and Validation integration test passed separately. The three branch-specific suites for adapters, training entry points and quantum cores passed nine checks each using isolated Git snapshots of Global, Large and Small. There were no failures or skips in these selections. Eight other integration cases involving the real backbone or Test V1 were left out. FAISS emitted three SWIG deprecation warnings. A second report export reproduced every CSV and JSON file byte for byte.

## Reproduction

Run from the root of the study branch with the pinned Python environment, the M07 Small Train and Validation caches, and the original adapter commits in local Git history. The [M08-A manifest](../classical/m08a_final/evaluation_manifest.json) pins the original class sources and baseline checkpoint hashes. Only the class source and architecture checks are needed for training. If the ignored M08-A weights are present, the report also verifies their hashes, replays validation and counts direct top-1 changes against them. Otherwise it uses published M08-A tables and omits the direct query comparisons.

Use a fresh output directory. Commands refuse to overwrite existing pools, diagnostics, runs and reports. The following serial commands give the same training protocol with less simultaneous memory pressure.

```bash
source .venv/bin/activate
# In a fresh environment, install with python -m pip install -r requirements-quantum.txt
export OMP_NUM_THREADS=4
study=build/mining-reproduction
for k in 128 512 1024; do
  python -m scripts.mining_study --root "$study" pool "$k"
  python -m scripts.mining_study --root "$study" sample "$k" semi-hard
done
python -m scripts.mining_study --root "$study" sample 512 mixed --hard-fraction 0.25 --random-fraction 0
for seed in 42 123 456; do
  python -m scripts.mining_study --root "$study" train small "$seed" semi-hard-512 semi-hard-1024 mixed-512
done
python -m scripts.mining_report --root "$study"
python -m pytest -q
python -m pytest -q -m integration tests/test_train_val.py
```

Checkpoints are local under `$study/runs/<architecture>/<variant>/<seed>/`. The report command replays archived draws, rechecks caches and checkpoints, and writes numeric tables to `$study/report/`. To use another mixture, pass its fractions to `sample` and provide its printed variant name to `train`. The miner also works as an M07 `negative_selector` via `cosplace_vpr.static_mining.policy`. Existing trainer and quantum pilot defaults remain unchanged.

To repeat the additional branch checks without switching the working tree, run the following in the same shell with those revisions available locally.

```bash
for rev in 938313ecd9fecac57b23135e2e65d34d43a944b0 e3adcffc32b4faa45bd6b896620b415ca5f32d92 4b857342faffb654b5cab23a479fd0a51e4667cf; do
  snapshot="$study/$rev"
  mkdir "$snapshot"
  git archive "$rev" src/cosplace_vpr tests/test_adapters.py tests/test_quantum_branch.py tests/test_train_adapter.py | tar -xf - -C "$snapshot"
  PYTHONPATH="$snapshot/src" python -m pytest -q "$snapshot/tests"
done
```
