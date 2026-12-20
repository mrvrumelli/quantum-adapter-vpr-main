# Does positive selection improve Small Linear retrieval?

**Keep uniform sampling for the classical baseline.** On 7,993 Small Validation queries, preferring nearby views produced one additional correct top-1 result per seed on average. It also lost two correct top-5 results per seed and reduced mean MRR@20. Preferring views that CosPlace already recognizes reduced the training loss most, yet never beat uniform sampling at top 1 on any seed.

There is evidence of varying visual overlap even at the same recorded coordinates. These runs cannot identify the usefulness of any individual training pair or establish that a label is wrong. The next informative step is to annotate visible overlap on a blinded, location-stratified **training** sample, separating occlusion, recognizable viewpoint change and genuinely little shared scene content. Compare those annotations with cosine and capture gap before proposing any filtering. Keep difficult recognizable pairs represented.

## What the training cache actually contains

The [cache audit](audit/search.json) verified the M07 hashes, 59,650 frozen 512-D descriptors and 59,650 eligible anchors. Each has exactly nine unique non-self positives at ≤25 m and between 59,602 and 59,640 valid negatives at ≥50 m. The 536,850 directed positive pairs form 5,965 disjoint groups of ten mutually positive images. They represent 268,425 unordered pairs. Reversed pairs and views at one location are dependent.

**No positive exceeds 13.148 m.** The 25 m rule admits pairs with poor visual agreement, but this sample cannot test the outer part of that radius or attribute disagreements to the 25 m cutoff. Of 41,170 directed pairs at identical coordinates, 986 fall in the bottom 5% of all cosines.

| Directed pair statistic | p1 | p5 | p10 | Median | p90 | p95 | p99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen cosine | .139 | .362 | .466 | .733 | .870 | .894 | .927 |
| Geographic distance (m) | 0 | 0 | .88 | 2.64 | 6.25 | 7.38 | 8.93 |
| Descriptor L2 | .382 | .461 | .510 | .731 | 1.033 | 1.130 | 1.312 |
| Rank against valid negatives | 1 | 1 | 1 | 1 | 1 | 4 | 901 |

Cosine averaged .69493. Across anchors the medians of the within-anchor minimum, median, maximum and population SD were .5533, .7341, .8573 and .0872. The nearest view averaged .7561 cosine at .74 m, versus .8351 at 1.76 m for the highest-cosine view. The mean gap was .0790 and its 90th percentile was .2122. The highest-cosine view shared the minimum distance for 22,959 anchors (38.49%). There were 18,835 nearest-distance ties. The nearest-view summary breaks ties by lower row ID.

![Median cosine, dispersion and negative outranking rate by distance](audit/distance.svg)

Median cosine fell from .805 in the closest distance bin to .593 in the farthest. A geographically valid negative scored higher in 3.76% and 16.09% of those bins respectively. Overall this occurred for **36,533 pairs (6.81%) across 13,344 anchors (22.37%)**. The Spearman correlations of cosine with distance and absolute capture-month gap were −.379 and −.347. They describe overlapping sources of variation, with no causal interpretation.

| Empirical lower tail | Cosine ≤ | Directed pairs | Anchors with ≥1 | Locations with ≥1 | Share outranked |
|---|---:|---:|---:|---:|---:|
| 1% | .13885 | 5,370 | 2,228 | 373 | 100% |
| 5% | .36190 | 26,844 | 10,671 | 1,728 | 89.17% |
| 10% | .46636 | 53,686 | 19,396 | 2,899 | 57.97% |

At the empirical fifth percentile, 17.89% of anchors have at least one such candidate. The 597 most affected locations account for 70.02% of these pairs. These are descriptive tails with ties included. None is a rejection threshold. A location here means a connected component of the positive graph. There is no reliable route sequence identifier.

The audit used float64 normalized dot products in blocks of 128 anchors against all train descriptors. It masked every row inside 50 m, then counted strictly higher negative scores for each positive and added one. This exact rank is independent of the training miner's top 128. L2 uses the original cached descriptor values. No full square score matrix was stored. The recorded search took 60.6 s with peak process memory about 1.18 GiB. See [pair rows](audit/pairs.csv.gz), [anchor rows](audit/anchors.csv.gz), [location counts](audit/locations.csv), [empirical distributions](audit/distribution.json) and [strata](audit/strata.csv). IDs index the unchanged M07 train archive from zero. Positive ranks start at one with ties resolved by row ID for reporting.

### What the images show

The [example manifest](audit/examples.csv) indexes all 15 triplets, including the highest-scoring valid negative for each anchor. Using seed 42, draw one example per tercile inside each band, without reusing an anchor location. High, middle and low bands span cosine percentiles 90–98, 45–55 and 2–10. The close band intersects the bottom distance and cosine deciles. For ambiguous comparisons use the central 80% of positive score deficits among outranked pairs, stratified by deficit. These examples illustrate mechanisms and cannot estimate label-error prevalence.

| Contact sheet | Observations from the sampled training views |
|---|---|
| [High](audit/high.svg) | 1522 and 1520 share the white facade and tiled entrance despite a change in parked cars. |
| [Middle](audit/middle.svg) | 34971 and 35001 both show the elevated roadway with different light, traffic and framing. |
| [Low](audit/low.svg) | 52849 and 52859 show the same hotel sign and awning with a tree obscuring part of one view. Their cosine is only .289. This could be a useful difficult positive. |
| [Close and low](audit/near.svg) | 3567 shows houses across the road. Trees dominate 3565 just .88 m away. The negative 3594 at 50.35 m shows similar houses and scores .544 versus .188. Shared visible evidence is uncertain. |
| [Ambiguous](audit/ambiguous.svg) | 14068 and 14076 share a roadside wall, trees and a pole. A tree-lined negative 209.65 m away narrowly outranks the positive (.461 versus .445). |

All [59,650 JPEGs](audit/image_metadata.json) were available. No EXIF tags were found. Filename panorama IDs are unique, the heading field is always zero, and no varying camera orientation or sequence field was available. A constant heading cannot establish equivalent viewpoints. The filename month field spans July 2007 to May 2021. Changes in framing, vegetation and capture conditions are plausible explanations for some low scores. Frozen similarity alone cannot establish overlap or correctness.

## Controlled comparison

The [protocol](protocol.md) was committed before training. Each run used frozen M07 descriptors, the pinned Small Linear implementation at `d259c9f79b2704d2086c067dcd42176a18075317`, 16 contiguous blocks with one shared 32-to-32 linear layer, 1,056 parameters, zero initialization, residual scale .1 and final normalization. The original trainer used the cosine triplet hinge with margin .2, AdamW at .001, weight decay .0001, batches of 256, up to 30 epochs and patience five. Every epoch includes all anchors exactly once. Use only Small Validation (8,015 database rows, 7,993 queries, 74,326 positive pairs). Select by unrounded Recall@1 then MRR@20 then earliest epoch, including epoch zero. Small Test V1 was excluded.

* **A** uses the archived uniform results. The three original selected checkpoints were loaded by SHA-256 and re-evaluated. No baseline retraining.
* **B** ranks by increasing geographic distance. **C** ranks by decreasing frozen cosine. Both give rank r probability `(1 + (5 − r)/8)/9` using average ranks for ties. Without ties that ranges from 1/6 to 1/18. All candidates retain positive probability. With equal scores the draw stays uniform.
* Each schedule starts with A's original uniform positive and frozen top-128 semi-hard negative, including its uniform geographic fallback. To sample target probabilities p, keep A's draw j with probability `min(1, 9 p[j])`. Redistribute rejected draws proportionally to `max(p[i] − 1/9, 0)`. This preserves exactly the shared mass of the distributions. The two policies share independent-of-A random draws seeded by seed and epoch. C favors invariances already encoded by CosPlace and can underexpose informative difficult views.
* All policies use the same eligible roster. The original shuffle varies by seed and epoch. Within each seed and epoch every ordered anchor and negative ID is identical across policies. Holding negatives fixed isolates positive replacement under A's negative distribution. It does not answer what rematching a semi-hard negative to each new positive would do.

### Exposure and optimization

The first five epochs compare equal training horizons over **894,750 draws per policy**. B changed 123,580 draws and C changed 124,081. The tables give percentages of selected candidates. Cosine rank 1 is the most similar within an anchor. Decile 1 is the lowest cosine across all directed training pairs.

| Policy | Rank 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 11.14 | 11.09 | 11.11 | 11.14 | 11.10 | 11.13 | 11.14 | 11.10 | 11.04 |
| B | 13.72 | 12.95 | 12.29 | 11.64 | 11.00 | 10.42 | 9.85 | 9.33 | 8.80 |
| C | 16.65 | 15.27 | 13.88 | 12.55 | 11.10 | 9.74 | 8.36 | 6.94 | 5.51 |

| Policy | Decile 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 9.97 | 9.97 | 10.00 | 10.03 | 10.03 | 10.02 | 10.00 | 9.98 | 9.99 | 10.01 |
| B | 8.73 | 8.86 | 9.20 | 9.52 | 9.73 | 10.02 | 10.32 | 10.66 | 11.13 | 11.84 |
| C | 7.12 | 7.80 | 8.43 | 9.00 | 9.54 | 10.08 | 10.72 | 11.40 | 12.27 | 13.63 |

| Epochs 1–5 | Frozen cosine | Distance (m) | Hinge loss | Active (%) | Mean batch gradient norm |
|---|---:|---:|---:|---:|---:|
| A | .6951 | 3.059 | .013446 | 23.373 | .002795 |
| B | .7089 | 2.570 | .011908 | 19.887 | .002558 |
| C | .7247 | 2.798 | .009735 | 17.566 | .002330 |

The original miner found a semi-hard candidate for 202,252 of those draws. A negative is semi-hard when the frozen positive dot minus .2 is strictly below the negative dot and the negative dot is strictly below the positive dot. After replacement, B made 30,936 mined negatives easy and 1,188 hard (15.88% lost semi-hard status). C made 49,618 easy and none hard (24.53% lost). Every negative remained geographically valid. Uniform fallback contributed another 11,591 incidentally semi-hard negatives under A.

Both alternatives reduced the loss, active fraction and gradient norm on all three seeds. This is consistent with making more triplets easy. The new objective values reflect changed examples. There is no evidence here of a more useful optimization signal from a smaller hinge loss alone.

Among the incidental semi-hard fallbacks in the same window, B changed 1,670 to easy and 34 to hard. C changed 3,596 to easy and none to hard. The [full replay](replay/) lists **255,155** lost semi-hard cases over all trained B and C epochs, including fallbacks, with seed, epoch, source, row IDs, frozen dot products and new class. The transition tables also count gains in semi-hard status. The [exposure table](comparison/exposure.csv) adds geographic ranks and full-run frequencies. Full-run totals reflect different stopping times.

## Small Validation results

Values are mean ± sample SD across seeds 42, 123 and 456 at their own selected checkpoints. Recall is in percent. Frozen CosPlace has one deterministic result. Corrected and broken counts compare top-1 correctness with frozen CosPlace.

| Policy | R@1 | R@5 | R@10 | R@20 | MRR@20 | Corrected | Broken |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen | 90.7169 | 95.7713 | 96.7597 | 97.6730 | .929237 | 0 | 0 |
| A · Uniform | 90.8462 ± .0191 | 95.7463 ± .0217 | 96.8556 ± .0072 | 97.6605 ± .0250 | .930126 ± .000139 | 19.0 ± 2.0 | 8.7 ± 1.5 |
| B · Distance | 90.8587 ± .0072 | 95.7213 ± .0217 | 96.8848 ± .0250 | 97.6688 ± .0072 | .930100 ± .000030 | 24.7 ± 3.2 | 13.3 ± 2.9 |
| C · Cosine | 90.8378 ± .0072 | 95.7421 ± .0260 | 96.8723 ± .0000 | 97.6605 ± .0125 | .930002 ± .000070 | 20.3 ± 1.2 | 10.7 ± .6 |

| Paired change vs A | B mean [95% interval] | C mean [95% interval] |
|---|---:|---:|
| R@1 (pp) | +.0125 [−.0186, +.0436] | −.0083 [−.0442, +.0275] |
| R@5 (pp) | −.0250 [−.1183, +.0682] | −.0042 [−.0221, +.0138] |
| R@10 (pp) | +.0292 [−.0355, +.0939] | +.0167 [−.0013, +.0346] |
| R@20 (pp) | +.0083 [−.0564, +.0730] | .0000 [−.0822, +.0822] |
| MRR@20 | −.000026 [−.000330, +.000279] | −.000123 [−.000400, +.000154] |

The paired Student intervals use three within-seed differences, their sample SD and two degrees of freedom. These descriptive intervals reflect seed variability on the same validation split used for checkpoint selection. They do not account for query dependence, checkpoint selection or multiple comparisons. All retrieval intervals include zero.

| Seed | A selected / last | B selected / last | C selected / last | B corrected / broken vs A | C corrected / broken vs A |
|---|---:|---:|---:|---:|---:|
| 42 | 5 / 10 | 8 / 13 | 9 / 14 | 5 / 4 | 6 / 6 |
| 123 | 7 / 12 | 14 / 19 | 8 / 13 | 7 / 7 | 1 / 3 |
| 456 | 8 / 13 | 13 / 18 | 8 / 13 | 8 / 6 | 2 / 2 |

B had the highest mean selected R@1. Its gain over frozen was .1418 pp. The highest individual R@1 was 90.8670% for both B and A on seed 123. Against A, B's net top-1 gains were +1, 0 and +2 queries. Its **final** mean R@1 was 90.8045% versus A's 90.8211% and C's 90.8086%. C improved R@10 in all seeds while MRR@20 declined in all seeds. Neither alternative carried a gain across the key retrieval metrics. The predeclared mixture rule failed for both, so D was omitted. No MLP or quantum model was trained.

![Validation Recall@1 by policy and seed](comparison/recall_1.svg)

[MRR@20 curves](comparison/mrr_20.svg) · [Loss curves](comparison/train_loss.svg) · [Active fraction curves](comparison/active_ratio.svg)

### Selected-epoch diagnostics

| Metric | A | B | C |
|---|---:|---:|---:|
| Frozen selected positive cosine | .69522 ± .00012 | .70829 ± .00031 | .72476 ± .00019 |
| Selected positive distance (m) | 3.056 ± .004 | 2.573 ± .001 | 2.794 ± .003 |
| Hinge loss | .013172 ± .000039 | .011763 ± .000087 | .009667 ± .000153 |
| Active triplets (%) | 22.88 ± .07 | 19.15 ± .18 | 17.13 ± .10 |
| Effective rank | 361.91 ± .43 | 359.93 ± 1.60 | 361.48 ± .41 |
| Mean coordinate variance × 1,000 | 1.93600 ± .00021 | 1.93618 ± .00011 | 1.93595 ± .00010 |
| Original-to-adapted cosine | .99770 ± .00044 | .99585 ± .00151 | .99725 ± .00042 |
| Raw residual L2 | .6775 ± .0668 | .9023 ± .1686 | .7414 ± .0574 |
| Scaled correction L2 | .06775 ± .00668 | .09023 ± .01686 | .07414 ± .00574 |

Descriptor diagnostics use the validation database. Effective rank is exponentiated entropy of the centered covariance spectrum. Frozen rank was 363.56 and variance .00193523. B moved descriptors the most. There is no indication of severe collapse. Training logs show 32 zero-gradient batches in 11,700 updates for B and 27 in 9,360 for C. No update was zero.

### Runtime and provenance

| Mean ± SD | A | B | C |
|---|---:|---:|---:|
| Training including sampling (s) | 50.17 ± 6.99 | 118.50 ± 21.44 | 96.46 ± 3.94 |
| Validation over training (s) | 3.48 ± .38 | 8.39 ± 1.51 | 7.05 ± .93 |
| Full validation adapter pass (ms) | 23.20 ± 5.94 | 22.01 ± 1.75 | 21.10 ± .76 |
| Retrieval (ms) | 195.07 ± 56.56 | 173.59 ± 13.36 | 164.67 ± 1.70 |

A uses archived training time including the original sampler. B and C include the trainer, schedule construction and preparation of each policy, charging the shared A schedule to each. Excludes pool construction, statistics, checkpoint I/O and validation. Trainer-only times were 40.76 and 32.90 s for B and C. Three seed processes ran concurrently on Apple Silicon CPU, four Torch threads each, sharing one pool across B and C within each process. Actual joint wall times including setup were 184.7, 222.5 and 220.1 s in seed order. Differences in process load, schedule handling and epochs preclude a speed claim. Inference was measured separately on 16,008 cached descriptors, using a warm-up and medians of seven adapter passes and three retrieval passes. Frozen retrieval took 160.40 ms.

* [Per-seed metrics](comparison/per_seed.csv), [means and sample SDs](comparison/aggregate.csv), [paired deltas and intervals](comparison/paired.csv) and [epoch histories](comparison/epochs.csv) give unrounded values, including final scores. The training positive similarity column reflects the evolving adapter. The frozen cosine column uses the audited descriptor pairs.
* [Provenance](comparison/provenance.json) records software, device, model revision, M07 archive hashes, selected and final checkpoint hashes and decile boundaries. Re-evaluating the six new best and six final checkpoints reproduced their recorded validation scores. All three archived selections reproduced the published scores and top-1 change counts.
* [Ordered fingerprints](comparison/schedules.csv) use SHA-256 on little-endian int64 row IDs in loader order. Of 51 seed-epoch schedules, 45 matched archived M08-A fingerprints. Seed 123 epoch 19 and seed 456 epochs 14–18 exceeded the archive. They use the unchanged A algorithm. A rows beyond its own stop are schedule references only. Rebuilding the pool and replaying all 141 A/B/C schedules matched every fingerprint. No existing results or checkpoints were replaced.

## Reproduction

Start from a full clone of this branch with the original M07 Small Train and Validation caches at their project paths. Git must contain the pinned Small adapter commit. The original training JPEGs enable the contact sheets. The archived Small best checkpoints at the paths in the [M08-A plan](../classical/m08a_final/evaluation_manifest.json) enable direct A replay, A inference timing and paired query counts. Without those local weights the report uses published A metrics and omits unavailable measurements. Large machine-local files, including checkpoints in `runs/seed{seed}/{B,C}/`, are excluded from Git. Checkpoint hashes identify these runs. Timing and serialization metadata can differ on rerun.

Use Python 3.11.9 from the repository root and a fresh output directory. Running seeds sequentially reduces memory pressure. The scripts reject existing run directories.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-quantum.txt
export OMP_NUM_THREADS=4
out=results/sf_xl/small/positive_sampling_study/reproduction-01
python -m scripts.positive_audit --root "$out"
for seed in 42 123 456
do
    python -m scripts.positive_study --root "$out" --seed "$seed"
done
python -m scripts.positive_report --root "$out"
for seed in 42 123 456
do
    python -m scripts.positive_replay --root "$out" --seed "$seed"
done
python -m pytest -q -rs
python -m pytest -q -rs -m integration tests/test_train_val.py
```

The report and replay require only Train and Validation for this study. No feature extraction, dataset download or Test V1 evaluation is part of the commands.

### Verification on this branch

The offline suite passed 176 tests, including 54 quantum tests and 10 study tests. The default filter deselected nine integration tests. The targeted local Train and Validation integration test passed separately. FAISS emitted three SWIG deprecation warnings. Adapter, training and quantum branch tests also passed in isolated snapshots of global, large and small (nine per branch). No experiment branch was checked out or modified for those checks. All 757 previously inventoried local artifacts retained their SHA-256 hashes.

An initial NumPy matrix multiply produced numerical warnings. Repeating the bounded audit with Torch in float64, checking finiteness and cosine bounds, reproduced the pair arrays and all negative ranks exactly. The published search uses Torch. The compressed exports were checked against all 536,850 directed pair records and 59,650 anchor summaries. All 45 embedded image hashes matched the training cache. All lost semi-hard rows were checked against geographic constraints, the old and new frozen eligibility intervals and the transition totals.
