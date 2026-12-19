# Nonlinear residual MLPs on SF-XL Small Validation

**Keep Small Linear as the primary classical baseline for the 16-block quantum comparison.** Small MLP had the highest mean R@1, gaining 2.33 correct first matches per 7,993 queries over Small Linear. However, R@5, R@10, R@20 and MRR@20 declined, and the adapter took about 2.2 times as long to process the same descriptors. Global MLP lost ground at R@1. Neither MLP demonstrated a convincing overall retrieval improvement.

Use the corresponding archived linear adapter for each other quantum block layout, including Global Linear for full-descriptor experiments. Keep the MLPs as secondary nonlinear controls. No quantum training or Test V1 evaluation was performed.

## Selected validation results

Means ± sample standard deviations across seeds 42, 123 and 456. Recall is in percent. Frozen CosPlace has one deterministic result. The six [archived linear selections](../classical/m08a_final/README.md) were reloaded and scored on exactly the same validation cache as the MLPs.

| Model | Parameters | R@1 | R@5 | R@10 | R@20 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen CosPlace | 0 trained | 90.7169 | 95.7713 | 96.7597 | 97.6730 | 0.929237 |
| Global Linear | 262,656 | 90.8295 ± 0.0331 | 95.9339 ± 0.0867 | 96.9640 ± 0.0474 | 97.8148 ± 0.0072 | 0.930359 ± 0.000197 |
| Global MLP | 131,712 | 90.8128 ± 0.0289 | 95.9298 ± 0.0072 | 96.9849 ± 0.0451 | 97.8523 ± 0.0315 | 0.930373 ± 0.000283 |
| Small Linear | 1,056 | 90.8462 ± 0.0191 | 95.7463 ± 0.0217 | 96.8556 ± 0.0072 | 97.6605 ± 0.0250 | 0.930126 ± 0.000139 |
| Small MLP | 4,192 | **90.8753 ± 0.0474** | 95.7254 ± 0.0564 | 96.8347 ± 0.0451 | 97.6438 ± 0.0402 | 0.929991 ± 0.000296 |

### Paired differences from the corresponding linear adapter

Recall differences are percentage points. The query counts in the second column are the changes in the number of correct top-1 matches for seeds 42, 123 and 456.

| MLP | Net hits by seed | ΔR@1 | Paired 95% interval | ΔR@5 | ΔR@10 | ΔR@20 | ΔMRR@20 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Global | +1, −3, −2 | −0.0167 | [−0.0814, +0.0480] | −0.0042 | +0.0209 | +0.0375 | +0.000013 |
| Small | +1, +5, +1 | +0.0292 | [−0.0426, +0.1010] | −0.0209 | −0.0209 | −0.0167 | −0.000135 |

Small MLP corrected 45 and broke 38 first matches relative to Small Linear across the three runs. Five of the seven net gains came from seed 123. Global MLP corrected 57 and broke 61 relative to Global Linear. The same queries recur across seeds. These totals count outcomes across runs, so they cannot be treated as independent queries.

Intervals use paired seed differences and a Student's t critical value with two degrees of freedom. Both R@1 intervals include zero. Three seeds offer limited precision. These exploratory intervals only describe seed variation on the validation split used for checkpoint selection. They do not address correlated queries, multiple comparisons or performance in new places.

The experiment compares the specified architectures under fixed training conditions. Global MLP also changes the intermediate width and roughly halves the parameter count. Small MLP has about four times the parameters of Small Linear. The measurements cannot attribute the differences solely to GELU or establish how a quantum adapter will perform.

## Training and descriptor diagnostics

Corrected and broken counts below compare selected checkpoints with frozen CosPlace. Loss and active fraction are measured during the selected training epoch. The last column shows what happens at the stopping epoch.

| Model | Selected epochs | Corrected | Broken | Hinge loss | Active % | Final R@1 % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Global Linear | 1, 1, 1 | 27.3 ± 1.5 | 18.3 ± 1.5 | 0.012230 ± 0.000032 | 21.13 ± 0.08 | 90.4833 ± 0.0506 |
| Global MLP | 1, 1, 1 | 30.3 ± 3.5 | 22.7 ± 2.1 | 0.012840 ± 0.000031 | 21.85 ± 0.09 | 89.1655 ± 0.0662 |
| Small Linear | 5, 7, 8 | 19.0 ± 2.0 | 8.7 ± 1.5 | 0.013172 ± 0.000040 | 22.88 ± 0.07 | 90.8211 ± 0.0402 |
| Small MLP | 5, 5, 11 | 31.7 ± 10.0 | 19.0 ± 12.2 | 0.013219 ± 0.000060 | 22.04 ± 0.66 | 90.7711 ± 0.0382 |

The validation database contains 8,015 descriptors. Effective rank is the exponential of entropy of the normalized centered covariance eigenvalues. Variance is the mean population variance per coordinate, multiplied by 1,000 in this table. Norms are per-descriptor L2 norms averaged before final normalization. The scaled correction is the quantity added to the original descriptor.

| Model | Effective rank | Variance × 1,000 | Original–adapted cosine | Raw residual norm | Scaled correction norm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 363.56 | 1.9352 | 1.00000 | 0 | 0 |
| Global Linear | 361.28 ± 0.08 | 1.9443 ± 0.0002 | 0.99324 ± 0.00006 | 1.154 ± 0.005 | 0.1154 ± 0.0005 |
| Global MLP | 362.57 ± 0.02 | 1.9396 ± 0.0009 | 0.98837 ± 0.00083 | 1.378 ± 0.056 | 0.1378 ± 0.0056 |
| Small Linear | 361.91 ± 0.43 | 1.9360 ± 0.0002 | 0.99770 ± 0.00044 | 0.677 ± 0.067 | 0.0677 ± 0.0067 |
| Small MLP | 356.66 ± 5.49 | 1.9364 ± 0.0007 | 0.99147 ± 0.00617 | 1.254 ± 0.450 | 0.1254 ± 0.0450 |

### Learning curves

Each panel uses its own vertical range. Global MLP selected epoch 1 in every run, then validation R@1 dropped below frozen despite declining training loss. Small MLP selected epochs 5, 5 and 11. All six runs stopped after five epochs without improvement. Thirty of the 12,636 training batches had zero gradient. Every optimizer step changed parameters.

![Global MLP training loss, Recall at 1 and MRR at 20 by seed](comparison/global.svg)

![Small MLP training loss, Recall at 1 and MRR at 20 by seed](comparison/small.svg)

## CPU runtime

| Model | Training s | Validation s | Adapter inference ms | FAISS retrieval ms |
| --- | ---: | ---: | ---: | ---: |
| Frozen | — | — | — | 165.49 |
| Global Linear | 29.21 ± 0.30 | 1.97 ± 0.04 | 26.13 ± 1.52 | 161.03 ± 1.37 |
| Global MLP | 35.96 ± 0.18 | 3.24 ± 0.08 | 24.06 ± 0.80 | 160.19 ± 0.04 |
| Small Linear | 50.17 ± 6.99 | 3.48 ± 0.38 | 20.26 ± 0.77 | 160.08 ± 0.11 |
| Small MLP | 87.17 ± 18.41 | 6.60 ± 1.04 | 44.36 ± 0.76 | 159.80 ± 0.50 |

Training and validation seconds sum the original logs through stopping, including epoch-zero validation. The MLP seed processes overlapped on a 10-core Apple Silicon host, and archived training was measured separately. These durations reflect the individual runs and stopping lengths. The full MLP fit including cache checks inside the trainer, pool construction, diagnostics and checkpoint writes took 74.10 ± 0.37 s for Global and 128.86 ± 19.44 s for Small.

Inference was timed separately after training on CPU with four PyTorch threads. Each pass applies the selected adapter to all 16,008 cached validation rows in batches of 256, including output concatenation. Per model and seed, the table uses the median of seven warm inference passes and three warm one-thread FAISS index-build plus search measurements, then mean ± sample SD across seeds. The frozen path needs no adapter. None of the timings include image decoding or CosPlace inference.

## Protocol and integrity

- Both architectures return `normalize(x + 0.1 * residual, dim=1)`. Global uses 512 → 128 → 512 with GELU. Small shares one 32 → 64 → 32 GELU network across 16 contiguous blocks, adds the scaled corrections blockwise, concatenates, then normalizes once.
- The first layer uses PyTorch's seeded default Linear initialization. Output weights and biases start at zero. Only these two MLP classes enter the new initialization check. The trainer verifies fresh seeded parameters and exact identity on basis vectors, records a parameter SHA-256, then checks all validation descriptors within 1e-6 and identical first ranks and scores at epoch zero. Existing linear adapters retain their all-zero check. The first layer initially receives zero gradient because the output weights are zero. Tests verify gradients reach it after the first update.
- The frozen M07 caches contain 59,650 eligible train anchors, 8,015 validation database images, 7,993 queries and 74,326 validation positive pairs. Original frozen top-128 semi-hard sampling, geographic distances ≤25 m for positives and ≥50 m for negatives, and uniform geographic fallback are unchanged. Cosine triplet hinge margin is 0.2.
- The M08-A trainer uses CPU float32, AdamW at 0.001 with weight decay 0.0001, shuffled batches of 256, zero loader workers and no dropped examples. The cap is 30 epochs with patience five. Selection maximizes unrounded validation R@1, breaks ties with MRR@20, then uses the earliest epoch including zero.
- All six first-epoch sampling records matched M08-A. Of 54 trained epochs, 51 matched archived ordered-triplet fingerprints. Small seed 456 epochs 14–16 went beyond the archive and matched an independent replay with the original sampler. The 12 new best and final checkpoints and six archived best checkpoints reproduced their validation scores on reload. All 199 files hashed across the prior classical and quantum results and local quantum pilot directory were unchanged.
- The [per-seed results](comparison/per_seed.csv), [means and paired uncertainty](comparison/aggregate.csv), [epoch histories](comparison/epochs.csv), [sampling fingerprints](comparison/sampling.csv) and [provenance](comparison/provenance.json) preserve full precision, settings, source revisions, cache and checkpoint hashes, and timing data. Ratios in CSVs are fractions. Recall is in percent.

## Reproduce the study

Use Python 3.11 and a full clone of `mlp-study` with the original M07 caches in `cache/sf_xl/small/{train,val}`. The command checks their hashes against M08-A. No raw image data, backbone execution or Test V1 files are required. The following commands use a fresh directory, so an existing run is preserved. Choose a new suffix for subsequent repetitions.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-quantum.txt
export OMP_NUM_THREADS=4
study=results/sf_xl/small/mlp_study/reproduction-01
for seed in 42 123 456; do
  for architecture in global small; do
    python -m scripts.mlp_study "$architecture" "$seed" --root "$study"
  done
done
python -m scripts.mlp_report --root "$study"
python -m pytest -q
python -m pytest -q -m integration tests/test_train_val.py
```

The study used training revision `7dee211a2c9d8ef462e869898428520489ba8bde` with one process per seed, Global followed by Small. The serial commands above reduce concurrent memory use. Durations and checkpoint file hashes depend on the execution environment, recorded timings and Git revision.

Per-run histories, configurations and weights remain local in `runs/<architecture>/seed<seed>/` under the study root. The report writes to a new `comparison/` directory. Existing run and comparison directories are protected against overwrite. To repeat the archived linear replay and inference timings, restore the six original best checkpoints at the paths in the [M08-A manifest](../classical/m08a_final/evaluation_manifest.json), with their pinned source commits available in Git. If those local weights are absent, the report uses the published linear tables and leaves the unavailable replay timings and direct paired counts blank.

### Verification results

The default suite passed 166 tests, including 54 quantum tests and 13 new tests. The local M07 Train and Validation integration test passed separately. The branch-specific classical, training-entry and quantum tests passed 27 checks on isolated snapshots with the new trainer. No selected test failed or skipped. Eight other integration cases involving the real backbone or Test V1 were excluded. FAISS emitted three SWIG deprecation warnings.

To repeat the snapshot checks without changing the branch tips, run the following in the same shell.

```bash
for rev in 938313ecd9fecac57b23135e2e65d34d43a944b0 e3adcffc32b4faa45bd6b896620b415ca5f32d92 4b857342faffb654b5cab23a479fd0a51e4667cf; do
  snapshot="$study/$rev"
  mkdir "$snapshot"
  git archive "$rev" src/cosplace_vpr tests/test_adapters.py tests/test_quantum_branch.py tests/test_train_adapter.py | tar -xf - -C "$snapshot"
  git archive HEAD src/cosplace_vpr/training.py src/cosplace_vpr/mlp.py | tar -xf - -C "$snapshot"
  PYTHONPATH="$snapshot/src" python -m pytest -q "$snapshot/tests"
done
```
