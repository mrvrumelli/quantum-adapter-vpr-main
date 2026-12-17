# Frozen CosPlace for visual place recognition

Extract 512-dimensional, L2-normalized descriptors using the official SF-XL
ResNet18-512 weights. The package keeps the original model frozen in evaluation
mode and runs each forward pass under `torch.inference_mode()`. It also prepares
SF-XL Small Test V1 descriptors and geographic ground truth, then evaluates
the cached descriptors with exact FAISS CPU retrieval.

## Install

Use Python 3.11 (tested with 3.11.9). From the project root, run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export TORCH_HOME="$PWD/.torch"
```

The last line keeps Torch Hub downloads local to this project. Set it again in
new shells to reuse the same files. The first model load needs internet access
for the pinned source, TorchVision's initial ResNet18 weights, and the SF-XL
checkpoint. Subsequent loads can use the local Hub cache.

## M06-A — Large classical residual adapter

The `large` branch adds one [LargeResidualAdapter](src/cosplace_vpr/adapters.py)
to the frozen M05 baseline at `687b1bdaeeda43a9ea12fc521d720f963c5ebea9`.
The [experiment configuration](src/cosplace_vpr/experiment.py) sets the
defaults for this branch. Inputs and outputs have shape `(N, 512)`.

The adapter splits each descriptor into 4 contiguous 128-D blocks.
One shared `Linear(128, 128)` layer computes `Δbᵢ = Wbᵢ + c` for every block.
It concatenates the corrected blocks in their original order and normalizes
the full vector once, giving `x′ = L2_normalize(concat(bᵢ + α Δbᵢ))`.
The layer has **16,512 trainable parameters**, including its bias.
Weights and biases start at zero. The default residual scale is `α = 0.1`.
This preliminary architecture-matched baseline evaluates initialization only.
Training is outside this milestone.

### Run the large experiment

After installation, run these commands from the project root with the
[prepared Small Test V1 files](#prepared-files) available.

```bash
git switch large
source .venv/bin/activate
python -m cosplace_vpr.evaluate_adapter
export TORCH_HOME="$PWD/.torch"
python -m pytest -o addopts="" -q -rs
```

The installed command `cosplace-evaluate-adapter` runs the same evaluator.
It applies one adapter to both cached splits on CPU. It also scores the
untouched descriptors in memory using M04 retrieval. It stops before writing
results if any descriptor coordinate changes by more than `1e-5` or any
first correct rank through 20 changes. It never writes to the M04 result files.

The [measured reference](results/sf_xl/small/test_v1/classical_large/reference.json)
used 27,191 database descriptors and 1,000 queries, including the 34 with no
positives. Every ordered top-20 index matched M04. Float32 normalization
changed descriptor coordinates by at most `3e-8` and squared L2 distances
by at most `8.35e-7`.

| Run | R@1 | R@5 | R@10 | R@20 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| M04 | 67.7% | 77.8% | 81.8% | 85.0% | 0.723361 |
| Large at initialization | 67.7% | 77.8% | 81.8% | 85.0% | 0.723361 |

Each run writes `metrics.json`, `adapter_info.json`, `predictions.npz` and
`per_query.csv` to `results/sf_xl/small/test_v1/classical_large/`.
These files stay local so repeated runs can coexist with the committed
reference. Use `--prepared-dir`, `--output-dir` or `--alpha` to change the defaults.
Add `--dump-diagnostics` to save the first database and query rows, their
residuals and pre-normalization values, including the block tensors,
and the final outputs in `diagnostics.npz`.

## Evaluate the original CosPlace baseline

If the four [prepared files](#prepared-files) already exist, run the following
from the project root. Evaluation needs neither the image files nor Torch Hub
weights. It never calls the feature extractor.

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
cosplace-evaluate-baseline
```

To specify both directories explicitly, the equivalent command is

```bash
cosplace-evaluate-baseline \
  --prepared cache/sf_xl/small/test_v1 \
  --output results/sf_xl/small/test_v1/baseline
```

The evaluator calls `load_prepared()` to verify archive hashes, metadata,
path order, ground truth, float32 shape and unit norms. Both splits must
identify the pinned ResNet18-512 checkpoint. Following the
[CosPlace search and recall protocol](https://github.com/gmberton/CosPlace/blob/52b56e95ea62245281281f3bafd7b9390d19a0fd/test.py#L48-L66),
FAISS CPU `IndexFlatL2` searches every database row for each query. It returns
the 20 smallest squared L2 distances in ascending order, or every available
row for smaller databases. Unit vectors have squared distance
`2 - 2 × cosine_similarity`, so both metrics give the same ranking up to ties.
Equal distances retain FAISS ordering.

The evaluator uses one FAISS OpenMP thread for compatibility with the native
Apple Silicon libraries and restores the previous setting after the search.
It requires `faiss-cpu==1.12.0` and has no fallback search algorithm.

### Measured SF-XL Small Test V1 results

This run used all **27,191 database descriptors** and **1,000 queries**, with
10,473 positive pairs at a radius of 25 m. Every query contributes to every
metric. The 34 queries without positives necessarily fail at every cutoff.

| Metric | Recall | Successful queries | Failed queries |
| --- | ---: | ---: | ---: |
| Recall@1 | 67.7% | 677 | 323 |
| Recall@5 | 77.8% | 778 | 222 |
| Recall@10 | 81.8% | 818 | 182 |
| Recall@20 | 85.0% | 850 | 150 |

- **Recall@K** is the percentage of all queries with at least one geographic
  positive among the first K predictions. Multiple positives count as one success.
- **MRR@20 (truncated mean reciprocal rank)** was **0.723361**. Each query
  contributes `1 / rank` for its first positive within the top 20, or zero
  when there is no such match. Ranks start at one.
- **Theoretical maximum recall** was **96.6%**, the fraction of queries
  with at least one positive anywhere in this database.
- **Retrieval time** was **0.084838 s** on this Apple Silicon run, including
  0.013542 s for index construction and 0.071296 s for search. Timing excludes
  cache loading, validation, scoring and file writes. It varies by machine and run.

The prepared manifest SHA-256 for this measurement was
`dda128fd9ccdb31db53c4d07179553357923c5982ab5e07b345f8df45a801097`.

### Evaluation output

The default directory is `results/sf_xl/small/test_v1/baseline/`. Each run
replaces these three files in the chosen output directory.

| File | Contents |
| --- | --- |
| `metrics.json` | Dataset, checkpoint and manifest identities, software versions, settings, counts, metrics, timing and a separate literature reference |
| `predictions.npz` | Zero-based `query_indices`, `database_indices` and `squared_l2_distances`. The latter two have shape `(1000, 20)` on this split. Load with `allow_pickle=False`. |
| `per_query.csv` | Query and top-1 database indices and paths, positive count, first correct rank (blank on a miss), four binary success flags and reciprocal rank through 20 |

### Full Test V1 literature reference

For 512-dimensional descriptors, [Table 4 of the CosPlace paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Berton_Rethinking_Visual_Geo-Localization_for_Large-Scale_Applications_CVPR_2022_paper.pdf#page=7)
reports Recall@1 of 64.7%, Recall@5 of 73.3% and Recall@10 of 76.6% on
**Full Test V1**. The [full database has about 2.8 million images](https://openaccess.thecvf.com/content/CVPR2022/papers/Berton_Rethinking_Visual_Geo-Localization_for_Large-Scale_Applications_CVPR_2022_paper.pdf#page=3).
Changing the database changes both the candidates and available positives.
The paper values are literature references only. They set no acceptance
thresholds, and the Small results cannot establish an improvement on Full Test V1.

## M05 — Verify Small Test V1 against official CosPlace

**Verified end to end on Apple MPS.** All 28,191 freshly extracted descriptors,
image orders, 10,473 positive pairs, and 20,000 ordered predictions and squared
distances matched M04 exactly. Both runs included all 1,000 queries, including
the 34 without positives.

| Metric | M04 | Official | Difference (pp) | Successes in each run |
| --- | ---: | ---: | ---: | ---: |
| Recall@1 | 67.7% | 67.7% | 0.0 | 677 |
| Recall@5 | 77.8% | 77.8% | 0.0 | 778 |
| Recall@10 | 81.8% | 81.8% | 0.0 | 818 |
| Recall@20 | 85.0% | 85.0% | 0.0 | 850 |

From the project root, use the existing environment, local Small Test V1
images, Torch Hub files, prepared cache and M04 results.

```bash
source .venv/bin/activate
export TORCH_HOME="$PWD/.torch"
python -m scripts.verify_cosplace
```

The verifier checks image and checkpoint hashes, then launches the pinned
[`eval.py`](https://github.com/gmberton/CosPlace/blob/52b56e95ea62245281281f3bafd7b9390d19a0fd/eval.py)
in a temporary directory. The worker extracts fresh descriptors from images
on the device recorded in the cache. It uses the official
[`test.py`](https://github.com/gmberton/CosPlace/blob/52b56e95ea62245281281f3bafd7b9390d19a0fd/test.py)
for FAISS search, hit counts and Recall. MRR@20 is specific to M04.

The temporary copy allows MPS, maps the CUDA checkpoint to CPU before device
transfer, freezes all parameters and records intermediate arrays. It uses zero
loader workers, one FAISS OpenMP thread, simple progress counters and no
visualizations. NumPy 2.2.6 still supports the upstream `np.in1d` call.
The [comparison report](results/sf_xl/small/test_v1/verification/comparison.json)
records the checks, versions, compatibility details and differences. A
discrepancy produces a nonzero exit status. The command leaves the downloaded
source, prepared caches and M04 results untouched.

Both runs use the same pinned network code, checkpoint and MPS device. The
match therefore verifies data loading, preprocessing, ordering, ground truth,
FAISS search and scoring. It does not test cross-device numerical stability.
The synthetic-image integration test also checks that a tampered baseline
fails verification:

```bash
python -m pytest -m integration tests/test_verify_cosplace.py
```

## M07 — Shared Small Train and Validation data

M07 prepares frozen descriptors and verifies the validation baseline. It
does not train any model. The same cache works on `main`, `global`, `large`
and `small`. Training triplets use only Small Train. Reserve Validation
for future model selection and Test V1 for final evaluation.

### Local inputs and preparation

The local download contained the following JPEGs under `data/sf_xl/small/`.

| Folder | Images | Distinct UTM positions | Resolution |
| --- | ---: | ---: | --- |
| `train/37.70/` through `train/37.81/` | 59,650 | 44,243 | 512 × 512 |
| `val/database/` | 8,015 | 862 | 512 × 512 |
| `val/queries/` | 7,993 | 861 | 512 × 512 |

Train is one collection in 12 latitude folders. Each SF-XL filename begins
with `@easting@northing@10@S@` and includes a panorama ID and heading.
Multiple views can share one position. The full basename identifies a view
across relocations. The coordinates retain float64 precision in meters.
No path lists or separate metadata files were present. The loaders sort
recursive `*.jpg` paths as strings, or follow a complete
`<folder>_images_paths.txt` list when provided.

After [installation](#install), run from the project root with the local
images and pinned Torch Hub files in place.

```bash
source .venv/bin/activate
export TORCH_HOME="$PWD/.torch"
cosplace-audit-splits --root data/sf_xl/small --output results/sf_xl/small/split_audit.json
cosplace-prepare-train --device mps --batch-size 16
cosplace-prepare-val --device mps --batch-size 16
cosplace-inspect-train --positive-radius 25 --negative-min-distance 50 --seed 42 --examples 3
cosplace-evaluate-val
```

Preparation accepts `--root` for the individual train or validation directory
and `--cache-dir` for its cache. CPU is the default. MPS, CUDA and explicit
CUDA indices are supported when available. This run used Apple MPS and
batches of 16 for all three 512 × 512 collections. It used the frozen,
pinned ResNet18-512 in evaluation mode at native resolution without
augmentation. The inspection and evaluation commands work offline from the
cache and accept `--cache-dir`.

| Cache under `cache/sf_xl/small/` | Files |
| --- | --- |
| `train/` | `descriptors.npz`, `coordinates.npz`, `manifest.json` |
| `val/` | `database.npz`, `queries.npz`, `ground_truth.npz`, `manifest.json` |

Descriptor archives store ordered absolute paths, image SHA-256 digests,
unit float32 vectors of width 512, extraction settings, model and checkpoint
identity and software versions. Coordinate and ground truth archives bind view
IDs to the rows. Validation uses CSR offsets and database indices at 25 m.
Archives load with `allow_pickle=False`. Manifests bind the dataset, counts,
ordering and archive hashes. Preparation rechecks source paths and file
hashes before reusing a published cache. Device and batch size apply to
new extraction. Use a separate directory for changed inputs or a new extraction.
Do not commit the data or caches.

### Geographic triplet sampling

The provisional defaults allow positives at distances **≤ 25 m** and
negatives at **≥ 50 m**. The open interval between them is excluded.
A distinct view at the same coordinates is eligible. The anchor itself is
always excluded. A spatial tree finds nearby rows. Compact arrays store
positive rows and excluded negative rows. Sampling selects a uniform rank
among the remaining negatives without enumerating all distant pairs.

At these radii, all **59,650** anchors have both kinds of candidates.
Each has 9 positives and 59,602 to 59,640 negatives. This gives 536,850
directed positive pairs and 3,557,221,582 implicit negative pairs. The
[seed 42 report](results/sf_xl/small/train/triplets.json) records the first
three draws and training manifest hash. All 59,650 sampled triplets passed
an independent distance check.

```python
from torch.utils.data import DataLoader
from cosplace_vpr.triplets import TripletDataset

triplets = TripletDataset(seed=42, return_distances=True)
print(triplets.geography.summary())
item = triplets[0]
print(item["indices"], item["distances_m"])
batch = next(iter(DataLoader(triplets, batch_size=16)))
print(batch["anchor"].shape)  # (16, 512)
```

Each item returns `anchor`, `positive` and `negative` tensors of shape
`(512,)`, their three zero-based train indices and optionally the positive
and negative distances in meters. The same seed, epoch and anchor reproduce
the same random draw regardless of access order. Use `set_epoch(n)` to
change draws. The optional `negative_selector` callback accepts the anchor,
positive, geographic index, train descriptors and generator. Every draw
passes the same geographic validation. The dataset opens neither JPEGs nor
model weights.

### Frozen Small Validation baseline

[Measured metrics](results/sf_xl/small/val/baseline/metrics.json) use exact
FAISS CPU `IndexFlatL2` and all 7,993 queries, including any with empty
ground truth. There were **74,326** positive pairs and **0** empty queries.
The theoretical maximum Recall was 100%.

| Metric | Successful queries | Recall |
| --- | ---: | ---: |
| Recall@1 | 7,251 | 90.72% |
| Recall@5 | 7,655 | 95.77% |
| Recall@10 | 7,734 | 96.76% |
| Recall@20 | 7,807 | 97.67% |

MRR@20 was **0.929237**. Index construction and search took **0.399797 s**
on this run. Timing varies by machine. The evaluator writes `metrics.json`,
`predictions.npz` and `per_query.csv` in `results/sf_xl/small/val/baseline/`.
Use `--output` to keep another run separate. Validation and Test V1 have
different images, ground truth and denominators.

### Split audit

The [raw-image audit](results/sf_xl/small/split_audit.json) found no shared
resolved paths or JPEG SHA-256 hashes across the five image collections.
All within-split view IDs and JPEG hashes were unique. One basename recurs
in Train and the Test V1 database, panorama `FigipgtdQLJe3ta_Ywko-Q` at
heading 0°. Both the JPEG bytes and decoded RGB pixels differ. These are
related views, and both records remain in their official splits.

Train and Validation have no image pair within 25 m. The closest pair is
about 40.54 m apart. Of the Test V1 images, 7,878 database views and 270
queries lie within 25 m of a Train view. The Train and Test V1 databases
share 400 panorama IDs. The [SF-XL split definition in the CosPlace paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Berton_Rethinking_Visual_Geo-Localization_for_Large-Scale_Applications_CVPR_2022_paper.pdf#page=3)
allows geographic overlap across the city. Proximity alone does not establish
image duplication. The audit reports overlaps and exits with an error on
exact duplicates. Review its output before preparing a new download.
Test V1 descriptors never enter the training sampler.

### Keeping the experiment branches synchronized

Commit shared data changes on `main`. Merge that commit into each experiment
independently, without merging experiment branches into one another. For
future updates, run the following from the project root after committing on
`main` and checking the working tree is clean.

```bash
source .venv/bin/activate
export TORCH_HOME="$PWD/.torch"
for branch in global large small; do
  git switch "$branch" || break
  git merge main || break
  python -m pytest -o addopts="" -q -rs || break
done
```

The cache directories are shared across checkouts. Tests use synthetic data
by default. The integration suite also checks the prepared local caches when
available and writes temporary evaluation outputs.

## Prepare SF-XL Small Test V1

**Small Test V1 is for pipeline verification only.** Its database differs
from Full Test V1, so it cannot directly reproduce the full benchmark results
in the CosPlace paper. Keep Test V1 separate from training and model selection.
Preparation and evaluation are separate commands.

Use the existing local dataset. The command expects the following layout.

```text
data/sf_xl/small/test/
├── database/
└── queries_v1/
```

After installing or updating with `python -m pip install -r requirements.txt`,
run from the project root.

```bash
export TORCH_HOME="$PWD/.torch"
cosplace-prepare-sf-xl --device mps
```

Use `--device cpu` for CPU inference (the default). Use `--root` for a different
location of the Small test folder and `--output` to keep a separate cache, for
example when comparing CPU and MPS runs. The CLI reports file counts, progress
and queries without positives. Reruns check each split independently and reuse
matching descriptor files.

The loader follows the [pinned path reader](https://github.com/gmberton/CosPlace/blob/52b56e95ea62245281281f3bafd7b9390d19a0fd/datasets/dataset_utils.py#L10-L47).
It sorts recursive `*.jpg` paths as strings. If `database_images_paths.txt` or
`queries_v1_images_paths.txt` exists beside its split directory, the relative
paths in that file determine row order. The loader rejects incomplete, duplicate
or stale lists. An image name starts with `@easting@northing@` in UTM meters.
Both splits retain their native image resolution. Database batches contain up
to 16 images and queries run one at a time.

Following [CosPlace TestDataset](https://github.com/gmberton/CosPlace/blob/52b56e95ea62245281281f3bafd7b9390d19a0fd/datasets/test_dataset.py#L23-L35),
the loader uses scikit-learn's Euclidean radius search over float64 database
UTM coordinates. Every database row within **25 meters**, including the
boundary, is a positive. Queries without positives retain their row.

The local Small split used for verification contained **27,191 database images**
and **1,000 queries**, with **10,473 positive pairs** and **34 queries without
positives**. The loader computes these counts from the files on each run.

### Prepared files

The default output directory is `cache/sf_xl/small/test_v1/`.

| File | Contents |
| --- | --- |
| `database.npz` | Ordered database paths, image hashes, descriptors and extraction metadata |
| `queries_v1.npz` | Ordered query paths, image hashes, descriptors and extraction metadata |
| `ground_truth.npz` | Both path arrays, UTM coordinates, threshold, positive indices, row offsets and empty query indices |
| `manifest.json` | Split identity, counts, empty query indices, order sources, extraction settings and SHA-256 of each archive |

Load the files together to verify hashes, row alignment and metadata without
loading images or the model.

```python
from cosplace_vpr.prepare import load_prepared

database, queries, truth = load_prepared()
print(database.descriptors.shape, queries.descriptors.shape)
print(queries.paths[0], truth.positives(0))
print(truth.queries_without_positives)
```

All indices are zero-based. For query row `i`, the slice
`indices[indptr[i]:indptr[i + 1]]` in `ground_truth.npz` contains **database**
row numbers. Equal adjacent offsets indicate an empty row. The arrays
`database_paths` and `query_paths` match their descriptor archives exactly.
Each row of `database_utms` and `query_utms` stores easting followed by northing.
All arrays load with `allow_pickle=False`.

## Extract descriptors

Replace `query.jpg`, `a.jpg`, `b.jpg` and `c.jpg` below
with existing file paths. Relative paths start in your current directory.
On macOS, drag a photo from Finder into Terminal to insert its full path.

```bash
cosplace-extract query.jpg --device cpu --batch-size 1 -o cache/query.npz
cosplace-extract a.jpg b.jpg c.jpg --device cpu --batch-size 16 -o cache/database.npz
```

Select `cpu` (default), `mps` on Apple Silicon, or `cuda` or `cuda:0` with
CUDA-enabled PyTorch. An unavailable device raises an error. Batches contain
consecutive images of the same dimensions, up to the requested batch size.
Reduce the batch size for large images.

```python
from cosplace_vpr import CosPlaceExtractor, DescriptorCache, extract_cached

net = CosPlaceExtractor(device="cpu")
one = net.extract("query.jpg")                      # (512,)
many = net.extract_batch(["a.jpg", "b.jpg"])        # (2, 512)

result = extract_cached(["a.jpg", "b.jpg"], "cache/pair.npz", device="cpu")
saved = DescriptorCache.load("cache/pair.npz")
print(saved.paths[0], saved.descriptors[0].norm(), saved.metadata)
```

The extractor accepts file paths and Pillow images. Results are CPU
`torch.float32` tensors in input order. The CLI and `extract_cached` take
paths and store a single `.npz` archive with four entries.

| Entry | Contents |
| --- | --- |
| `descriptors` | Float32 matrix of shape `(N, 512)` |
| `paths` | Absolute paths in row order, including duplicates |
| `image_sha256` | SHA-256 of each original image file |
| `metadata` | JSON with creation time, format version, model identity, preprocessing, device, batch size and software versions |

Rerunning with the same output checks paths, file hashes and settings. A match
skips model loading. A change recomputes the full set and atomically replaces
the archive. Use separate files for database and query sets.
`DescriptorCache.load` reads a saved set without the images or weights.
NumPy users can also open it with `np.load(path, allow_pickle=False)`.

## Reproducibility

Torch Hub calls [`get_trained_model`](https://github.com/gmberton/CosPlace/blob/52b56e95ea62245281281f3bafd7b9390d19a0fd/hubconf.py#L18-L45)
at commit [`52b56e95ea62245281281f3bafd7b9390d19a0fd`](https://github.com/gmberton/CosPlace/commit/52b56e95ea62245281281f3bafd7b9390d19a0fd)
with `backbone="ResNet18"` and `fc_output_dim=512`. The loader checks the
[v1.0 SF-XL checkpoint](https://github.com/gmberton/CosPlace/releases/download/v1.0/resnet18_512_cosplace.pth)
against SHA-256 `db09310a175e325fe25e7a460b41886ab9357b19c41d370a9ed3ed81bc9abf9f`
before loading. The [original aggregation layer](https://github.com/gmberton/CosPlace/blob/52b56e95ea62245281281f3bafd7b9390d19a0fd/cosplace_model/cosplace_network.py#L39-L51)
performs the final L2 normalization. The extractor checks shape, dtype and unit norms.

The [Test V1 evaluator](https://github.com/gmberton/CosPlace/blob/52b56e95ea62245281281f3bafd7b9390d19a0fd/eval.py#L40-L43)
selects `queries_v1` and leaves resizing disabled.
[`TestDataset`](https://github.com/gmberton/CosPlace/blob/52b56e95ea62245281281f3bafd7b9390d19a0fd/datasets/test_dataset.py#L12-L15)
uses [RGB conversion, ToTensor and channel normalization](https://github.com/gmberton/CosPlace/blob/52b56e95ea62245281281f3bafd7b9390d19a0fd/datasets/test_dataset.py#L40-L58)
at native resolution, with no crop or padding. The RGB means are
`(0.485, 0.456, 0.406)` and standard deviations are `(0.229, 0.224, 0.225)`.
The [dataset utilities](https://github.com/gmberton/CosPlace/blob/52b56e95ea62245281281f3bafd7b9390d19a0fd/datasets/dataset_utils.py#L5-L7)
allow truncated JPEGs. To follow the [official inference order](https://github.com/gmberton/CosPlace/blob/52b56e95ea62245281281f3bafd7b9390d19a0fd/test.py#L23-L43),
extract database images in batches (default 16) and queries with `--batch-size 1`.

## Tests

```bash
python -m pytest -q                    # offline unit tests
python -m pytest -q -m integration -rs # official model on available devices
python -m pytest -o addopts="" -q -rs # all tests, including integration
```

The integration tests compare against a direct forward pass and check frozen
parameters, evaluation mode, shapes, norms, repeatability and batch consistency.
Comparisons allow small floating-point differences between batch sizes.
Dataset tests use temporary JPEGs and include a comparison with the pinned
CosPlace `TestDataset`. Retrieval unit tests use synthetic descriptors.
The baseline integration test repeats the complete evaluation in temporary
output directories when the local prepared cache is available and skips
otherwise. No SF-XL download is needed to run the tests.

## M08-A — Three-seed results on SF-XL Small Validation

All nine selected checkpoints improved Recall@1 over the frozen **90.7169%**
on this validation split. The table gives means ± sample standard deviations
across seeds 42, 123 and 456. Changes are in percentage points.

| Adapter | Parameters | Selected R@1 (%) | ΔR@1 (pp) | Selected MRR@20 | Final R@1 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Global | 262,656 | 90.8295 ± 0.0331 | +0.1126 ± 0.0331 | 0.930359 ± 0.000197 | 90.4833 ± 0.0506 |
| Large | 16,512 | 90.8336 ± 0.0315 | +0.1168 ± 0.0315 | 0.930145 ± 0.000179 | 90.7753 ± 0.0382 |
| Small | 1,056 | 90.8462 ± 0.0191 | +0.1293 ± 0.0191 | 0.930126 ± 0.000139 | 90.8211 ± 0.0402 |

Small averaged one additional correct first match over Large. Global
selected epoch 1 in every run and finished below the frozen baseline each
time. These are exploratory validation results. The same split determined
checkpoint selection, and nearby queries may be correlated.

The [complete report](results/sf_xl/small/classical/m08a_final/README.md)
includes per-seed scores, paired query changes, learning curves and
reproduction commands. All 18 checkpoints reproduced their recorded
validation metrics. The [frozen M09-A manifest](results/sf_xl/small/classical/m08a_final/evaluation_manifest.json)
retains all nine selected checkpoints. The weights remain local.
Test V1 stayed reserved until the M09-A evaluation below.

## M08-A — Train a classical adapter from M07 caches

See the [seed 42 comparison](results/sf_xl/small/classical/m08a/README.md)
for measured validation scores, learning curves, diagnostics, checkpoint
hashes and commands to repeat each experiment.

The shared trainer accepts a zero-initialized adapter. Each experiment branch
provides its own `cosplace_vpr.train_adapter` entry point. Use the existing
environment and verified `cache/sf_xl/small/{train,val}` directories. No images,
feature extraction, downloads or Test V1 files are required for training.

```bash
git switch global  # repeat separately on large and small
source .venv/bin/activate
export OMP_NUM_THREADS=4
python -m cosplace_vpr.train_adapter --help
python -m cosplace_vpr.train_adapter --device cpu --seed 42 --pilot
# Inspect the printed run directory, especially sampling_diagnostics.json and
# training_history.csv. Continue the same run with the same code and settings.
python -m cosplace_vpr.train_adapter --device cpu --seed 42 --resume "$RUN_DIR"
```

Set `RUN_DIR` to the directory printed by the pilot. Omitting both mode flags
runs continuously. Each invocation without `--resume` creates a new directory in
`results/sf_xl/small/classical/<branch>/` named by seed, strategy, configuration
digest and UTC time. Completed runs cannot be resumed. The CPU is the default.
Use `--device mps` or `--device cuda` on a compatible backend. Exact retrieval
and frozen candidate search always use CPU FAISS with one thread. Use the
same software, hardware and thread settings for comparisons across branches.

### Protocol and interpretation

* The positive is a different training row at most 25 m away. All negatives
  are at least 50 m away. Both policies use the same M07 seed, epoch and
  anchor. Epochs start at 1. Each calls `set_epoch` and shuffles all eligible
  anchors once with seed + epoch, zero workers and no dropped rows.
* `--strategy random` draws a uniform geographic negative. The default
  `--strategy semi-hard --pool-size 128` searches the frozen training set in
  chunks with exact inner product. The bound includes self and nearby rows
  before geographic filtering. Among valid candidates satisfying
  `s_pos - margin < s_neg < s_pos`, draw uniformly. An empty set uses the
  same random draw as M07. The pilot profiles both policies on the ordered
  first epoch before updating any weights. Each history row hashes ordered
  little-endian int64 triplets for comparison across runs.
* One adapter processes the concatenated anchor, positive and negative batch.
  The objective is the mean of `relu(s_neg - s_pos + 0.2)` on its normalized
  outputs. Active means strictly positive loss. Easy means zero loss, hard
  means `s_neg >= s_pos`, and the other active triplets are semi-hard.
  Defaults are AdamW, learning rate 0.001, weight decay 0.0001, float32,
  residual scale 0.1 and batch size 256. Only adapter parameters are updated.
* Epoch 0 checks the full frozen validation scores and first-hit ranks.
  Every validation transforms both splits in evaluation mode and scores all
  queries using M04 exact L2 search. Maximize unrounded Recall@1 then
  MRR@20, keeping the earliest tie including epoch 0. Stop at 30 epochs
  or after 5 epochs without a better score. Test V1 is excluded from selection.
* Training loss and similarities are sample means measured before each update.
  Gradient norm is the mean step L2 norm over all parameter gradients. Weight
  norm includes bias and update norm is net displacement over the epoch.
  Residual norms, scaled residual norms and input/output cosines are means on
  the validation database. Variance is the mean population variance over the
  512 coordinates. Effective rank is `exp(-sum(p * log(p)))` for the positive
  eigenvalues of the centered population covariance normalized to sum to 1.
  A constant matrix has rank 0.
* Warnings flag zero-gradient or zero-update steps, mean gradient below
  1e-10, zero net update, under 1% active triplets, mean scaled correction
  above 1, variance below 1e-8, effective rank below 2 and validation below
  initialization. These are diagnostic thresholds. Nonfinite values stop the run.
* Each run stores configuration and provenance in `config.json`, both initial
  distributions in `sampling_diagnostics.json`, per-epoch measurements in
  `training_history.csv` and `validation_metrics.json`, and selection details
  in `summary.json`. Training seconds cover sampling and optimization.
  Validation seconds cover transformation, retrieval and descriptor diagnostics.
  Both exclude setup and the initial mining comparison. Local
  `best_checkpoint.pt` and `final_checkpoint.pt` include adapter and optimizer
  states, epoch, history and provenance. Resume continues from the final
  completed epoch and checks metadata against the original configuration.


## M09-A — Classical adapters on SF-XL Small Test V1

All nine validation-selected checkpoints were evaluated without training or
feature extraction. The frozen M04 baseline matched all 20,000 ordered
indices and distances exactly. Results below use all 1,000 queries, including
34 without positives. Recall is in percent. Changes are percentage points.

| Model | R@1 mean ± sample SD | ΔR@1 | R@5 | R@10 | R@20 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen CosPlace | 67.700 | — | 77.800 | 81.800 | 85.000 | 0.723361 |
| Global | 67.933 ± 0.058 | +0.233 | 77.633 | 81.567 | 85.067 | 0.723369 |
| Large | 67.967 ± 0.306 | +0.267 | 77.467 | 81.633 | 85.067 | 0.724057 |
| Small | 68.000 ± 0.173 | +0.300 | 77.467 | 81.267 | 84.833 | 0.724294 |

Global and Small improved Recall@1 for all three seeds. Large improved
twice and tied once. Small also improved MRR@20 for every seed. All nine
runs reduced Recall@5 and Recall@10. The exploratory paired intervals for
each architecture's mean top-1 change include zero. The test queries share
geography with training locations and the Small and Full benchmarks differ.

See the [measured evaluation](results/sf_xl/small/classical/m09a/README.md)
for individual checkpoints, geographic groups, uncertainty, diagnostics,
inference timings and [reproduction commands](results/sf_xl/small/classical/m09a/README.md#reproduction).

## M06-B.2 and M08-B — Short quantum pilots

The [pilot results and reproduction commands](results/sf_xl/small/quantum/pilot/README.md)
cover three epochs on the same 2,048 training anchors and a complete
Small Validation evaluation. The [probability adapter](src/cosplace_vpr/quantum_adapter.py)
wraps the unchanged branch core. The M06-B.1 sections below describe the
earlier state-only interface.

After installing `requirements-quantum.txt`, use the corresponding branch
class. For example, on `large` run

```python
import torch
from cosplace_vpr.quantum_core import LargeQuantumCore
from cosplace_vpr.quantum_adapter import QuantumResidualAdapter

adapter = QuantumResidualAdapter(LargeQuantumCore(seed=42, num_layers=3))
x = torch.nn.functional.normalize(torch.randn(8, 512), dim=1)
reference = adapter.prepare_reference(x)
y = adapter(x, reference=reference)
assert y.shape == x.shape
```

For repeated batches, prepare the frozen bank once and supply
`adapter(x[ids], reference=reference, indices=ids)`. The cache checks the
snapshot, layout and input values. A standalone call without a bank computes
a fresh frozen reference. The pilot always passes the bank.

## M06-B.1 — Quantum simulator cores

All three cores passed [final verification](results/sf_xl/small/quantum/m06b1/README.md)
on synthetic inputs and the same 1,024 M07 training descriptors. The report
includes circuit diagrams, block norm distributions, gradient checks,
CPU benchmarks and reproduction commands.

**M06-B.1 scope.** This milestone ends at the simulator
state. It produces no corrected descriptor. The classical adapters, weights and
reports remain independent of these modules.

Install the CPU reference environment from the project root using Python 3.11.
The quantum pins extend the unchanged classical requirements. PennyLane 0.43.1
imports `gast` during startup, so it is pinned explicitly. These commands do
not require imagery, model weights, a GPU or a quantum device.

```bash
source .venv/bin/activate
python -m pip install -r requirements-quantum.txt
python -m pip check
python -m pytest -q -rs -k test_quantum
```

[Shared implementation](src/cosplace_vpr/quantum.py) uses PyTorch 2.8.0 and
PennyLane `default.qubit` with the Torch interface, analytic backpropagation
and no shots. Only CPU execution is supported here. The optional
`quantum` package extra installs the direct dependencies. Use the requirements
file for the full pinned environment.

```python
import torch
from cosplace_vpr.quantum import QuantumConfig, QuantumCore

config = QuantumConfig(num_qubits=7, num_layers=3, seed=42, init_std=0.01,
                       chunk_size=5)
core = QuantumCore(config)
x = torch.nn.functional.normalize(torch.randn(2, 512), dim=1)
out = core(x)
assert out.states.shape == (2, 4, 128)
assert torch.equal(out.original_descriptors, x)
```

Each experiment branch supplies its own class in `cosplace_vpr.quantum_core`.
For a batch of size B the input is a real floating-point CPU tensor of shape
`(B, 512)`. Blocks are consecutive slices in original order.

| Branch | Core | Qubits | State and original block shape | Default angles |
| --- | --- | ---: | --- | ---: |
| global | GlobalQuantumCore | 9 | (B, 1, 512) | 81 |
| large | LargeQuantumCore | 7 | (B, 4, 128) | 63 |
| small | SmallQuantumCore | 5 | (B, 16, 32) | 45 |

### State and parameter conventions

* `original_blocks` is a view of the input. Treat both as read-only.
  `block_norms`, `valid_block_mask` and its complement `zero_block_mask` have
  shape (B, blocks). Norms and amplitudes use float64. Each nonzero block b
  becomes b / ‖b‖₂ with its signs intact. Scaling by the largest magnitude
  before computing the norm avoids underflow for tiny nonzero inputs.
  There is no epsilon cutoff. Only exact zeros receive a |0…0⟩ placeholder
  and retain norm zero. The same circuit evolves these placeholders.
* `StatePrep` directly initializes ideal simulator memory with the normalized
  vector. Index i maps to its n-bit binary representation in wire order
  0 through n−1, most significant bit first. Physical amplitude preparation
  would require a separate implementation and carries additional cost.
* Each layer applies RY to all wires in increasing order, then RZ to all,
  then RY to all. CNOTs follow sequentially from (0, 1) to (n−2, n−1).
  There is no wraparound. Zero angles leave the CNOTs in place.
* One float64 `theta[layer, wire, rotation]` is shared across every block
  and batch item. A local seeded generator initializes independent normal
  angles with mean zero and configurable standard deviation. The state dict
  contains `theta` and a separate gradient-free `_initial_theta` buffer.
  `initial_theta` returns a defensive copy. Restore with the same configuration.
  Only the trainable angles participate in simulation.
* For depth L and n qubits, there are 3Ln angles, 3Ln rotations and L(n−1)
  CNOTs per application, excluding state preparation. Gate totals scale with
  block count. The parameter count stays fixed. Optional `chunk_size` limits
  the blocks broadcast per simulator call. Autograd retains the graphs of
  all chunks until backward, so this does not cap total process memory.
* `states` contains differentiable complex128 amplitudes for internal
  verification. A hardware measurement cannot directly return this tensor.
  No readout, residual rule or identity-preservation claim is implied.

The tests use explicit three-qubit matrices and diagnostic scalar functions
of real and imaginary state components. The cache smoke tests use rows 0–3 and skip if the archive is absent.
The final audit samples 1,024 evenly spaced training rows. To run the
diagnostics and CPU benchmark on an experiment branch, execute
`python -m scripts.m06b1 "$(git branch --show-current)"` from the project root.
The diagnostic requires the existing M07 training cache.

## M06-B.1 — Large quantum core

This branch adds [LargeQuantumCore](src/cosplace_vpr/quantum_core.py) alongside
the unchanged [LargeResidualAdapter](src/cosplace_vpr/adapters.py).
The descriptor splits into 4 consecutive 128-D blocks. All blocks use
the same 7-qubit circuit and the same angles.
At depth three, the single parameter tensor has shape `(3, 7, 3)`
and contains 63 angles. Each application uses 63 rotations and 18 CNOTs.
Each descriptor uses 252 rotations and 72 CNOTs, excluding amplitude preparation.
The simulator stops at the state. Readout remains open.

```python
import torch
from cosplace_vpr.quantum_core import LargeQuantumCore

core = LargeQuantumCore(num_layers=3, seed=42, init_std=0.01)
batch = torch.nn.functional.normalize(torch.randn(2, 512), dim=1)
assert core(batch).states.shape == (2, 4, 128)
```
