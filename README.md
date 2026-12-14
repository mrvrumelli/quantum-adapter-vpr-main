# Frozen CosPlace for visual place recognition

Extract 512-dimensional, L2-normalized descriptors using the official SF-XL
ResNet18-512 weights. The package keeps the original model frozen in evaluation
mode and runs each forward pass under `torch.inference_mode()`. It also prepares
SF-XL Small Test V1 descriptors and geographic ground truth for pipeline verification.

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

## Prepare SF-XL Small Test V1

**Small Test V1 is for pipeline verification only.** Its database differs
from Full Test V1, so it cannot directly reproduce the full benchmark results
in the CosPlace paper. Keep Test V1 separate from training and model selection.
This command stops after preparation. It performs no retrieval or recall scoring.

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
CosPlace `TestDataset`. No SF-XL download is needed to run the tests.
