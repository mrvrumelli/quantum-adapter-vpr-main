# Frozen CosPlace for visual place recognition

Extract 512-dimensional, L2-normalized descriptors using the official SF-XL
ResNet18-512 weights. The package keeps the original model frozen in evaluation
mode and runs each forward pass under `torch.inference_mode()`. This milestone
covers feature extraction and caching. SF-XL Test V1 retrieval and recall
measurement are separate steps.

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
```

The integration tests compare against a direct forward pass and check frozen
parameters, evaluation mode, shapes, norms, repeatability and batch consistency.
Comparisons allow small floating-point differences between batch sizes.
