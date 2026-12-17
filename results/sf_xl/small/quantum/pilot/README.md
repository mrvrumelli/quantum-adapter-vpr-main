# M06-B.2 + M08-B | Short probability adapter pilots

**All three models trained. Recall@1 was unchanged.** Each model reduced
loss slightly on the same training triplets. Small recorded one additional
successful validation query at each of R@5 and R@10, with a decrease in
MRR@20. Changes this small in a single three-epoch pilot do not establish
a retrieval improvement.

## Small Validation after three epochs

Recall is in percent. The epoch-zero row uses the verified M07 frozen
baseline with the same validation manifest.

| Model | Angles | Batch | Initial loss | Final loss | R@1 | R@5 | R@10 | R@20 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen CosPlace | — | — | — | — | 90.7169 | 95.7713 | 96.7597 | 97.6730 | 0.92923688 |
| Global | 81 | 128 | 0.01420681 | 0.01420529 | 90.7169 | 95.7713 | 96.7597 | 97.6730 | 0.92923922 |
| Large | 63 | 128 | 0.01420681 | 0.01420406 | 90.7169 | 95.7713 | 96.7597 | 97.6730 | 0.92923905 |
| Small | 45 | 64 | 0.01420681 | 0.01420322 | 90.7169 | 95.7838 | 96.7722 | 97.6730 | 0.92922258 |

## Optimization and CPU time

| Model | First gradient norm | First update norm | Scaled correction | Original cosine | Reference s | Training s | Validation s | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global | 9.630e−5 | 0.007441 | 0.000386 | 0.999999925 | 8.76 | 26.09 | 7.27 | 1187.27 |
| Large | 1.609e−4 | 0.006656 | 0.000749 | 0.999999719 | 7.02 | 19.66 | 5.18 | 1041.09 |
| Small | 2.878e−4 | 0.005775 | 0.001683 | 0.999998583 | 5.06 | 15.22 | 3.85 | 974.11 |

All three had 24.46% active triplets at both matched endpoints.
Training took the most time, followed by frozen reference simulation.
The measured timing winners gave Global and Large 48 optimizer steps each,
and Small 96 steps. For Small, batches of 64 and 128 were close at 424.14
and 423.97 triplets/s. The different step counts limit comparisons even
within this pilot. Thirteen focused tests passed on each experiment branch,
including active-triplet gradients, reference isolation, normalization and
the existing classical adapters. Three FAISS binding deprecation warnings
appeared per branch.

## Protocol

* Each branch wrapped its existing M06-B.1 core in the shared
  [probability adapter](../../../../../src/cosplace_vpr/quantum_adapter.py).
  One angle tensor serves every block. For each valid block, the correction is
  `‖b‖₂ (|ψ(θ)|² − |ψ(θ₀)|²)` in computational basis order. Invalid blocks
  contribute zero. Concatenate the corrections and L2-normalize their sum
  with the original descriptor after scaling the correction by 0.1.
* The same seed-42 sample of 2,048 eligible anchors was used in all three
  epochs. Positives within 25 m and negatives at least 50 m away came from
  all 59,650 training rows. The existing top-128 frozen semi-hard miner
  found candidates for 466, 455 and 485 draws respectively. Other draws used
  its geographic fallback. All three pilots reused the same ordered triplets.
* Each model precomputed 28,237 unique frozen reference vectors once in RAM.
  The cache bound the initial snapshot, architecture, contiguous block order
  and exact input rows. The pilots used 12,230 distinct training rows and
  16,007 distinct validation vectors. All 16,008 validation row positions
  were preserved, including a duplicate descriptor. No trainable probabilities
  were reused across steps.
* Only the depth-three circuit angles changed. Seed 42, AdamW, learning rate
  0.001, weight decay 0.0001, cosine triplet margin 0.2. The CPU simulator
  used PennyLane default.qubit, Torch backpropagation, four threads, float64
  angles, complex128 states and float32 output descriptors.
* Batch selection compared 32, 64 and 128 triplets using one warm-up and the
  median of three forward and gradient calls per size. Each call processed
  three descriptors per triplet. No weights changed during timing. Throughput
  alone determined the batch size. Reference and evaluation batches used
  256 descriptors.
* The [endpoint losses](metrics.csv) use the identical 2,048 epoch-one triplets
  before the first update and after the last. [Online losses](training_history.csv)
  average pre-update batch losses on each epoch's own draws. Active means
  positive hinge loss. Correction norms and cosines are means over all
  validation rows. Timings separate reference preparation, optimizer epochs
  and final validation. They exclude one-time mining, loading, smoke timing,
  endpoint loss checks and checkpoint I/O. Peak memory is whole-process RSS.
* The actual circuit ran at initialization. After checking zero residual and
  identity, we reused the verified frozen epoch-zero metrics. We reloaded each
  epoch-three checkpoint and ran exact FAISS IndexFlatL2 once against the full
  Small Validation split, with 8,015 database rows and 7,993 queries.
  No Test V1 evaluation or model selection was performed.

[Configuration](configuration.json) and [provenance](provenance.json) record
the frozen baseline, measured batch rates, input fingerprints, source commits
and local checkpoint SHA-256 values. The reported run's checkpoints are in
`build/quantum-pilot/{global,large,small}/epoch3.pt` and stay out of Git.

## Reproduce

From the repository root with all four branches, Python 3.11 and the existing
M07 train and validation caches, run the following in a clean checkout. Use a
fresh directory to keep the recorded pilot intact. Batch timing is repeated
on each machine and may select different batch sizes.

```bash
set -e
git switch main
source .venv/bin/activate
python -m pip install -r requirements-quantum.txt
mkdir -p build
run=$(mktemp -d build/quantum-pilot.XXXXXX)
python -m scripts.quantum_pilot prepare --root "$run"
for branch in global large small
do
  git switch "$branch"
  OMP_NUM_THREADS=4 python -m pytest -q tests/test_quantum_adapter.py \
    tests/test_quantum_branch.py tests/test_adapters.py \
    tests/test_training.py::test_frozen_pool_and_complete_epoch_order
  python -m scripts.quantum_pilot "$branch" --root "$run"
done
git switch main
python -m scripts.quantum_pilot combine --root "$run"
```

The generated tables and JSON are in `$run/report`. The pilots use a single
seed and a smaller training budget than M08-A. They do not establish a fair
classical-versus-quantum comparison.
