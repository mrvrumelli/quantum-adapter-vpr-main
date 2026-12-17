# M06-B.1 | Final verification of the quantum cores

**Global, Large and Small are ready for M06-B.2 readout design.** All three
passed the state, parameter-sharing and gradient checks on the same CPU.
The architecture still ends at a complex simulator state. The gradient
measurements establish state-level differentiability only. They cannot
establish whether any future measurement will have useful gradients.

This audit added diagnostics and tests. The production cores and classical
models are unchanged. No readout was selected or implemented. We did not add
a projection, residual rule or adapted descriptor, train a model, update
parameters with an optimizer, run retrieval, or access the Test V1 dataset.

## Architecture and gate order

Each of three layers applies RY to all wires in increasing order, then RZ to
all wires, then a second RY to all wires. CNOTs run sequentially from (0,1)
through (n−2,n−1), without a ring connection. Tests check each gate, wire
and angle index on the actual PennyLane tape. There is one trainable tensor
of shape (3, n, 3) per core, initialized from a normal distribution with
mean 0, standard deviation 0.01 and seed 42. Every block and every descriptor
uses that tensor.

| Core | Blocks × width | Qubits | Angles | Applications | Rotations / CNOTs per application | Rotations / CNOTs per descriptor | Gate depth |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global | 1 × 512 | 9 | 81 | 1 | 81 / 24 | 81 / 24 | 21 |
| Large | 4 × 128 | 7 | 63 | 4 | 63 / 18 | 252 / 72 | 19 |
| Small | 16 × 32 | 5 | 45 | 16 | 45 / 12 | 720 / 192 | 17 |

[Resource counts](circuit_resources.csv) exclude amplitude preparation.
The configured depth is three layers throughout. Gate depth counts the longest
sequence of dependent gates per application, allowing operations on disjoint
wires to overlap. It assumes no hardware connectivity, routing or gate-time
model. StatePrep directly initializes the ideal simulator. A physical state
preparation circuit would have an additional, unmeasured cost.

The diagrams show one block each. The plotting script checks the shared
tape against the drawings recorded on the [Global](global_circuit.txt),
[Large](large_circuit.txt) and [Small](small_circuit.txt) branches.

![Global circuit with nine wires](global_circuit.svg)
![Large circuit with seven wires](large_circuit.svg)
![Small circuit with five wires](small_circuit.svg)

## Signed amplitude encoding

From the 59,650-row M07 training archive, we selected 1,024 distinct indices
with `np.linspace(0, 59649, 1024, dtype=int)`. All three branches used the
same rows and a second set of 1,024 normalized synthetic descriptors generated
with Torch seed 42. [Provenance](provenance.json) records the row and index
hashes. The systematic subset covers the archive in stored order. Its
statistics describe only the selected inputs.

| M07 training | Blocks | Mean | Population SD | Min | 5th percentile | Median | 95th percentile | Max | Zeros |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global | 1,024 | 1.000000001 | 3.41e−8 | 0.999999901 | 0.999999945 | 1.000000000 | 1.000000057 | 1.000000093 | 0 |
| Large | 4,096 | 0.499291 | 0.026620 | 0.407202 | 0.455626 | 0.499477 | 0.541786 | 0.594787 | 0 |
| Small | 16,384 | 0.248194 | 0.029993 | 0.127826 | 0.198984 | 0.247713 | 0.297445 | 0.362061 | 0 |

[Full statistics](block_norm_statistics.csv) include both sources.
[Histogram counts](block_norm_histogram.csv) use 36 bins with identical
edges for both sources within each architecture. Global deviations are
magnified because whole input descriptors were already L2-normalized.
Small showed the widest relative spread of block norms. The original
norms remain available to M06-B.2.

![Original block norms by core and input source](block_norm_distributions.svg)

* All contiguous slices matched the original values and order. Float64
  amplitudes matched signed block values divided by independently computed
  L2 norms. Each architecture retained all 260,454 negative M07 components.
  Wire 0 is the most significant bit in the basis index.
* The maximum unit-norm errors were 8.88e−16 after encoding and 1.11e−15
  after simulation. All real and imaginary components were finite. Only
  exact zeros use a basis-zero placeholder with a false validity mask and
  original norm zero. Synthetic tests include signed inputs at scales
  1e−35 in float32 and 1e−300 in float64. Scaling by the largest absolute
  component protects tiny nonzero blocks from underflow during normalization.
* Independent three-qubit matrix products agreed within absolute tolerance
  1e−13 at depths one and three on all basis states, a uniform superposition
  and a signed vector. With all angles zero, a single forward CNOT chain
  maps |100⟩ to |111⟩. The chain remains active.
* Individual and batched executions agreed. Tests covered deterministic
  initialization, state restoration, input permutations, and chunked versus
  unchunked states and gradients at tolerances of 1e−13 and 1e−12 respectively.
  The largest discrepancy between joint and summed individual contributions
  for the two-block probes of Large and Small was 5.55e−16. Global used two
  descriptors for this check, with discrepancy 2.00e−15.

## State gradients

The [diagnostic script](../../../../../scripts/m06b1.py) sums weighted real
and imaginary components inside each descriptor. The real weights run
linearly from −1 to 1 within each block and the imaginary weights are their
cosines. We differentiated the mean scalar across each 1,024-row set,
accumulating the contributions in batches of 64. The objective repeats
across blocks, so a larger gradient norm cannot be interpreted as a better
architecture.

| Core | Synthetic norm | M07 norm | M07 layer 1 | Layer 2 | Layer 3 | M07 min / max absolute gradient | Mean M07 pairwise cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global | 0.09649 | 0.37063 | 0.20861 | 0.19612 | 0.23533 | 0.000333 / 0.10273 | 0.0261 |
| Large | 0.18458 | 0.54773 | 0.36966 | 0.31322 | 0.25546 | 0.000687 / 0.15246 | 0.0712 |
| Small | 0.24163 | 1.21555 | 0.74410 | 0.78129 | 0.55988 | 0.006369 / 0.43847 | 0.0508 |

[Gradient diagnostics](gradient_diagnostics.csv) give L2 norms, absolute
extrema and fractions by layer, qubit, rotation type and rotation slot.
The zero and near-zero fractions were both 0% for every aggregate gradient.
Near-zero means 0 < |g| < 1e−10. CSV indices are zero-based.

![Diagnostic gradients for synthetic and M07 inputs](gradient_norms.svg)

[Cross-input checks](gradient_consistency.csv) used 16 evenly spaced
individual examples per source, with all 120 distinct pairs. Cosines had
both signs in every group. No angle was zero on all 16 examples.
[Central differences](finite_differences.csv) checked one angle per layer
on each complete input set with step 1e−5. The largest absolute discrepancy
among 18 checks was 5.92e−12.

[Projected state Jacobians](architecture_summary.json) had ranks **77/81,
59/63 and 41/45** for Global, Large and Small. The probe used two synthetic
inputs, 2P random projections of the real and imaginary components for P
angles, and a threshold of 1e−10 times the largest singular value. The
four locally redundant directions are consistent with rotations about Z on
the first control and X on the last target commuting through the CNOT chain.
Adjacent rotation layers can absorb both at each of two internal boundaries.
This is a local rank measurement at seed 42. No individual angle was identified
as inactive and no gates were removed.

## CPU time, throughput and memory

We measured all 21 cases on the same Apple M4 with 10 logical CPUs and
16 GiB RAM, macOS 26.6.2 arm64, four Torch threads, Python 3.11.9,
PyTorch 2.8.0, NumPy 2.2.6 and PennyLane 0.43.1. The backend was
`default.qubit` with the Torch interface, analytic backpropagation and
no shots. Inputs were float32, angles and amplitudes float64, and states
complex128. Chunking was off. Each call broadcast all B × blocks inputs
together. Chunked execution was tested separately for numerical consistency.

[All benchmark measurements](simulator_benchmarks.csv) cover batches of
1, 8, 16, 32, 64, 128 and 256 synthetic descriptors. Each case used a fresh
process, two warm-ups and seven timed runs. Forward includes encoding, simulation
and validation with gradients enabled. Backward times the gradient call.
The paired time sums those two measurements within each repetition, excluding
construction of the scalar. Rates divide counts by the corresponding median
time. Times below are medians ± median absolute deviation in milliseconds.

![Forward and backward execution times and process memory](simulator_performance.svg)

**Start with batch 64 for CPU diagnostics.** It attained 98.8%, 95.1% and
97.2% of the highest observed paired descriptor throughput for Global, Large
and Small, respectively. All sizes were feasible. The table shows the highest
paired throughput measured for each core. Small differences across nearby
batch sizes can fall within timing variability.

| Core | Batch | Forward ms | Backward ms | Paired descriptors/s | Paired blocks/s | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Global | 128 | 44.56 ± 2.27 | 123.32 ± 2.89 | 774.2 | 774.2 | 535.61 |
| Large | 256 | 65.00 ± 4.60 | 194.06 ± 5.85 | 981.2 | 3,925.0 | 623.47 |
| Small | 128 | 24.71 ± 0.35 | 64.45 ± 1.10 | 1,433.0 | 22,928.8 | 490.91 |

The highest forward-only throughput occurred at 256 for each core.
The largest process high-water mark was 673.16 MiB for Global at 256.
RSS includes interpreter, libraries and warm-ups. It can vary independently
of batch size, as seen at Large 128. These are fresh measurements specific to
this host. Prior timings remain in Git at `9032417`. CPU simulation provides
no estimate of quantum hardware cost, GPU performance or training runtime.

## Interface audit for M06-B.2

The [shared core](../../../../../src/cosplace_vpr/quantum.py) exposes complex
`states`, `original_blocks`, `original_descriptors`, `block_norms`,
`valid_block_mask` and `zero_block_mask`. Treat the input views as read-only.
The sole parameter `theta` and registered `_initial_theta` buffer initially
match and have independent storage. The buffer has no gradients and contributes
no trainable parameters. Both survive state dictionary restoration.
`initial_theta` returns a defensive copy.

| Future interface | What remains to design |
| --- | --- |
| Computational basis measurements | Define output ordering, normalization and how the loss of sign and phase information affects the use of original inputs. |
| Pauli expectations | Specify observables, wires and the output width per block. A reduced width would require an explicit interface to the descriptor space. |
| Multi-qubit observables | Specify wire groups, observable ordering and compatible measurement settings. The current cores evolve separate blocks independently. Joint observables across entangled blocks would require a different circuit. |
| Frozen-reference measurements | Reuse the saved initial angles, define matched measurement settings and account for a separate reference execution. No reference pass ran in this audit. |

Within-block choices can reuse the existing state preparation and ansatz.
The current QNode returns simulator states. Hardware use would require a
measurement-specific execution interface. Direct access to statevectors
cannot be assumed. No candidate readout has been executed or validated.
Any later design must test its own gradient behavior, zero-block policy,
output dimensions and scaling.

## Regression and Git audit

| Branch | Tested commit | Quantum passed | Classical passed | Failed | Skipped | Deselected |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| main | `483425a` | 49 | 37 | 0 | 0 | 71 |
| global | `5f94cca` | 52 | 42 | 0 | 0 | 75 |
| large | `c7b9222` | 52 | 42 | 0 | 0 | 75 |
| small | `a8062c7` | 52 | 42 | 0 | 0 | 75 |

[Full SHAs, selection and hash checks](test_results.json) identify the
measured code before report publication. Shared tests repeat across branches.
The selection includes the independent three-qubit reference, state and
gradient tests, classical adapter architectures and gradients, triplet
sampling and frozen artifact checks. We deselected tests outside the chosen
verification scope, including image loading, backbone inference, optimizer
updates, mining, retrieval and Test V1 runs.

* Each branch contains the shared commit and identical shared core, diagnostic,
  test and dependency files. Each experiment retains its own named class.
  All pre-quantum files under `src/`, `scripts/` and `tests/` and the
  classical requirements file matched the recorded pre-quantum commits.
* All 160 classical files matched the previous SHA-256 inventory. The 18
  trained checkpoints, frozen M08-A evaluation manifest and 50 saved M09-A
  output files also matched their recorded hashes individually.
* All seven training and validation cache files matched both M08-A and M09-A
  provenance. No descriptor was regenerated. The prohibition on Test V1 access
  means the current Test V1 cache bytes were **not independently rehashed**.
  Only saved classical report artifacts were checked.

## Reproduction

Run from the root of a clean checkout with all four branches and full Git
history. The complete preservation check requires the original ignored local
checkpoints, saved classical outputs and M07 train and validation caches.
The core diagnostics alone need only the training cache. The commands write
fresh output to the ignored `build/m06b1-final/` directory.

```bash
set -e
set -o pipefail
git switch main
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-quantum.txt
python -m pip check
out=build/m06b1-final
mkdir -p "$out"
report=results/sf_xl/small/quantum/m06b1
selection=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["selection"])' "$report/test_results.json")
find results/sf_xl/small/classical -type f | LC_ALL=C sort | xargs shasum -a 256 > "$out/before.sha"
for branch in main global large small
do
  git switch "$branch"
  git rev-parse HEAD > "$out/$branch-commit.txt"
  OMP_NUM_THREADS=4 python -m pytest -q -rs --tb=short -k "$selection" \
    --junitxml="$out/$branch-tests.xml" | tee "$out/$branch-tests.log"
  if [ "$branch" != main ]
  then
    python -m scripts.m06b1 "$branch"
  fi
done
git switch main
python -m scripts.m06b1 combine
python -m scripts.m06b1_regression
python -m scripts.m06b1_plots
```

Compare the generated files in `build/m06b1-final/report/` to this directory.
Timings, memory and checked-out commit IDs may differ. The report narrative
summarizes the recorded run and is maintained separately.
