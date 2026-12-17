# M06-B.1 | Quantum cores before readout

**Incomplete until readout is designed.** These cores return differentiable
simulator states, the original blocks, norms and masks. No production readout,
residual correction, final adapted descriptors, training or retrieval evaluation
was added or run. No raw image, CosPlace inference or Test V1 input was needed.

## Circuits

The links show the circuit drawn from each PennyLane QNode for **one block**.
The [gate counts](circuit_resources.csv) come from the recorded operations
and exclude amplitude preparation. R and CX denote rotations and CNOTs.

| Circuit | Blocks × width | Qubits | Angle shape | Parameters | R / CX per block | R / CX per descriptor |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| [Global](global_circuit.txt) | 1 × 512 | 9 | 3 × 9 × 3 | 81 | 81 / 24 | 81 / 24 |
| [Large](large_circuit.txt) | 4 × 128 | 7 | 3 × 7 × 3 | 63 | 63 / 18 | 252 / 72 |
| [Small](small_circuit.txt) | 16 × 32 | 5 | 3 × 5 × 3 | 45 | 45 / 12 | 720 / 192 |

Each of three layers runs RY on every wire, then RZ on every wire, then RY on
every wire. CNOTs follow in ascending order from (0,1) through (n−2,n−1).
The diagram packs disjoint gates horizontally. The [tests](../../../../../tests/test_quantum.py)
check the exact application order and angle indices. All blocks share one
tensor sampled with seed 42, normal mean 0 and standard deviation 0.01.
The non-trainable snapshot is saved separately and never used for a second pass.

Signed real amplitudes are normalized separately per block with wire 0 as
the most significant bit. The simulator uses direct state initialization.
Preparing amplitudes on hardware has an additional physical cost that this
simulation does not measure. The complex state is an internal diagnostic.
See the [shared conventions](../../../../../README.md#state-and-parameter-conventions)
for precision, zero handling and chunking.

## Numerical verification

* Explicit three-qubit matrix multiplication matched simulated states to
  absolute tolerance 1e−13 for all eight basis inputs, a uniform superposition
  and a signed vector at depths one and three. With zero angles, one CNOT
  chain maps |100⟩ to |111⟩. Tests also cover exact zeros and tiny nonzero
  blocks at scales of 1e−35 in float32 and 1e−300 in float64.
* Individual, batched and chunked states agreed within 1e−13 in the shared
  tests. Chunked and unchunked angle gradients agreed within 1e−12. Reordering
  examples and blocks reordered states correspondingly. Separate gradient
  contributions summed to the joint gradient of the same angles.
* All three branch classes consumed identical M07 Small Train rows 0–3.
  The loader streamed 8,192 descriptor bytes per sample of four rows. The
  [provenance](provenance.json) records their SHA-256 and the full archive
  digest supplied by the M07 manifest. Only the sampled bytes were hashed
  during this check. Input blocks and norms matched the reference slices.
  All states were finite. The largest absolute deviation from unit state norm
  for these rows was 6.66e−16. No sampled block had zero norm.
* A diagnostic linear combination of real and imaginary components produced
  finite, nonzero gradients in every layer on synthetic and cached inputs.
  [Central differences](gradient_diagnostics.csv) with step 1e−5 checked
  one angle per layer on each input set. The largest absolute discrepancy
  across 18 checks was 1.50e−10. Layer, wire and rotation indices start at zero.

### Redundant directions

Every individual angle had a nonzero gradient in these probes. The
[projected state Jacobians](architecture_summary.json) nevertheless had
numerical ranks **77/81**, **59/63** and **41/45** for Global, Large and
Small. We used two synthetic descriptors, 2P random real projections of
the real and imaginary state components for P angles, and a singular-value
threshold of 1e−10 times the largest singular value.

The four redundant directions per core are consistent with the CNOT chain.
A Z rotation on the first control and an X rotation on the last target
commute through the chain. Adjacent single-qubit rotation layers can absorb
these two rotations at each of the two internal layer boundaries. This
explains a local rank deficit without identifying four individually unused
angles. The rank measurement applies at the sampled initialization. All
specified gates and parameters remain in place.

## CPU performance

The host was an Apple M4 with 10 logical CPUs and 16 GiB RAM running
macOS 26.6.2 arm64. Measurements used four Torch threads, Python 3.11.9,
PyTorch 2.8.0, NumPy 2.2.6 and PennyLane 0.43.1. The simulator was
`default.qubit` with analytic Torch backpropagation. Inputs were float32,
angles and amplitudes float64, and states complex128.

[All 21 measurements](simulator_benchmarks.csv) cover batches of 1, 8, 16,
32, 64, 128 and 256 synthetic normalized descriptors per architecture. Each
batch size used a fresh process, two warm-ups and seven timed repetitions,
with all blocks broadcast together. The table shows medians and median
absolute deviations in milliseconds for **batch 256**.

| Core | Blocks | State shape | Forward ms | Backward ms | Peak RSS MiB |
| --- | ---: | --- | ---: | ---: | ---: |
| Global | 256 | 256 × 1 × 512 | 140.29 ± 1.17 | 442.84 ± 3.93 | 640.45 |
| Large | 1,024 | 256 × 4 × 128 | 109.78 ± 0.80 | 339.59 ± 1.40 | 593.25 |
| Small | 4,096 | 256 × 16 × 32 | 85.29 ± 0.78 | 254.71 ± 3.01 | 572.36 |

Forward includes encoding, simulation and validation with autograd enabled.
Backward covers only the gradient call on the diagnostic scalar. Neither
timing includes constructing that scalar. Peak RSS is the macOS process
high-water mark from `getrusage`, including imports and warm-ups. CPU results
are specific to this host and software. No GPU backend, quantum hardware,
hardware-level cost or training runtime was measured.

## Regression scope

| Branch | Source commit | Quantum passed | Classical passed | Failed | Skipped | Deselected |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| main | `009abdc` | 43 | 37 | 0 | 0 | 71 |
| global | `084bd3d` | 46 | 42 | 0 | 0 | 75 |
| large | `2e6392d` | 46 | 42 | 0 | 0 | 75 |
| small | `bff177b` | 46 | 42 | 0 | 0 | 75 |

[Full source SHAs, pytest selection and file checks](test_results.json) refer
to the tested code before the report commits. Shared tests repeat across
branches. The selection includes classical adapter shape, identity and gradient
tests, triplet sampling and frozen artifact checks. We restricted the run to
cases that avoid image loading, backbone execution, retrieval, Test V1, mining
and optimizer updates. All 160 files under the classical results directory,
including 18 checkpoint files and the M08-A and M09-A reports, matched
their pre-change SHA-256 inventory.

## Reproduction

Run from the root of a clean checkout with all four branches available and the
existing M07 cache at `cache/sf_xl/small/train/`. The diagnostic command requires
this cache. Tests alone skip the cache-dependent cases if the archive is
missing. The output directory below is ignored by Git. The reference report
and classical artifacts stay in place.

```bash
set -e
git switch main
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-quantum.txt
python -m pip check
mkdir -p build/m06b1
report=results/sf_xl/small/quantum/m06b1
selection=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["selection"])' "$report/test_results.json")
find results/sf_xl/small/classical -type f | LC_ALL=C sort | xargs shasum -a 256 > build/m06b1/before.sha
for branch in main global large small
do
  git switch "$branch"
  OMP_NUM_THREADS=4 python -m pytest -q -rs --tb=short -k "$selection" \
    --junitxml="build/m06b1/$branch-tests.xml"
  if [ "$branch" != main ]
  then
    python -m scripts.m06b1 "$branch"
  fi
done
git switch main
python -m scripts.m06b1 combine
find results/sf_xl/small/classical -type f | LC_ALL=C sort | xargs shasum -a 256 > build/m06b1/after.sha
cmp build/m06b1/before.sha build/m06b1/after.sha
shasum -a 256 build/m06b1/before.sha build/m06b1/after.sha
```

Compare `build/m06b1/report/` to the committed CSVs, JSON summaries and
diagrams. The XML files contain the selected test outcomes. Pytest prints
deselections separately. Timings, process memory and current commit IDs
may vary. Ignored local artifacts affect the file inventory digest.
