# PPS Architecture

## Package Layout

```
pps/
├── __init__.py              # Public API: PPSSolver, SolverResult, PPSResult
├── __main__.py              # Entry point: python -m pps
├── cli.py                   # Click-based CLI (solve, convergence, validate, benchmark)
├── solver.py                # High-level PPSSolver API
├── constants.py             # Ground truth bitstrings, circuit paths, default deltas
├── circuit_prep.py          # QASM loading, transpilation, Clifford separation
├── convergence.py           # Multi-delta convergence testing
├── cross_validation.py      # Multi-backend cross-validation
├── benchmark.py             # Benchmark suite
├── backends/
│   ├── __init__.py          # detect_backends(), get_backend() factory
│   ├── base.py              # PPSBackend ABC, PPSResult dataclass
│   ├── cuda_backend.py      # CUDA backend (cuQuantum pauliprop.experimental)
│   ├── pauli_prop_backend.py  # Rust backend (pauli-prop package)
│   └── numpy_backend.py     # Pure NumPy reference implementation
└── tests/
    ├── conftest.py           # Shared fixtures (solvers, helpers)
    ├── test_pps_accuracy.py  # P2-P5 accuracy + backend consistency tests
    └── benchmark_pps.py      # Standalone benchmark runner
```

## Backend Abstraction

### `PPSBackend` ABC (`backends/base.py`)

All backends implement the `PPSBackend` abstract base class:

```python
class PPSBackend(ABC):
    @property
    def name(self) -> str: ...          # "cuda", "pauli_prop", "numpy"
    def is_available(self) -> bool: ... # Check dependencies
    def compute_z_expectation(self, qc, qubit_idx, delta, max_terms,
                               truncation_mode) -> PPSResult: ...
```

Each backend receives a Qiskit `QuantumCircuit` and returns a `PPSResult`
dataclass with the Z expectation value, predicted bit, term counts, timing,
and metadata.

### `PPSResult` dataclass (`backends/base.py`)

Per-qubit computation result:

| Field | Type | Description |
|-------|------|-------------|
| `qubit` | int | Qubit index |
| `status` | str | `"success"` or `"error"` |
| `z_expectation` | float | Computed `<Z_i>` value |
| `predicted_bit` | str | `"0"` if z > 0, `"1"` if z < 0, `"?"` if z = 0 |
| `num_terms_final` | int | Pauli terms after final truncation |
| `max_num_terms` | int | Peak Pauli term count during propagation |
| `surviving_weight` | float | Sum of `|c_P|` for surviving terms |
| `elapsed` | float | Wall-clock time (seconds) |
| `delta` | float | Truncation threshold used |
| `truncation_mode` | str | `"absolute"` or `"relative"` |
| `backend_name` | str | Backend that produced this result |

### Backend factory (`backends/__init__.py`)

```python
get_backend("auto")        # Returns best available: cuda > pauli_prop > numpy
get_backend("cuda")        # Specific backend
detect_backends()          # Returns dict of all available backend instances
```

## CUDA Backend Details

The CUDA backend (`backends/cuda_backend.py`) uses NVIDIA's
`cuquantum.pauliprop.experimental` API (v26.1.0+) for GPU-accelerated Pauli
propagation.

### Key classes from cuQuantum

- **`LibraryHandle`**: GPU context manager; must be created before any
  propagation operations.
- **`PauliExpansion`**: Container for Pauli strings using packed `xz_bits`
  encoding --- each string is a row of `uint64` words with X-bits in the
  first half and Z-bits in the second half. Uses `little_endian_bitwise`
  sort order.
- **`CliffordGate`** / **`PauliRotationGate`**: Gate representations for
  propagation. Clifford gates cause no branching; rotation gates produce
  cos/sin splits.
- **`Truncation`**: Configured via `Truncation(pauli_coeff_cutoff=delta)`.

### CX qubit ordering convention

cuQuantum's `CliffordGate("CX", qubit_indices=(a, b))` uses **(target=a,
control=b)** ordering --- the **reverse** of Qiskit's `CX(control, target)`.
The CUDA backend reverses qubit indices when constructing CX gates:

```python
# Qiskit: CX(control=0, target=1)
# cuQuantum: CX(target=1, control=0)
pp_gate = CliffordGate("CX", qubit_indices=qubits[::-1])
```

CZ, SWAP, and iSWAP are symmetric and do not need reversal.

### Gate mapping

| Qiskit gate | cuQuantum representation |
|-------------|------------------------|
| CZ, H, S, X, Y, Z, SWAP, iSWAP | `CliffordGate` (no branching) |
| Rz, Rx, Ry, RZZ | `PauliRotationGate` (cos/sin branching) |
| U3(θ, φ, λ) | Decomposed to `Rz(λ) · Ry(θ) · Rz(φ)` |
| Sdg | `PauliRotationGate(angle=-π/2, "Z")` |

## Circuit Preparation Pipeline

The `circuit_prep` module handles loading and transforming circuits for the
backends:

```
load_circuit(name_or_path)
    ↓  Loads QASM from hackathon/ or data/ directories
    ↓  Returns Qiskit QuantumCircuit
    ↓
transpile_for_pps(qc)
    ↓  Transpiles to {rz, rx, cz} basis (required by Rust backend)
    ↓  Removes unsupported gates like u3
    ↓
separate_cliffords(qc)
    ↓  Absorbs CZ gates into a Clifford object
    ↓  Returns (Clifford, rotation-only circuit)
```

- **`load_circuit(name)`**: Accepts circuit names (P1-P10) or QASM file paths.
  Checks hackathon/ first, then data/.
- **`transpile_for_pps(qc)`**: Uses Qiskit transpiler with `basis_gates=["rz",
  "rx", "cz"]` to decompose u3 gates.
- **`separate_cliffords(qc)`**: Uses `pauli_prop.evolve_through_cliffords()` to
  factor out Cliffords (Rust backend only).

## Solver API

### `PPSSolver` (`solver.py`)

High-level entry point that wraps backend selection, qubit iteration,
verification, convergence testing, and cross-validation:

```
PPSSolver(backend, convergence, cross_validate, truncation_mode)
    │
    ├── solve(circuit_name, delta, qubits, max_terms, verify)
    │     1. load_circuit(name) → QuantumCircuit
    │     2. parse_qubit_range(qubits) → [int]
    │     3. For each qubit: backend.compute_z_expectation()
    │     4. Assemble bitstring from predicted bits
    │     5. (Optional) Verify against ground truth
    │     6. (Optional) Run convergence / cross-validation
    │     → SolverResult
    │
    └── solve_with_convergence(circuit_name, qubits, deltas, max_terms)
          1. load_circuit(name) → QuantumCircuit
          2. For each qubit: check_convergence_batch()
          3. Accept bits with stable signs across 3 successive deltas
          → SolverResult (with convergence data)
```

### `SolverResult` (`solver.py`)

Complete result of solving a circuit:

| Field | Type | Description |
|-------|------|-------------|
| `circuit_name` | str | Circuit identifier |
| `bitstring` | str | Predicted bitstring (`"?"` for unresolved qubits) |
| `resolved_count` | int | Number of resolved qubits |
| `total_qubits` | int | Total qubit count |
| `qubit_results` | list[PPSResult] | Per-qubit results |
| `total_elapsed` | float | Total wall-clock time |
| `backend_name` | str | Backend used |
| `hamming_distance` | int or None | HD vs ground truth (if verified) |
| `accuracy` | float or None | Fraction correct (if verified) |
| `convergence` | dict or None | Convergence test data |
| `cross_validation` | dict or None | Cross-validation data |
