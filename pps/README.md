# PPS — Pauli Path Propagation Solver

A Heisenberg-picture Pauli propagation engine for computing single-qubit Z expectation values on peaked quantum circuits. Supports three interchangeable backends: CUDA (GPU-accelerated via cuQuantum), Rust (via `pauli-prop`), and pure NumPy (reference implementation).

> **WARNING: Experimental Dependencies**
>
> - The CUDA backend uses `cuquantum.pauliprop.experimental` from the NVIDIA cuQuantum SDK (>=26.1.0). This is an **experimental/preview API** subject to breaking changes without notice.
> - The `pauli-prop` Rust package is a third-party dependency not maintained by this project.
> - Only the NumPy backend has zero external dependencies beyond Qiskit and NumPy.

## Requirements

| Dependency | Version | Backend | Required? |
|---|---|---|---|
| qiskit | >=1.0 | all | Yes |
| numpy | >=1.24 | all | Yes |
| cuquantum-python-cu12 | >=26.1.0 | cuda | Optional |
| cupy-cuda12x | >=13.0 | cuda | Optional |
| custatevec-cu12 | >=1.12.0 | cuda | Optional |
| pauli-prop | >=0.1.0 | rust | Optional |
| pytest | >=7.0 | tests | Optional |

Install with optional backends:

```bash
pip install -e ".[cuda]"   # GPU-accelerated
pip install -e ".[rust]"   # Rust-accelerated
pip install -e ".[test]"   # Test dependencies
```

## Quick Start

### CLI

```bash
# Solve P4 with auto-detected backend
python -m pps solve --circuit P4 --delta 1e-4 --verify

# Solve specific qubits with NumPy
python -m pps solve --circuit P4 --backend numpy --qubits 0-9

# Convergence testing across delta schedule
python -m pps convergence --circuit P4 --qubits 0-9

# Benchmark suite
python -m pps benchmark --circuits P4 P5
```

### Python API

```python
from pps import PPSSolver

solver = PPSSolver(backend="auto")  # cuda > pauli_prop > numpy
result = solver.solve("P4", delta=1e-4, max_terms=1_000_000)

print(result.bitstring)       # "0110101000010111001100100001010001101101"
print(result.resolved_count)  # 40
print(result.total_elapsed)   # 12.3
```

## Architecture

```
pps/
  __init__.py          PPSSolver, SolverResult, PPSResult
  __main__.py          CLI entry point
  cli.py               Click-based CLI (solve, convergence, validate, benchmark)
  solver.py            High-level solver API
  constants.py         Ground truth (P3/P4/P5), circuit paths, default deltas
  circuit_prep.py      QASM loading, transpilation, Clifford separation
  convergence.py       Multi-delta convergence testing
  cross_validation.py  Multi-backend cross-validation
  benchmark.py         Benchmark suite
  lightcone.py         Backward lightcone pruning (gate reduction per qubit)
  error_certificate.py Monte Carlo MSE estimation for weight truncation
  backends/
    __init__.py        detect_backends(), get_backend()
    base.py            PPSBackend ABC, PPSResult dataclass
    cuda_backend.py    cuQuantum pauliprop.experimental
    pauli_prop_backend.py  Rust pauli-prop
    numpy_backend.py   Pure NumPy reference (+ adaptive weight schedules)
  tests/
    conftest.py        Shared fixtures (cuda_solver, numpy_solver)
    test_pps_accuracy.py  P2-P5 accuracy tests
    benchmark_pps.py   Standalone benchmark runner
```

Backend selection priority: **cuda > pauli_prop > numpy** (when `backend="auto"`).

## Backend Comparison

| Feature | CUDA | Rust (pauli-prop) | NumPy |
|---|---|---|---|
| Speed tier | Fastest | Fast | Slow (reference) |
| Truncation modes | absolute, relative | absolute only | absolute, relative |
| Gate handling | Handles U3 directly | Transpiles to rz/rx/cz | All gate types |
| Parallelism | GPU tensor ops | Rust-level parallelism | ProcessPoolExecutor |
| Dependencies | cuQuantum, CuPy | pauli-prop | None (beyond numpy) |

## Testing

```bash
# Run all tests (GPU tests skipped if no CUDA)
pytest pps/tests/ -v

# CPU-only tests
pytest pps/tests/ -v -m "not gpu"

# GPU tests, excluding slow
pytest pps/tests/ -v -m "gpu and not slow"

# Standalone smoke test
python -m pps.tests.test_pps_accuracy
```

## API Reference

### `PPSSolver(backend, convergence, cross_validate, truncation_mode)`

High-level solver. `backend` is `"auto"`, `"cuda"`, `"pauli_prop"`, or `"numpy"`.

### `PPSSolver.solve(circuit_name, delta, qubits, max_terms, verify, truncation_mode) -> SolverResult`

Compute `<Z_i>` for specified qubits. `circuit_name` accepts P1-P10 names or QASM file paths.

### `SolverResult`

Fields: `circuit_name`, `bitstring`, `resolved_count`, `total_qubits`, `qubit_results` (list of `PPSResult`), `total_elapsed`, `backend_name`, `hamming_distance`, `accuracy`.

### `PPSResult`

Per-qubit result: `qubit`, `status`, `z_expectation`, `predicted_bit`, `num_terms_final`, `max_num_terms`, `surviving_weight`, `elapsed`, `delta`, `truncation_mode`, `backend_name`.

### `lightcone` module

- `compute_backward_lightcone(gate_data, n_qubits, target_qubit)` — Returns set of gate indices in the backward causal cone.
- `prune_to_lightcone(gate_data, n_qubits, target_qubit)` — Returns pruned gate list (lightcone gates only, order preserved).
- `lightcone_stats(gate_data, n_qubits, target_qubit)` — Returns dict with total_gates, lightcone_gates, reduction_pct, active_qubits.

### `error_certificate` module

- `estimate_truncation_mse(gate_data, n, target_qubit, max_weight, n_samples, seed)` — Monte Carlo MSE estimate for weight truncation at cutoff k.
- `error_certificate_sweep(gate_data, n, target_qubit, weight_range, n_samples, seed)` — Sweep across weight cutoffs with theoretical bounds.

## Known Limitations

- **Exponential scaling**: Pauli term count grows exponentially with circuit depth; truncation is essential.
- **Per-qubit computation**: Each qubit's `<Z_i>` is computed independently (no shared state).
- **Truncation trade-offs**: Aggressive truncation (large delta) is fast but loses accuracy; conservative truncation (small delta) is accurate but slow.
- **Circuit structure sensitivity**: Works best on "peaked" circuits where most amplitude concentrates on a single bitstring. Performance degrades on highly entangled or flat distributions.
