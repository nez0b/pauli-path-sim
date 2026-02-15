# PPS Usage Guide

## Installation

PPS requires Python 3.10+ and Qiskit. The backends have optional dependencies:

```bash
# Create virtual environment (using uv)
uv venv .venv
source .venv/bin/activate

# Install with all backends
uv pip install -e ".[cuda,rust,test]"

# Or install selectively
uv pip install -e "."           # Core only (NumPy backend)
uv pip install -e ".[cuda]"     # + CUDA backend (requires NVIDIA GPU)
uv pip install -e ".[rust]"     # + Rust backend (pauli-prop)
uv pip install -e ".[test]"     # + Test dependencies (pytest)
```

### Backend dependencies

| Backend | Packages | Hardware |
|---------|----------|----------|
| NumPy | qiskit, numpy (included) | Any CPU |
| Rust | pauli-prop >= 0.1.0 | Any CPU |
| CUDA | cuquantum-python-cu12 >= 26.1.0, cupy-cuda12x | NVIDIA GPU + CUDA 12 |

## CLI Reference

PPS provides four commands via `python -m pps`:

### `solve` --- Compute bitstring for a circuit

```bash
# Solve with auto-detected backend
python -m pps solve --circuit P4 --delta 1e-4 --verify

# Specify backend and qubit range
python -m pps solve --circuit P5 --backend cuda --delta 1e-4 --qubits 0-9

# Use relative truncation (HQAP-style)
python -m pps solve --circuit P4 --delta 1e-4 --truncation-mode relative

# Save to custom output path
python -m pps solve --circuit P4 --delta 1e-4 --output results/my_run.json
```

Options:
- `--circuit` (required): Circuit name (P3, P4, P5) or QASM file path
- `--delta`: Truncation threshold (default: 1e-3)
- `--max-terms`: Maximum Pauli terms per qubit (default: 1,000,000)
- `--qubits`: Qubit spec --- `all`, `0-9`, `0,5,10` (default: all)
- `--backend`: `auto`, `cuda`, `pauli_prop`, `numpy` (default: auto)
- `--verify`: Compare result against known ground truth
- `--convergence`: Run multi-delta convergence testing
- `--cross-validate`: Cross-validate across all available backends
- `--truncation-mode`: `absolute` or `relative` (default: absolute)
- `--output`: Custom output file path

### `convergence` --- Multi-delta convergence testing

```bash
# Test convergence on specific qubits
python -m pps convergence --circuit P4 --qubits 0-9

# Full circuit convergence
python -m pps convergence --circuit P4
```

Uses a geometric delta schedule `[3.2e-3, 1.6e-3, ..., 2.5e-5]` and reports
which qubits have converged (stable sign across 3 successive deltas).

Options:
- `--circuit` (required): Circuit name or QASM path
- `--qubits`: Qubit spec (default: all)
- `--max-terms`: Maximum Pauli terms (default: 1,000,000)
- `--backend`: Backend selection (default: auto)
- `--truncation-mode`: `absolute` or `relative`

### `validate` --- Cross-validate backends

```bash
# Compare all available backends on P4
python -m pps validate --circuit P4 --qubits 0-9 --delta 1e-3
```

Runs the same computation on all detected backends and reports per-qubit sign
agreement. Requires at least 2 available backends.

Options:
- `--circuit` (required): Circuit name or QASM path
- `--qubits`: Qubit spec (default: 0-9)
- `--delta`: Truncation threshold (default: 1e-2)
- `--max-terms`: Maximum Pauli terms (default: 1,000,000)
- `--truncation-mode`: `absolute` or `relative`

### `benchmark` --- Performance benchmarking

```bash
# Benchmark across circuits and deltas
python -m pps benchmark --circuits P4 P5 --deltas 1e-2 1e-3

# Single circuit benchmark
python -m pps benchmark --circuits P4 --backend cuda
```

Options:
- `--circuits`: Circuit names to benchmark (default: P4 P5)
- `--backend`: Backend selection (default: auto)
- `--deltas`: Delta values to test (default: 1e-2 1e-3)
- `--max-terms`: Maximum Pauli terms (default: 1,000,000)
- `--truncation-mode`: `absolute` or `relative`

## Python API

### Basic usage

```python
from pps import PPSSolver

# Auto-select best backend (cuda > pauli_prop > numpy)
solver = PPSSolver(backend="auto")

# Solve a circuit
result = solver.solve("P4", delta=1e-4, max_terms=1_000_000)

print(result.bitstring)       # "0110101000010111001100100001010001101101"
print(result.resolved_count)  # 40
print(result.total_elapsed)   # 12.3
```

### Verification against ground truth

```python
result = solver.solve("P4", delta=1e-4, verify=True)

print(result.hamming_distance)  # 0 (perfect match)
print(result.accuracy)          # 1.0
```

### Convergence testing

```python
result = solver.solve_with_convergence("P4", qubits="0-9")

for q, cr in result.convergence.items():
    status = "CONV" if cr["converged"] else "----"
    print(f"  q{q}: [{status}] bit={cr['predicted_bit']}")
```

### Per-qubit results

```python
result = solver.solve("P4", delta=1e-4)

for qr in result.qubit_results:
    print(f"q{qr.qubit}: <Z>={qr.z_expectation:.4f} "
          f"bit={qr.predicted_bit} terms={qr.num_terms_final}")
```

### Specific backend

```python
solver = PPSSolver(backend="cuda")   # Force CUDA
solver = PPSSolver(backend="numpy")  # Force NumPy (slow, no deps)
```

## Backend Selection

### Auto-detection priority

When `backend="auto"`, PPS selects the fastest available backend:

1. **cuda** --- GPU-accelerated via cuQuantum (requires NVIDIA GPU + cuquantum)
2. **pauli_prop** --- Rust-accelerated (requires pauli-prop package)
3. **numpy** --- Pure NumPy reference (always available)

### Checking availability

```python
from pps.backends import detect_backends

available = detect_backends()
print(list(available.keys()))  # e.g., ["numpy", "pauli_prop", "cuda"]
```

### Backend comparison

| Feature | CUDA | Rust (pauli-prop) | NumPy |
|---------|------|-------------------|-------|
| Speed | Fastest (GPU) | Fast (CPU) | Slow (reference) |
| Truncation modes | absolute, relative | absolute only | absolute, relative |
| Gate handling | Handles U3 directly | Transpiles to rz/rx/cz | All gate types |
| Parallelism | GPU tensor ops | Rust-level parallelism | ProcessPoolExecutor |
| Dependencies | cuQuantum, CuPy | pauli-prop | None (beyond numpy) |

## Experiments

The `experiments/` directory contains reproducible experiments on the P3 circuit
(30 qubits). These explore truncation strategies, optimizations, and error
estimation.

### Running experiments

```bash
# Run all experiments
python -m experiments.run_all

# Run specific experiments (comma-separated)
python -m experiments.run_all --exp 1,5,6

# Quick mode (fewer qubits for fast iteration)
python -m experiments.run_all --quick

# Control parallelism
python -m experiments.run_all --workers 4

# Run a single experiment directly
python experiments/exp05_lightcone.py
```

### Experiment list

| # | Script | Description |
|---|--------|-------------|
| 1 | `exp01_baseline.py` | Baseline absolute truncation across delta schedule |
| 2 | `exp02_relative.py` | Relative (HQAP-style) truncation comparison |
| 3 | `exp03_weight.py` | Weight-based truncation (Hamming weight cutoffs) |
| 4 | `exp04_combined.py` | Combined coefficient + weight truncation grid sweep |
| 5 | `exp05_lightcone.py` | Backward lightcone pruning speedup measurement |
| 6 | `exp06_full.py` | Full optimized pipeline (all optimizations) |
| 7 | `exp07_error_certificate.py` | Monte Carlo error certificates |
| 8 | `exp08_circuit_analysis.py` | P3 circuit structure analysis |
| 9 | `exp09_adaptive.py` | Adaptive weight schedules (graduated and ramp) |

Results are saved as JSON in `experiments/results/`.
