# PPS --- Pauli Path Propagation Solver

A Heisenberg-picture Pauli propagation engine for computing single-qubit Z
expectation values on peaked quantum circuits. Supports three interchangeable
backends: CUDA (GPU-accelerated via cuQuantum), Rust (via `pauli-prop`), and
pure NumPy (reference implementation).

> **WARNING: Experimental Dependencies**
>
> - The CUDA backend uses `cuquantum.pauliprop.experimental` from the NVIDIA
>   cuQuantum SDK (>=26.1.0). This is an **experimental/preview API** subject
>   to breaking changes without notice.
> - The `pauli-prop` Rust package is a third-party dependency not maintained
>   by this project.
> - Only the NumPy backend has zero external dependencies beyond Qiskit and NumPy.

## Installation

```bash
# Create venv and install
uv venv .venv && source .venv/bin/activate
uv pip install -e "."              # Core only (NumPy backend)
uv pip install -e ".[cuda]"        # + CUDA backend
uv pip install -e ".[rust]"        # + Rust backend
uv pip install -e ".[test]"        # + Test dependencies
uv pip install -e ".[dev]"         # + Pre-commit / ruff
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

# Cross-validate across backends
python -m pps validate --circuit P4 --qubits 0-9 --delta 1e-3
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

## Circuits

| Circuit | Qubits | CZ gates | U3 gates | Source |
|---------|--------|----------|----------|--------|
| P3 | 30 | 681 | 1392 | `P3_tiny_ripple.qasm` |
| P4 | 40 | — | — | hackathon dataset |
| P5 | 50 | — | — | hackathon dataset |

## Optimization Techniques

Beyond basic coefficient truncation, PPS supports several complementary optimizations:

- **Weight truncation**: Discard Pauli strings with Hamming weight > k. Error bound ≤ (2/3)^{k+1} (González-García et al.).
- **Lightcone pruning**: Restrict propagation to the backward causal cone of the target qubit, reducing gate count by 30-60%.
- **Adaptive weight schedules**: Graduated (step-function) and ramp (linear) strategies that increase the weight cutoff as propagation depth grows.
- **Error certificates**: Monte Carlo MSE estimation to bound truncation error without ground truth (Angrisani et al.).

## Backend Comparison

| Backend | Engine | Speed | Dependencies |
|---------|--------|-------|--------------|
| `cuda` | cuQuantum pauliprop.experimental | Fastest (GPU) | cuquantum >= 26.1.0 |
| `pauli_prop` | Rust pauli-prop | Fast (CPU) | pauli-prop >= 0.1.0 |
| `numpy` | Pure NumPy | Reference only | None |

## Experiments

The `experiments/` directory contains reproducible experiments on the P3 circuit:

| Experiment | Description |
|------------|-------------|
| exp01 | Baseline absolute truncation across delta schedule |
| exp02 | Relative (HQAP-style) truncation comparison |
| exp03 | Weight-based truncation (Hamming weight cutoffs) |
| exp04 | Combined coefficient + weight truncation grid sweep |
| exp05 | Backward lightcone pruning speedup measurement |
| exp06 | Full optimized pipeline (all optimizations) |
| exp07 | Monte Carlo error certificates for weight truncation |
| exp08 | P3 circuit structure analysis |
| exp09 | Adaptive weight schedules (graduated and ramp) |

```bash
# Run all experiments
python -m experiments.run_all

# Run specific experiments
python -m experiments.run_all --exp 1,5,6

# Quick mode (fewer qubits)
python -m experiments.run_all --quick

# Run an individual experiment
python experiments/exp05_lightcone.py
```

## Documentation

| Document | Description |
|----------|-------------|
| [docs/pps/method.md](docs/pps/method.md) | Algorithm, math foundations, truncation strategies |
| [docs/pps/architecture.md](docs/pps/architecture.md) | Code structure, backend abstraction, CUDA details |
| [docs/pps/usage.md](docs/pps/usage.md) | Installation, CLI reference, Python API examples |
| [pps/README.md](pps/README.md) | API reference and architecture overview |

## Testing

```bash
# Run all tests (GPU tests skipped if no CUDA)
pytest pps/tests/ -v

# CPU-only tests
pytest pps/tests/ -v -m "not gpu"

# GPU tests only
pytest pps/tests/ -v -m "gpu"
```

## License

MIT
