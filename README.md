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

## Backend Comparison

| Backend | Engine | Speed | Dependencies |
|---------|--------|-------|--------------|
| `cuda` | cuQuantum pauliprop.experimental | Fastest (GPU) | cuquantum >= 26.1.0 |
| `pauli_prop` | Rust pauli-prop | Fast (CPU) | pauli-prop >= 0.1.0 |
| `numpy` | Pure NumPy | Reference only | None |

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
