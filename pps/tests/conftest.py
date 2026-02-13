"""
Shared test fixtures for PPS accuracy tests.
"""

import pytest

from pps.constants import CIRCUIT_DIR, CIRCUIT_FILES
from pps.solver import PPSSolver

# ── Solver fixtures (session-scoped for reuse across test classes) ────


@pytest.fixture(scope="session")
def cuda_solver():
    """CUDA-backed PPS solver. Skips if GPU unavailable."""
    try:
        solver = PPSSolver(backend="cuda")
        return solver
    except Exception:
        pytest.skip("CUDA backend not available")


@pytest.fixture(scope="session")
def numpy_solver():
    """NumPy-backed PPS solver. Always available."""
    return PPSSolver(backend="numpy")


@pytest.fixture(scope="session")
def pauli_prop_solver():
    """Rust pauli-prop backed PPS solver. Skips if unavailable."""
    try:
        solver = PPSSolver(backend="pauli_prop")
        return solver
    except Exception:
        pytest.skip("pauli_prop backend not available")


@pytest.fixture(scope="session")
def best_solver():
    """Auto-select the best available backend."""
    return PPSSolver(backend="auto")


# ── Circuit path helper ──────────────────────────────────────────────


def _circuit_path(name: str) -> str:
    """Resolve a circuit name (P4, P5) to its QASM file path."""
    path = CIRCUIT_DIR / CIRCUIT_FILES[name]
    if not path.exists():
        pytest.skip(f"Circuit file not found: {path}")
    return str(path)


@pytest.fixture
def circuit_path():
    """Factory fixture — call as circuit_path('P4')."""
    return _circuit_path


# ── Helpers importable by test modules ───────────────────────────────


def hamming_distance(s1: str, s2: str) -> int:
    """Compute Hamming distance between two bitstrings."""
    assert len(s1) == len(s2), f"Length mismatch: {len(s1)} vs {len(s2)}"
    return sum(c1 != c2 for c1, c2 in zip(s1, s2))


def count_strong_qubits(qubit_results, threshold: float = 0.15) -> int:
    """Count qubits with |Z| > threshold."""
    return sum(1 for qr in qubit_results if abs(qr.z_expectation) > threshold)
