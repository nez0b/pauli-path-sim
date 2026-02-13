#!/usr/bin/env python3
"""
PPS Accuracy Tests using P4-P5 hackathon circuits.

Accuracy tests (PPS recovers correct bitstring):
- P4: 40 qubits, 700 gates (480 U3 + 220 CZ), depth 25 — easy for PPS
- P5: 50 qubits, 1030 gates (703 U3 + 327 CZ), depth 34 — tractable

Usage:
    pytest pps/tests/test_pps_accuracy.py -v
    pytest pps/tests/ -m "not gpu"          # CPU-only (numpy)
    pytest pps/tests/ -m "gpu and not slow"  # GPU, fast only
    python -m pps.tests.test_pps_accuracy    # Run directly
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from pps.constants import GROUND_TRUTH
from pps.solver import PPSSolver
from pps.tests.conftest import _circuit_path, count_strong_qubits, hamming_distance


class TestPPSAccuracyP4:
    """Test PPS accuracy on P4 (40 qubits)."""

    CIRCUIT = "P4"
    GROUND_TRUTH = GROUND_TRUTH["P4"]
    N_QUBITS = 40

    def test_ground_truth_length(self):
        """Verify ground truth has correct length."""
        assert len(self.GROUND_TRUTH) == self.N_QUBITS

    @pytest.mark.gpu
    def test_pps_gives_strong_signal(self, cuda_solver):
        """Test that PPS produces strong Z expectations on P4."""
        result = cuda_solver.solve(
            _circuit_path(self.CIRCUIT),
            delta=1e-4,
            max_terms=1_000_000,
            truncation_mode="absolute",
        )

        assert result.total_qubits == self.N_QUBITS

        n_strong = count_strong_qubits(result.qubit_results, threshold=0.15)
        assert n_strong >= 30, f"Expected >=30 strong qubits, got {n_strong}"

    @pytest.mark.gpu
    def test_pps_recovers_bitstring(self, cuda_solver):
        """Test that PPS recovers the correct bitstring."""
        result = cuda_solver.solve(
            _circuit_path(self.CIRCUIT),
            delta=1e-4,
            max_terms=1_000_000,
            truncation_mode="absolute",
        )

        hd = hamming_distance(result.bitstring, self.GROUND_TRUTH)
        accuracy = 1 - hd / self.N_QUBITS

        assert hd <= 2, f"HD={hd}, expected <=2. Bitstring: {result.bitstring}"
        assert accuracy >= 0.95, f"Accuracy={accuracy:.2%}, expected >=95%"

    @pytest.mark.gpu
    @pytest.mark.slow
    def test_pps_multi_delta_convergence(self, cuda_solver):
        """Test that multi-delta PPS converges to correct answer."""
        deltas = [1e-4, 5e-5, 2.5e-5]
        path = _circuit_path(self.CIRCUIT)

        for delta in deltas:
            result = cuda_solver.solve(
                path,
                delta=delta,
                max_terms=1_000_000,
                truncation_mode="absolute",
            )
            hd = hamming_distance(result.bitstring, self.GROUND_TRUTH)
            assert hd <= 3, f"delta={delta}: HD={hd}, expected <=3"


class TestPPSAccuracyP5:
    """Test PPS accuracy on P5 (50 qubits)."""

    CIRCUIT = "P5"
    GROUND_TRUTH = GROUND_TRUTH["P5"]
    N_QUBITS = 50

    def test_ground_truth_length(self):
        """Verify ground truth has correct length."""
        assert len(self.GROUND_TRUTH) == self.N_QUBITS

    @pytest.mark.gpu
    def test_pps_gives_signal(self, cuda_solver):
        """Test that PPS produces some signal on P5."""
        result = cuda_solver.solve(
            _circuit_path(self.CIRCUIT),
            delta=1e-4,
            max_terms=1_000_000,
            truncation_mode="absolute",
        )

        assert result.total_qubits == self.N_QUBITS

        n_strong = count_strong_qubits(result.qubit_results, threshold=0.15)
        assert n_strong >= 20, f"Expected >=20 strong qubits, got {n_strong}"

    @pytest.mark.gpu
    def test_pps_reasonable_accuracy(self, cuda_solver):
        """Test that PPS gets reasonable accuracy on P5."""
        result = cuda_solver.solve(
            _circuit_path(self.CIRCUIT),
            delta=1e-4,
            max_terms=1_000_000,
            truncation_mode="absolute",
        )

        hd = hamming_distance(result.bitstring, self.GROUND_TRUTH)
        accuracy = 1 - hd / self.N_QUBITS

        assert accuracy >= 0.85, f"Accuracy={accuracy:.2%}, expected >=85%"


class TestPPSBackendConsistency:
    """Test that different backends give consistent results on P4."""

    CIRCUIT = "P4"
    GROUND_TRUTH = GROUND_TRUTH["P4"]
    N_QUBITS = 40

    @pytest.mark.gpu
    def test_cuda_vs_numpy_consistency(self, cuda_solver, numpy_solver):
        """Test that CUDA and NumPy backends agree on P4."""
        path = _circuit_path(self.CIRCUIT)

        cuda_result = cuda_solver.solve(
            path,
            delta=1e-3,
            max_terms=100_000,
            truncation_mode="absolute",
        )
        numpy_result = numpy_solver.solve(
            path,
            delta=1e-3,
            max_terms=100_000,
            truncation_mode="absolute",
        )

        hd = hamming_distance(cuda_result.bitstring, numpy_result.bitstring)
        assert hd <= 5, f"CUDA vs NumPy HD={hd}, expected <=5"

    @pytest.mark.gpu
    def test_cuda_vs_pauli_prop_consistency(self, cuda_solver, pauli_prop_solver):
        """Test that CUDA and Rust pauli-prop backends agree on P4."""
        path = _circuit_path(self.CIRCUIT)

        cuda_result = cuda_solver.solve(
            path,
            delta=1e-3,
            max_terms=100_000,
            truncation_mode="absolute",
        )
        pp_result = pauli_prop_solver.solve(
            path,
            delta=1e-3,
            max_terms=100_000,
            truncation_mode="absolute",
        )

        hd = hamming_distance(cuda_result.bitstring, pp_result.bitstring)
        assert hd <= 5, f"CUDA vs pauli_prop HD={hd}, expected <=5"

    def test_numpy_vs_pauli_prop_consistency(self, numpy_solver, pauli_prop_solver):
        """Test that NumPy and Rust pauli-prop backends agree on P4."""
        path = _circuit_path(self.CIRCUIT)

        numpy_result = numpy_solver.solve(
            path,
            delta=1e-3,
            max_terms=100_000,
            truncation_mode="absolute",
        )
        pp_result = pauli_prop_solver.solve(
            path,
            delta=1e-3,
            max_terms=100_000,
            truncation_mode="absolute",
        )

        hd = hamming_distance(numpy_result.bitstring, pp_result.bitstring)
        assert hd <= 5, f"NumPy vs pauli_prop HD={hd}, expected <=5"

    @pytest.mark.gpu
    def test_all_three_backends_agree(self, cuda_solver, numpy_solver, pauli_prop_solver):
        """Test that all three backends produce similar bitstrings on P4."""
        path = _circuit_path(self.CIRCUIT)
        kwargs = dict(delta=1e-3, max_terms=100_000, truncation_mode="absolute")

        cuda_bs = cuda_solver.solve(path, **kwargs).bitstring
        numpy_bs = numpy_solver.solve(path, **kwargs).bitstring
        pp_bs = pauli_prop_solver.solve(path, **kwargs).bitstring

        # All pairwise HDs should be small
        hd_cn = hamming_distance(cuda_bs, numpy_bs)
        hd_cp = hamming_distance(cuda_bs, pp_bs)
        hd_np = hamming_distance(numpy_bs, pp_bs)

        assert hd_cn <= 5, f"CUDA vs NumPy HD={hd_cn}"
        assert hd_cp <= 5, f"CUDA vs pauli_prop HD={hd_cp}"
        assert hd_np <= 5, f"NumPy vs pauli_prop HD={hd_np}"

    @pytest.mark.gpu
    def test_per_qubit_sign_agreement(self, cuda_solver, numpy_solver, pauli_prop_solver):
        """Test per-qubit Z sign agreement across all backends on P4."""
        path = _circuit_path(self.CIRCUIT)
        kwargs = dict(delta=1e-4, max_terms=1_000_000, truncation_mode="absolute")

        cuda_r = cuda_solver.solve(path, **kwargs)
        numpy_r = numpy_solver.solve(path, **kwargs)
        pp_r = pauli_prop_solver.solve(path, **kwargs)

        # For qubits where all three have strong signal, signs should agree
        disagreements = []
        for i in range(self.N_QUBITS):
            cz = cuda_r.qubit_results[i].z_expectation
            nz = numpy_r.qubit_results[i].z_expectation
            pz = pp_r.qubit_results[i].z_expectation

            # Only check qubits with strong signal in all backends
            if min(abs(cz), abs(nz), abs(pz)) > 0.15:
                signs = {("cuda", cz > 0), ("numpy", nz > 0), ("pauli_prop", pz > 0)}
                sign_vals = {s[1] for s in signs}
                if len(sign_vals) > 1:
                    disagreements.append(f"q{i}: cuda={cz:.3f} numpy={nz:.3f} pp={pz:.3f}")

        assert len(disagreements) <= 3, (
            f"{len(disagreements)} strong-qubit sign disagreements:\n" + "\n".join(disagreements)
        )


def run_quick_test():
    """Run a quick smoke test without pytest."""
    print("PPS Quick Accuracy Test")
    print("=" * 60)

    try:
        solver = PPSSolver(backend="cuda")
        print("Using CUDA backend")
    except Exception:
        solver = PPSSolver(backend="numpy")
        print("Using NumPy backend (CUDA not available)")

    for circuit_name in ["P4", "P5"]:
        ground_truth = GROUND_TRUTH[circuit_name]
        path = _circuit_path(circuit_name)

        print(f"\n{circuit_name} ({len(ground_truth)} qubits):")
        print(f"  Ground truth: {ground_truth}")

        result = solver.solve(
            path,
            delta=1e-4,
            max_terms=1_000_000,
            truncation_mode="absolute",
        )

        hd = hamming_distance(result.bitstring, ground_truth)
        accuracy = 1 - hd / len(ground_truth)
        n_strong = count_strong_qubits(result.qubit_results, threshold=0.15)

        print(f"  PPS result:   {result.bitstring}")
        print(f"  HD: {hd}, Accuracy: {accuracy:.1%}, Strong qubits: {n_strong}")
        print(f"  Time: {result.total_elapsed:.1f}s")

        if hd == 0:
            print("  PERFECT MATCH")
        elif accuracy >= 0.90:
            print("  PASS (>=90% accuracy)")
        else:
            print("  FAIL (<90% accuracy)")


if __name__ == "__main__":
    run_quick_test()
