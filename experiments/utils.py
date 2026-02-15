"""
Shared utilities for Pauli propagation experiments.

Provides result tracking, evaluation, and reporting infrastructure
used across all experiment scripts.
"""

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

P3_GROUND_TRUTH = "100010101100001101111100011100"
P3_N_QUBITS = 30

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


@dataclass
class QubitResult:
    """Per-qubit result from an experiment."""

    qubit: int
    z_expectation: float
    predicted_bit: str
    correct: bool
    num_terms_final: int = 0
    max_num_terms: int = 0
    elapsed: float = 0.0


@dataclass
class ExperimentResult:
    """Aggregated result from a single experiment run."""

    experiment: str
    method: str
    params: dict
    bitstring: str
    hamming_distance: int
    accuracy: float
    total_elapsed: float
    peak_terms: int = 0
    qubit_details: list = field(default_factory=list)

    def to_dict(self):
        d = {
            "experiment": self.experiment,
            "method": self.method,
            "params": self.params,
            "bitstring": self.bitstring,
            "hamming_distance": self.hamming_distance,
            "accuracy": self.accuracy,
            "total_elapsed": self.total_elapsed,
            "peak_terms": self.peak_terms,
        }
        if self.qubit_details:
            d["qubit_details"] = [asdict(q) for q in self.qubit_details]
        return d


def evaluate_qubit_results(qubit_results, ground_truth=P3_GROUND_TRUTH):
    """
    Evaluate per-qubit results against ground truth.

    Works with any subset of qubits (uses qubit.qubit index to look up
    the correct ground truth bit).

    Returns (hamming_distance, accuracy, per_bit_correct_dict).
    """
    correct = 0
    total = 0
    per_bit = {}
    for qr in qubit_results:
        qi = qr.qubit
        if qi < len(ground_truth):
            total += 1
            match = qr.predicted_bit == ground_truth[qi]
            per_bit[qi] = match
            if match:
                correct += 1

    hd = total - correct
    acc = correct / total if total > 0 else 0.0
    return hd, acc, per_bit


def make_full_bitstring(qubit_results, n_qubits=P3_N_QUBITS):
    """Build a full-length bitstring from per-qubit results (? for missing)."""
    bits = ["?"] * n_qubits
    for qr in qubit_results:
        bits[qr.qubit] = qr.predicted_bit
    return "".join(bits)


def print_comparison(name, qubit_results, ground_truth=P3_GROUND_TRUTH):
    """Print a visual comparison of predicted vs ground truth."""
    hd, acc, per_bit = evaluate_qubit_results(qubit_results, ground_truth)
    bitstring = make_full_bitstring(qubit_results)

    print(f"\n{'=' * 60}")
    print(f"  {name}")
    print(f"{'=' * 60}")
    print(f"  Ground truth: {ground_truth}")
    print(f"  Predicted:    {bitstring}")
    markers = []
    for i in range(len(ground_truth)):
        if i in per_bit:
            markers.append("." if per_bit[i] else "X")
        else:
            markers.append(" ")
    print(f"  Match:        {''.join(markers)}")
    print(f"  Hamming distance: {hd}/{len(per_bit)}")
    print(f"  Accuracy: {acc:.1%}")
    print(f"{'=' * 60}")
    return hd, acc


def save_result(result, filename=None):
    """Save experiment result as JSON."""
    if filename is None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        filename = f"{result.experiment}_{ts}.json"
    path = RESULTS_DIR / filename
    with open(path, "w") as f:
        json.dump(result.to_dict(), f, indent=2)
    print(f"  Saved: {path}")
    return path


def print_table(results):
    """Print a comparison table of experiment results."""
    print(f"\n{'=' * 90}")
    print(
        f"  {'Experiment':<14} {'Method':<24} {'HD':>4} {'Accuracy':>10} {'Time':>8} {'Peak Terms':>12}"
    )
    print(f"  {'-' * 14} {'-' * 24} {'-' * 4} {'-' * 10} {'-' * 8} {'-' * 12}")
    for r in results:
        print(
            f"  {r.experiment:<14} {r.method:<24} {r.hamming_distance:>4} "
            f"{r.accuracy:>9.1%} {r.total_elapsed:>7.1f}s {r.peak_terms:>12,}"
        )
    print(f"{'=' * 90}")


def load_p3_circuit():
    """Load and return the P3 circuit via pps infrastructure."""
    from pps.circuit_prep import load_circuit

    return load_circuit("P3")


def run_propagation(
    qc,
    qubit_indices,
    delta=1e-3,
    max_terms=1_000_000,
    truncation_mode="absolute",
    max_weight=None,
    gate_data_override=None,
    backend="numpy",
):
    """
    Run Pauli propagation for multiple qubits, returning per-qubit results.

    Parameters
    ----------
    qc : QuantumCircuit
        The circuit (used for transpilation and n_qubits).
    qubit_indices : list[int]
        Which qubits to compute.
    delta : float
        Coefficient truncation threshold.
    max_terms : int
        Max Pauli terms.
    truncation_mode : str
        "absolute" or "relative".
    max_weight : int, optional
        Pauli weight cutoff (numpy backend only).
    gate_data_override : dict[int, list], optional
        Per-qubit gate data overrides (e.g. from lightcone pruning).
        Maps qubit_idx -> pruned gate_data. Only used by numpy backend.
    backend : str
        Backend to use: "numpy", "pauli_prop", or "cuda".

    Returns
    -------
    list[QubitResult], float
        (qubit_results, total_elapsed)
    """
    if backend in ("pauli_prop", "cuda"):
        return _run_propagation_backend(
            qc,
            qubit_indices,
            delta,
            max_terms,
            truncation_mode,
            max_weight,
            backend,
        )

    # Default: numpy backend (supports max_weight and gate_data_override)
    from pps.backends.numpy_backend import (
        NumpyBackend,
        _extract_gate_data,
        _propagate_single_qubit,
    )

    be = NumpyBackend()
    qc = be._ensure_supported_basis(qc)
    n = qc.num_qubits
    default_gate_data = _extract_gate_data(qc)

    results = []
    t_total = time.perf_counter()

    for qi in qubit_indices:
        gd = default_gate_data
        if gate_data_override and qi in gate_data_override:
            gd = gate_data_override[qi]

        t0 = time.perf_counter()
        z_exp, num_final, max_seen = _propagate_single_qubit(
            gd, n, qi, delta, max_terms, truncation_mode=truncation_mode, max_weight=max_weight
        )
        elapsed = time.perf_counter() - t0

        predicted = "0" if z_exp > 0 else "1"
        correct = predicted == P3_GROUND_TRUTH[qi]

        results.append(
            QubitResult(
                qubit=qi,
                z_expectation=z_exp,
                predicted_bit=predicted,
                correct=correct,
                num_terms_final=num_final,
                max_num_terms=max_seen,
                elapsed=elapsed,
            )
        )

    total_elapsed = time.perf_counter() - t_total
    return results, total_elapsed


def _run_propagation_backend(
    qc,
    qubit_indices,
    delta,
    max_terms,
    truncation_mode,
    max_weight,
    backend_name,
):
    """Run propagation using pauli_prop (Rust) or cuda backend."""
    import warnings

    from pps.backends import get_backend

    be = get_backend(backend_name)
    if not be.is_available():
        raise RuntimeError(f"Backend '{backend_name}' is not available in this environment.")

    if max_weight is not None:
        warnings.warn(
            f"max_weight={max_weight} is not supported by the '{backend_name}' backend "
            f"and will be ignored. Only the numpy backend supports weight truncation.",
            RuntimeWarning,
            stacklevel=3,
        )

    results = []
    t_total = time.perf_counter()

    for qi in qubit_indices:
        t0 = time.perf_counter()
        pps_result = be.compute_z_expectation(
            qc,
            qi,
            delta=delta,
            max_terms=max_terms,
            truncation_mode=truncation_mode,
        )
        elapsed = time.perf_counter() - t0

        z_exp = pps_result.z_expectation if pps_result.status == "success" else 0.0
        predicted = pps_result.predicted_bit if pps_result.status == "success" else "1"
        correct = predicted == P3_GROUND_TRUTH[qi]

        results.append(
            QubitResult(
                qubit=qi,
                z_expectation=z_exp,
                predicted_bit=predicted,
                correct=correct,
                num_terms_final=pps_result.num_terms_final,
                max_num_terms=pps_result.max_num_terms,
                elapsed=elapsed,
            )
        )

    total_elapsed = time.perf_counter() - t_total
    return results, total_elapsed


def make_experiment_result(name, method, params, qubit_results, total_elapsed):
    """Build an ExperimentResult from per-qubit results."""
    bitstring = make_full_bitstring(qubit_results)
    hd, acc, _ = evaluate_qubit_results(qubit_results)
    peak = max((r.max_num_terms for r in qubit_results), default=0)

    return ExperimentResult(
        experiment=name,
        method=method,
        params=params,
        bitstring=bitstring,
        hamming_distance=hd,
        accuracy=acc,
        total_elapsed=total_elapsed,
        peak_terms=peak,
        qubit_details=qubit_results,
    )
