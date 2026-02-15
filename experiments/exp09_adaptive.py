#!/usr/bin/env python
"""
Experiment 9: Adaptive Weight Schedule.

Instead of applying a fixed weight cutoff k at every gate, varies k during
backward propagation. The key insight from Angrisani et al. §2, §A.2.4:
the observable starts at weight 1 (just Z_i) and weight grows gradually.
Early gates need less aggressive truncation.

Tests two strategies:
  A. Graduated: k_start for first half, k_end for second half
  B. Ramp: k linearly increases from k_min to k_max across gates

Compares accuracy and runtime against fixed-k baselines from exp03.
"""

import sys
import time

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

from experiments.utils import (
    P3_GROUND_TRUTH,
    P3_N_QUBITS,
    load_p3_circuit,
    make_experiment_result,
    print_comparison,
    print_table,
    run_propagation,
    save_result,
)


def make_graduated_schedule(k_start, k_end, switch_frac=0.5):
    """
    Create a graduated weight schedule: k_start for first fraction,
    k_end for the rest.

    Parameters
    ----------
    k_start : int
        Weight cutoff for the early portion of propagation.
    k_end : int
        Weight cutoff for the later portion.
    switch_frac : float
        Fraction of gates after which to switch from k_start to k_end.

    Returns
    -------
    callable(gate_idx, total_gates) -> int
    """

    def schedule(gate_idx, total_gates):
        if gate_idx < total_gates * switch_frac:
            return k_start
        return k_end

    return schedule


def make_ramp_schedule(k_min, k_max):
    """
    Create a linear ramp schedule: k increases from k_min to k_max
    across the full gate sequence.

    Parameters
    ----------
    k_min : int
        Weight cutoff at the start (near circuit output).
    k_max : int
        Weight cutoff at the end (near circuit input).

    Returns
    -------
    callable(gate_idx, total_gates) -> int
    """

    def schedule(gate_idx, total_gates):
        if total_gates <= 1:
            return k_max
        frac = gate_idx / (total_gates - 1)
        return int(k_min + (k_max - k_min) * frac)

    return schedule


def run_adaptive(qc, qubits, schedule, delta=1e-3, max_terms=1_000_000):
    """
    Run propagation with an adaptive weight schedule.

    Parameters
    ----------
    qc : QuantumCircuit
    qubits : list[int]
    schedule : callable
    delta : float
    max_terms : int

    Returns
    -------
    (list[QubitResult], float)
    """
    from pps.backends.numpy_backend import (
        NumpyBackend,
        _extract_gate_data,
        _propagate_single_qubit_adaptive,
    )
    from pps.lightcone import prune_to_lightcone

    backend = NumpyBackend()
    qc = backend._ensure_supported_basis(qc)
    n = qc.num_qubits
    gate_data = _extract_gate_data(qc)

    from experiments.utils import QubitResult

    results = []
    t_total = time.perf_counter()

    for qi in qubits:
        pruned = prune_to_lightcone(gate_data, n, qi)

        t0 = time.perf_counter()
        z_exp, num_final, max_seen = _propagate_single_qubit_adaptive(
            pruned,
            n,
            qi,
            delta,
            max_terms,
            truncation_mode="absolute",
            weight_schedule=schedule,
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


def run(qubits=None, delta=1e-4, verbose=True):
    """
    Run adaptive weight schedule experiment.

    Parameters
    ----------
    qubits : list[int], optional
    delta : float
    verbose : bool

    Returns
    -------
    list[ExperimentResult]
    """
    if qubits is None:
        qubits = list(range(P3_N_QUBITS))

    if verbose:
        print("\n" + "=" * 70)
        print("  Experiment 9: Adaptive Weight Schedule")
        print(f"  delta = {delta:.1e}, qubits: {len(qubits)}")
        print("=" * 70)

    qc = load_p3_circuit()
    results = []

    # Baseline: fixed k=5 and k=10 with lightcone (for comparison)
    from pps.backends.numpy_backend import NumpyBackend, _extract_gate_data
    from pps.lightcone import prune_to_lightcone

    backend = NumpyBackend()
    qc_t = backend._ensure_supported_basis(qc)
    gate_data = _extract_gate_data(qc_t)

    for fixed_k in [10, 15]:
        if verbose:
            print(f"\n  Baseline: fixed k={fixed_k} + lightcone ...")

        gate_overrides = {qi: prune_to_lightcone(gate_data, qc_t.num_qubits, qi) for qi in qubits}
        qubit_results, elapsed = run_propagation(
            qc,
            qubits,
            delta=delta,
            max_weight=fixed_k,
            truncation_mode="absolute",
            gate_data_override=gate_overrides,
        )

        result = make_experiment_result(
            name="exp09",
            method=f"Fixed k={fixed_k} + LC",
            params={"max_weight": fixed_k, "delta": delta, "lightcone": True},
            qubit_results=qubit_results,
            total_elapsed=elapsed,
        )
        results.append(result)

        if verbose:
            print_comparison(f"Fixed k={fixed_k} + lightcone", qubit_results)
            print(f"  Time: {elapsed:.1f}s | Peak terms: {result.peak_terms:,}")

    # Strategy A: Graduated schedules
    graduated_configs = [
        (5, 10, 0.5, "Grad 5→10 @50%"),
        (5, 15, 0.5, "Grad 5→15 @50%"),
        (10, 15, 0.5, "Grad 10→15 @50%"),
        (5, 10, 0.3, "Grad 5→10 @30%"),
    ]

    for k_start, k_end, switch_frac, label in graduated_configs:
        if verbose:
            print(f"\n  Strategy A: {label} ...")

        schedule = make_graduated_schedule(k_start, k_end, switch_frac)
        qubit_results, elapsed = run_adaptive(qc, qubits, schedule, delta=delta)

        result = make_experiment_result(
            name="exp09",
            method=label,
            params={
                "strategy": "graduated",
                "k_start": k_start,
                "k_end": k_end,
                "switch_frac": switch_frac,
                "delta": delta,
            },
            qubit_results=qubit_results,
            total_elapsed=elapsed,
        )
        results.append(result)

        if verbose:
            print_comparison(label, qubit_results)
            print(f"  Time: {elapsed:.1f}s | Peak terms: {result.peak_terms:,}")

    # Strategy B: Ramp schedules
    ramp_configs = [
        (5, 10, "Ramp 5→10"),
        (5, 15, "Ramp 5→15"),
        (10, 15, "Ramp 10→15"),
    ]

    for k_min, k_max, label in ramp_configs:
        if verbose:
            print(f"\n  Strategy B: {label} ...")

        schedule = make_ramp_schedule(k_min, k_max)
        qubit_results, elapsed = run_adaptive(qc, qubits, schedule, delta=delta)

        result = make_experiment_result(
            name="exp09",
            method=label,
            params={
                "strategy": "ramp",
                "k_min": k_min,
                "k_max": k_max,
                "delta": delta,
            },
            qubit_results=qubit_results,
            total_elapsed=elapsed,
        )
        results.append(result)

        if verbose:
            print_comparison(label, qubit_results)
            print(f"  Time: {elapsed:.1f}s | Peak terms: {result.peak_terms:,}")

    # Summary table
    if verbose and len(results) > 1:
        print_table(results)

    best = min(results, key=lambda r: (r.hamming_distance, r.total_elapsed))
    save_result(best, "exp09_best.json")

    if verbose:
        print(f"\n  BEST: {best.method}")
        print(f"  Accuracy: {best.accuracy:.1%} | HD: {best.hamming_distance}")
        print(f"  Time: {best.total_elapsed:.1f}s")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Exp09: Adaptive weight schedule")
    parser.add_argument("--quick", action="store_true", help="Quick mode (qubits 0-9 only)")
    parser.add_argument("--delta", type=float, default=1e-4, help="Coefficient threshold")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    qubits = list(range(10)) if args.quick else None
    run(qubits=qubits, delta=args.delta, verbose=not args.quiet)
