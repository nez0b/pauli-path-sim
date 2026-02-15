#!/usr/bin/env python
"""
Experiment 1: Baseline Absolute Truncation on P3.

Runs the existing PPS infrastructure as-is on the P3 circuit to establish
accuracy/performance baselines across a range of delta values.
"""

import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

from experiments.utils import (
    P3_N_QUBITS,
    load_p3_circuit,
    make_experiment_result,
    print_comparison,
    print_table,
    run_propagation,
    save_result,
)


def run(deltas=None, qubits=None, verbose=True, backend="numpy"):
    """
    Run baseline absolute truncation experiment.

    Parameters
    ----------
    deltas : list[float], optional
        Delta values to test. Defaults to a coarse-to-fine schedule.
    qubits : list[int], optional
        Qubit indices. Defaults to all 30.
    verbose : bool
        Print progress.
    backend : str
        Backend: "numpy", "pauli_prop", or "cuda".

    Returns
    -------
    list[ExperimentResult]
    """
    if deltas is None:
        deltas = [3.2e-3, 1.6e-3, 8e-4, 4e-4, 2e-4, 1e-4]
    if qubits is None:
        qubits = list(range(P3_N_QUBITS))

    if verbose:
        print("\n" + "=" * 60)
        print("  Experiment 1: Baseline Absolute Truncation")
        print("=" * 60)

    qc = load_p3_circuit()
    results = []

    for delta in deltas:
        if verbose:
            print(f"\n  delta = {delta:.1e} ...")

        qubit_results, elapsed = run_propagation(
            qc,
            qubits,
            delta=delta,
            truncation_mode="absolute",
            backend=backend,
        )

        result = make_experiment_result(
            name="exp01",
            method=f"Absolute d={delta:.0e}",
            params={"delta": delta, "truncation_mode": "absolute"},
            qubit_results=qubit_results,
            total_elapsed=elapsed,
        )
        results.append(result)

        if verbose:
            print_comparison(f"Absolute delta={delta:.1e}", qubit_results)
            print(f"  Time: {elapsed:.1f}s | Peak terms: {result.peak_terms:,}")

    if verbose and len(results) > 1:
        print_table(results)

    # Save best result
    best = min(results, key=lambda r: r.hamming_distance)
    save_result(best, "exp01_best.json")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Exp01: Baseline absolute truncation")
    parser.add_argument("--quick", action="store_true", help="Quick mode (qubits 0-9 only)")
    parser.add_argument("--delta", type=float, nargs="+", help="Delta values to test")
    parser.add_argument(
        "--backend",
        default="numpy",
        choices=["numpy", "pauli_prop", "cuda"],
        help="Backend: numpy (default), pauli_prop (Rust), cuda (GPU)",
    )
    args = parser.parse_args()

    qubits = list(range(10)) if args.quick else None
    run(deltas=args.delta, qubits=qubits, backend=args.backend)
