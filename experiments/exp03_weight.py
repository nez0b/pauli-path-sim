#!/usr/bin/env python
"""
Experiment 3: Weight-Based Truncation on P3.

Tests Pauli weight truncation from González-García et al. (arXiv:2407.16068).
Discards Pauli strings with weight (# non-identity positions) > max_weight.

Theory predicts error bound ~ (2/3)^(k+1), so max_weight=10 gives ~1.7e-5.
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
from pps.circuit_prep import parse_qubit_range


def run(weights=None, delta=1e-3, qubits=None, max_terms=1_000_000, verbose=True, backend="numpy"):
    """
    Run weight-based truncation experiment.

    Parameters
    ----------
    weights : list[int], optional
        Max weight values to test.
    delta : float
        Coefficient truncation threshold. Must be > 0 (weight-only
        is infeasible due to combinatorial explosion of Pauli strings).
    qubits : list[int], optional
    max_terms : int
        Max Pauli terms per qubit.
    verbose : bool

    Returns
    -------
    list[ExperimentResult]
    """
    if weights is None:
        weights = [3, 5, 7, 10, 15, 20]
    if qubits is None:
        qubits = list(range(P3_N_QUBITS))

    if verbose:
        print("\n" + "=" * 60)
        print("  Experiment 3: Weight-Based Truncation")
        print(f"  (delta = {delta:.1e} — {'weight only' if delta == 0 else 'combined'})")
        print("=" * 60)

    qc = load_p3_circuit()
    results = []

    for w in weights:
        if verbose:
            print(f"\n  max_weight = {w} ...")

        qubit_results, elapsed = run_propagation(
            qc,
            qubits,
            delta=delta,
            max_terms=max_terms,
            max_weight=w,
            truncation_mode="absolute",
            backend=backend,
        )

        result = make_experiment_result(
            name="exp03",
            method=f"Weight k={w}" + (f" d={delta:.0e}" if delta > 0 else ""),
            params={"max_weight": w, "delta": delta, "max_terms": max_terms},
            qubit_results=qubit_results,
            total_elapsed=elapsed,
        )
        results.append(result)

        if verbose:
            print_comparison(f"Weight max_weight={w}", qubit_results)
            print(f"  Time: {elapsed:.1f}s | Peak terms: {result.peak_terms:,}")

    if verbose and len(results) > 1:
        print_table(results)

    best = min(results, key=lambda r: r.hamming_distance)
    save_result(best, "exp03_best.json")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Exp03: Weight truncation")
    parser.add_argument("--quick", action="store_true", help="Quick mode (qubits 0-9 only)")
    parser.add_argument(
        "--qubits", type=str, default=None, help="Qubit range e.g. 0-4 or 0,1,2,3,4"
    )
    parser.add_argument("--weights", type=int, nargs="+", help="Max weight values")
    parser.add_argument("--delta", type=float, default=1e-3, help="Coefficient threshold")
    parser.add_argument(
        "--max-terms", type=int, default=1_000_000, help="Max Pauli terms per qubit"
    )
    parser.add_argument(
        "--backend",
        default="numpy",
        choices=["numpy", "pauli_prop", "cuda"],
        help="Backend: numpy (default), pauli_prop (Rust), cuda (GPU)",
    )
    args = parser.parse_args()

    if args.qubits is not None:
        qubits = parse_qubit_range(args.qubits, P3_N_QUBITS)
    else:
        qubits = list(range(10)) if args.quick else None
    run(
        weights=args.weights,
        delta=args.delta,
        qubits=qubits,
        max_terms=args.max_terms,
        backend=args.backend,
    )
