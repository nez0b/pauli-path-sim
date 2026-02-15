#!/usr/bin/env python
"""
Experiment 2: Relative (HQAP-style) Truncation on P3.

Compares relative truncation (|c| < delta * L1_norm) against absolute
truncation. Relative truncation adapts the cutoff to the operator's
current scale, which may preserve important terms better.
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


def run(deltas=None, qubits=None, verbose=True):
    """
    Run relative truncation experiment.

    Parameters
    ----------
    deltas : list[float], optional
        Delta values (relative cutoff = delta * L1_norm).
    qubits : list[int], optional
    verbose : bool

    Returns
    -------
    list[ExperimentResult]
    """
    if deltas is None:
        # Relative cutoff is delta * L1_norm, so effective threshold is
        # higher than delta. Use smaller values than absolute.
        deltas = [1e-3, 5e-4, 1e-4, 5e-5, 1e-5]
    if qubits is None:
        qubits = list(range(P3_N_QUBITS))

    if verbose:
        print("\n" + "=" * 60)
        print("  Experiment 2: Relative (HQAP) Truncation")
        print("=" * 60)

    qc = load_p3_circuit()
    results = []

    for delta in deltas:
        if verbose:
            print(f"\n  delta = {delta:.1e} (relative) ...")

        qubit_results, elapsed = run_propagation(
            qc, qubits, delta=delta, truncation_mode="relative"
        )

        result = make_experiment_result(
            name="exp02",
            method=f"Relative d={delta:.0e}",
            params={"delta": delta, "truncation_mode": "relative"},
            qubit_results=qubit_results,
            total_elapsed=elapsed,
        )
        results.append(result)

        if verbose:
            print_comparison(f"Relative delta={delta:.1e}", qubit_results)
            print(f"  Time: {elapsed:.1f}s | Peak terms: {result.peak_terms:,}")

    if verbose and len(results) > 1:
        print_table(results)

    best = min(results, key=lambda r: r.hamming_distance)
    save_result(best, "exp02_best.json")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Exp02: Relative truncation")
    parser.add_argument("--quick", action="store_true", help="Quick mode (qubits 0-9 only)")
    parser.add_argument("--delta", type=float, nargs="+", help="Delta values to test")
    args = parser.parse_args()

    qubits = list(range(10)) if args.quick else None
    run(deltas=args.delta, qubits=qubits)
