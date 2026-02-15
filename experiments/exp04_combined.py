#!/usr/bin/env python
"""
Experiment 4: Combined Coefficient + Weight Truncation on P3.

Uses both truncation strategies simultaneously — coefficient truncation
first (removes small-magnitude terms), then weight truncation (removes
high-weight terms). Sweeps a grid of (delta, max_weight) parameters.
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


def run(
    deltas=None,
    weights=None,
    truncation_mode="absolute",
    qubits=None,
    verbose=True,
):
    """
    Run combined coefficient + weight truncation experiment.

    Parameters
    ----------
    deltas : list[float], optional
    weights : list[int], optional
    truncation_mode : str
        "absolute" or "relative" for coefficient truncation.
    qubits : list[int], optional
    verbose : bool

    Returns
    -------
    list[ExperimentResult]
    """
    if deltas is None:
        deltas = [1e-3, 5e-4, 1e-4]
    if weights is None:
        weights = [5, 8, 10, 15]
    if qubits is None:
        qubits = list(range(P3_N_QUBITS))

    if verbose:
        print("\n" + "=" * 60)
        print("  Experiment 4: Combined Coefficient + Weight Truncation")
        print(f"  Truncation mode: {truncation_mode}")
        print(
            f"  Grid: {len(deltas)} deltas x {len(weights)} weights = {len(deltas) * len(weights)} cells"
        )
        print("=" * 60)

    qc = load_p3_circuit()
    results = []

    for delta in deltas:
        for w in weights:
            if verbose:
                print(f"\n  delta={delta:.1e}, max_weight={w} ...")

            qubit_results, elapsed = run_propagation(
                qc,
                qubits,
                delta=delta,
                max_weight=w,
                truncation_mode=truncation_mode,
            )

            result = make_experiment_result(
                name="exp04",
                method=f"Comb d={delta:.0e} k={w}",
                params={
                    "delta": delta,
                    "max_weight": w,
                    "truncation_mode": truncation_mode,
                },
                qubit_results=qubit_results,
                total_elapsed=elapsed,
            )
            results.append(result)

            if verbose:
                print_comparison(f"Combined delta={delta:.1e} weight={w}", qubit_results)
                print(f"  Time: {elapsed:.1f}s | Peak terms: {result.peak_terms:,}")

    if verbose and len(results) > 1:
        # Print as grid
        print(f"\n  {'Accuracy Grid':^50}")
        header = f"  {'delta':<12}" + "".join(f"{'k=' + str(w):>10}" for w in weights)
        print(header)
        print("  " + "-" * (12 + 10 * len(weights)))
        idx = 0
        for delta in deltas:
            row = f"  {delta:<12.1e}"
            for _ in weights:
                r = results[idx]
                row += f"{r.accuracy:>9.1%} "
                idx += 1
            print(row)

        print_table(results)

    best = min(results, key=lambda r: r.hamming_distance)
    save_result(best, "exp04_best.json")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Exp04: Combined truncation")
    parser.add_argument("--quick", action="store_true", help="Quick mode (qubits 0-9 only)")
    parser.add_argument("--deltas", type=float, nargs="+", help="Delta values")
    parser.add_argument("--weights", type=int, nargs="+", help="Max weight values")
    parser.add_argument("--mode", default="absolute", choices=["absolute", "relative"])
    args = parser.parse_args()

    qubits = list(range(10)) if args.quick else None
    run(deltas=args.deltas, weights=args.weights, truncation_mode=args.mode, qubits=qubits)
