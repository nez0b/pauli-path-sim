#!/usr/bin/env python
"""
Master runner for all P3 Pauli propagation experiments.

Usage:
    python experiments/run_all.py                     # All experiments
    python experiments/run_all.py --exp 1 3           # Specific experiments
    python experiments/run_all.py --quick              # Quick mode (qubits 0-9)
    python experiments/run_all.py --quick --exp 1 5   # Quick + specific
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from experiments.utils import RESULTS_DIR, print_table


def run_all(experiments=None, quick=False, workers=1, verbose=True):
    """
    Run selected experiments and produce comparison.

    Parameters
    ----------
    experiments : list[int], optional
        Which experiments to run (1-6). None = all.
    quick : bool
        Quick mode — only qubits 0-9.
    workers : int
        Parallel workers for exp06.
    verbose : bool

    Returns
    -------
    list[ExperimentResult]
    """
    if experiments is None:
        experiments = [1, 2, 3, 4, 5, 6, 7, 8, 9]

    qubits = list(range(10)) if quick else None

    all_results = []
    total_t0 = time.perf_counter()

    if verbose:
        mode_str = "QUICK (qubits 0-9)" if quick else "FULL (all 30 qubits)"
        print(f"\n{'#' * 70}")
        print(f"  P3 Pauli Propagation Experiments — {mode_str}")
        print(f"  Running experiments: {experiments}")
        print(f"{'#' * 70}")

    if 1 in experiments:
        from experiments.exp01_baseline import run as run_exp01

        results = run_exp01(qubits=qubits, verbose=verbose)
        best = min(results, key=lambda r: r.hamming_distance)
        all_results.append(best)

    if 2 in experiments:
        from experiments.exp02_relative import run as run_exp02

        results = run_exp02(qubits=qubits, verbose=verbose)
        best = min(results, key=lambda r: r.hamming_distance)
        all_results.append(best)

    if 3 in experiments:
        from experiments.exp03_weight import run as run_exp03

        results = run_exp03(qubits=qubits, verbose=verbose)
        best = min(results, key=lambda r: r.hamming_distance)
        all_results.append(best)

    if 4 in experiments:
        from experiments.exp04_combined import run as run_exp04

        results = run_exp04(qubits=qubits, verbose=verbose)
        best = min(results, key=lambda r: r.hamming_distance)
        all_results.append(best)

    if 5 in experiments:
        from experiments.exp05_lightcone import run as run_exp05

        # Use best known delta from exp01 for lightcone comparison
        results = run_exp05(delta=1e-3, qubits=qubits, verbose=verbose)
        best = min(results, key=lambda r: r.hamming_distance)
        all_results.append(best)

    if 6 in experiments:
        from experiments.exp06_full import run as run_exp06

        results = run_exp06(qubits=qubits, n_workers=workers, verbose=verbose)
        best = min(results, key=lambda r: (r.hamming_distance, r.total_elapsed))
        all_results.append(best)

    if 7 in experiments:
        from experiments.exp07_error_certificate import run as run_exp07

        # exp07 returns a dict (not ExperimentResult list), run for diagnostics
        run_exp07(qubits=[0, 5, 10, 15, 20] if qubits is None else qubits[:5], verbose=verbose)

    if 8 in experiments:
        from experiments.exp08_circuit_analysis import run as run_exp08

        # exp08 returns analysis dict (not ExperimentResult list), run for diagnostics
        run_exp08(qubits=qubits, verbose=verbose)

    if 9 in experiments:
        from experiments.exp09_adaptive import run as run_exp09

        results = run_exp09(qubits=qubits, verbose=verbose)
        best = min(results, key=lambda r: (r.hamming_distance, r.total_elapsed))
        all_results.append(best)

    total_elapsed = time.perf_counter() - total_t0

    # Summary
    if verbose and all_results:
        print(f"\n{'#' * 70}")
        print("  FINAL COMPARISON (best from each experiment)")
        print(f"{'#' * 70}")
        print_table(all_results)
        print(f"\n  Total runtime: {total_elapsed:.1f}s")

        overall_best = min(all_results, key=lambda r: (r.hamming_distance, r.total_elapsed))
        print(f"\n  OVERALL BEST: {overall_best.experiment} — {overall_best.method}")
        print(f"  Accuracy: {overall_best.accuracy:.1%} | HD: {overall_best.hamming_distance}")
        print(f"  Bitstring: {overall_best.bitstring}")

    # Save consolidated results
    ts = time.strftime("%Y%m%d_%H%M%S")
    comparison = {
        "timestamp": ts,
        "mode": "quick" if quick else "full",
        "experiments_run": experiments,
        "total_elapsed": total_elapsed,
        "results": [r.to_dict() for r in all_results],
    }
    path = RESULTS_DIR / f"comparison_{ts}.json"
    with open(path, "w") as f:
        json.dump(comparison, f, indent=2)
    if verbose:
        print(f"\n  Saved comparison: {path}")

    return all_results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run P3 Pauli propagation experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--exp", type=int, nargs="+", help="Experiments to run (1-9)")
    parser.add_argument("--quick", action="store_true", help="Quick mode (qubits 0-9 only)")
    parser.add_argument("--workers", type=int, default=1, help="Parallel workers for exp06")
    parser.add_argument("--quiet", action="store_true", help="Minimal output")
    args = parser.parse_args()

    run_all(
        experiments=args.exp,
        quick=args.quick,
        workers=args.workers,
        verbose=not args.quiet,
    )
