#!/usr/bin/env python
"""
Experiment 6: Full Optimized Pipeline for P3.

Combines all optimizations:
1. Backward lightcone pruning (free speedup, exact)
2. Coefficient truncation (absolute or relative)
3. Weight-based truncation
4. Parallel execution across qubits via ProcessPoolExecutor

Uses the best parameters discovered from experiments 1-5, and also
sweeps a few candidate configurations to find the optimal setting.
"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

from experiments.utils import (
    P3_GROUND_TRUTH,
    P3_N_QUBITS,
    QubitResult,
    load_p3_circuit,
    make_experiment_result,
    print_comparison,
    print_table,
    save_result,
)


def _solve_qubit(args):
    """Solve a single qubit (picklable for ProcessPoolExecutor)."""
    gate_data, n, qi, delta, max_terms, truncation_mode, max_weight = args
    from pps.backends.numpy_backend import _propagate_single_qubit

    t0 = time.perf_counter()
    z_exp, num_final, max_seen = _propagate_single_qubit(
        gate_data, n, qi, delta, max_terms, truncation_mode=truncation_mode, max_weight=max_weight
    )
    elapsed = time.perf_counter() - t0

    predicted = "0" if z_exp > 0 else "1"
    correct = predicted == P3_GROUND_TRUTH[qi]

    return QubitResult(
        qubit=qi,
        z_expectation=z_exp,
        predicted_bit=predicted,
        correct=correct,
        num_terms_final=num_final,
        max_num_terms=max_seen,
        elapsed=elapsed,
    )


def run(
    configs=None,
    qubits=None,
    n_workers=1,
    verbose=True,
):
    """
    Run fully optimized pipeline with all optimizations.

    Parameters
    ----------
    configs : list[dict], optional
        List of parameter configurations to try. Each dict has keys:
        delta, max_weight, truncation_mode.
    qubits : list[int], optional
    n_workers : int
        Number of parallel workers. 1 = sequential.
    verbose : bool

    Returns
    -------
    list[ExperimentResult]
    """
    if qubits is None:
        qubits = list(range(P3_N_QUBITS))

    if configs is None:
        configs = [
            {"delta": 1e-3, "max_weight": 10, "truncation_mode": "absolute"},
            {"delta": 5e-4, "max_weight": 10, "truncation_mode": "absolute"},
            {"delta": 1e-4, "max_weight": 15, "truncation_mode": "absolute"},
            {"delta": 5e-4, "max_weight": 15, "truncation_mode": "absolute"},
            {"delta": 1e-4, "max_weight": None, "truncation_mode": "absolute"},
            {"delta": 1e-4, "max_weight": 10, "truncation_mode": "relative"},
        ]

    if verbose:
        print("\n" + "=" * 60)
        print("  Experiment 6: Full Optimized Pipeline")
        print(f"  Workers: {n_workers} | Configs: {len(configs)}")
        print("=" * 60)

    from pps.backends.numpy_backend import NumpyBackend, _extract_gate_data
    from pps.lightcone import prune_to_lightcone

    qc = load_p3_circuit()
    backend = NumpyBackend()
    qc = backend._ensure_supported_basis(qc)
    n = qc.num_qubits
    gate_data = _extract_gate_data(qc)

    # Precompute lightcone-pruned gate data per qubit
    if verbose:
        print("\n  Precomputing lightcone pruning ...")
    lc_gate_data = {}
    for qi in qubits:
        lc_gate_data[qi] = prune_to_lightcone(gate_data, n, qi)
    if verbose:
        avg_reduction = sum(1 - len(lc_gate_data[qi]) / len(gate_data) for qi in qubits) / len(
            qubits
        )
        print(f"  Average lightcone reduction: {avg_reduction:.1%}")

    results = []

    for cfg in configs:
        delta = cfg["delta"]
        max_weight = cfg.get("max_weight")
        truncation_mode = cfg.get("truncation_mode", "absolute")
        max_terms = cfg.get("max_terms", 1_000_000)

        method = f"Full d={delta:.0e}"
        if max_weight:
            method += f" k={max_weight}"
        method += f" {truncation_mode[:3]}"

        if verbose:
            print(f"\n  {method} ...")

        t_total = time.perf_counter()

        # Build tasks
        tasks = [
            (lc_gate_data[qi], n, qi, delta, max_terms, truncation_mode, max_weight)
            for qi in qubits
        ]

        if n_workers > 1:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                qubit_results = list(pool.map(_solve_qubit, tasks))
        else:
            qubit_results = [_solve_qubit(t) for t in tasks]

        total_elapsed = time.perf_counter() - t_total

        result = make_experiment_result(
            name="exp06",
            method=method,
            params={
                "delta": delta,
                "max_weight": max_weight,
                "truncation_mode": truncation_mode,
                "lightcone": True,
                "n_workers": n_workers,
            },
            qubit_results=qubit_results,
            total_elapsed=total_elapsed,
        )
        results.append(result)

        if verbose:
            print_comparison(method, qubit_results)
            print(f"  Time: {total_elapsed:.1f}s | Peak terms: {result.peak_terms:,}")

    if verbose and len(results) > 1:
        print_table(results)

    best = min(results, key=lambda r: (r.hamming_distance, r.total_elapsed))
    save_result(best, "exp06_best.json")

    if verbose:
        print(f"\n  BEST CONFIG: {best.method}")
        print(f"  Accuracy: {best.accuracy:.1%} | HD: {best.hamming_distance}")
        print(f"  Bitstring: {best.bitstring}")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Exp06: Full optimized pipeline")
    parser.add_argument("--quick", action="store_true", help="Quick mode (qubits 0-9 only)")
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel workers")
    args = parser.parse_args()

    qubits = list(range(10)) if args.quick else None
    run(qubits=qubits, n_workers=args.workers)
