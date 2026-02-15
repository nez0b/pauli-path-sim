#!/usr/bin/env python
"""
Experiment 5: Backward Lightcone Pruning on P3.

For each target qubit, prunes the circuit to only gates in the backward
lightcone. Gates outside the lightcone cannot affect the measurement,
so this is an exact optimization with zero accuracy cost.

Also combines lightcone pruning with the best truncation settings
from previous experiments.

Reference: Eddins et al. (arXiv:2409.04401)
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
    delta=1e-3,
    max_weight=None,
    truncation_mode="absolute",
    qubits=None,
    verbose=True,
):
    """
    Run lightcone pruning experiment.

    Parameters
    ----------
    delta : float
        Coefficient truncation threshold.
    max_weight : int, optional
        Pauli weight cutoff.
    truncation_mode : str
    qubits : list[int], optional
    verbose : bool

    Returns
    -------
    list[ExperimentResult]
        Two results: without lightcone and with lightcone, for comparison.
    """
    if qubits is None:
        qubits = list(range(P3_N_QUBITS))

    if verbose:
        print("\n" + "=" * 60)
        print("  Experiment 5: Backward Lightcone Pruning")
        print(f"  delta={delta:.1e}, max_weight={max_weight}, mode={truncation_mode}")
        print("=" * 60)

    from pps.backends.numpy_backend import NumpyBackend, _extract_gate_data
    from pps.lightcone import lightcone_stats, prune_to_lightcone

    qc = load_p3_circuit()
    backend = NumpyBackend()
    qc = backend._ensure_supported_basis(qc)
    n = qc.num_qubits
    gate_data = _extract_gate_data(qc)

    # Compute lightcone stats for all target qubits
    if verbose:
        print("\n  Lightcone analysis:")
        print(f"  {'Qubit':>6} {'LC Gates':>10} {'Total':>8} {'Reduction':>10} {'Active Qs':>10}")
        print(f"  {'-' * 6} {'-' * 10} {'-' * 8} {'-' * 10} {'-' * 10}")

    gate_data_overrides = {}
    for qi in qubits:
        stats = lightcone_stats(gate_data, n, qi)
        pruned = prune_to_lightcone(gate_data, n, qi)
        gate_data_overrides[qi] = pruned

        if verbose:
            print(
                f"  {qi:>6} {stats['lightcone_gates']:>10} {stats['total_gates']:>8} "
                f"{stats['reduction_pct']:>9.1f}% {stats['active_qubits']:>10}"
            )

    results = []

    # Run WITHOUT lightcone (baseline at this delta)
    if verbose:
        print("\n  Running WITHOUT lightcone pruning ...")

    qr_no_lc, elapsed_no_lc = run_propagation(
        qc, qubits, delta=delta, max_weight=max_weight, truncation_mode=truncation_mode
    )
    result_no_lc = make_experiment_result(
        name="exp05",
        method=f"No LC d={delta:.0e}" + (f" k={max_weight}" if max_weight else ""),
        params={
            "delta": delta,
            "max_weight": max_weight,
            "lightcone": False,
            "truncation_mode": truncation_mode,
        },
        qubit_results=qr_no_lc,
        total_elapsed=elapsed_no_lc,
    )
    results.append(result_no_lc)

    if verbose:
        print_comparison("Without Lightcone", qr_no_lc)
        print(f"  Time: {elapsed_no_lc:.1f}s | Peak terms: {result_no_lc.peak_terms:,}")

    # Run WITH lightcone
    if verbose:
        print("\n  Running WITH lightcone pruning ...")

    qr_lc, elapsed_lc = run_propagation(
        qc,
        qubits,
        delta=delta,
        max_weight=max_weight,
        truncation_mode=truncation_mode,
        gate_data_override=gate_data_overrides,
    )
    result_lc = make_experiment_result(
        name="exp05",
        method=f"LC d={delta:.0e}" + (f" k={max_weight}" if max_weight else ""),
        params={
            "delta": delta,
            "max_weight": max_weight,
            "lightcone": True,
            "truncation_mode": truncation_mode,
        },
        qubit_results=qr_lc,
        total_elapsed=elapsed_lc,
    )
    results.append(result_lc)

    if verbose:
        print_comparison("With Lightcone", qr_lc)
        print(f"  Time: {elapsed_lc:.1f}s | Peak terms: {result_lc.peak_terms:,}")
        speedup = elapsed_no_lc / elapsed_lc if elapsed_lc > 0 else float("inf")
        print(f"\n  Speedup from lightcone: {speedup:.2f}x")

        # Check if predictions match (they should for exact pruning)
        bs_no_lc = "".join(r.predicted_bit for r in qr_no_lc)
        bs_lc = "".join(r.predicted_bit for r in qr_lc)
        match = bs_no_lc == bs_lc
        print(f"  Predictions match: {'YES' if match else 'NO (unexpected!)'}")

    print_table(results)
    save_result(result_lc, "exp05_best.json")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Exp05: Lightcone pruning")
    parser.add_argument("--quick", action="store_true", help="Quick mode (qubits 0-9 only)")
    parser.add_argument("--delta", type=float, default=1e-3, help="Delta value")
    parser.add_argument("--max-weight", type=int, default=None, help="Max Pauli weight")
    parser.add_argument("--mode", default="absolute", choices=["absolute", "relative"])
    args = parser.parse_args()

    qubits = list(range(10)) if args.quick else None
    run(delta=args.delta, max_weight=args.max_weight, truncation_mode=args.mode, qubits=qubits)
