#!/usr/bin/env python
"""
Experiment 7: Numerical Error Certificates for Weight Truncation.

Implements Monte Carlo MSE estimation from Angrisani et al. (arXiv:2409.01706v2)
§A.5, Theorem 5. For each (qubit, weight_cutoff_k) pair, samples M Pauli paths
backward through the circuit and estimates the MSE introduced by truncating
Pauli strings with weight > k.

Key insight: this provides a *certified* MSE estimate without ground truth,
making it applicable to circuits where exact simulation is infeasible.

Compares: Monte Carlo MSE vs (2/3)^{k+1} theoretical bound vs empirical error
from exp03 (when available).
"""

import sys
import time

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

from experiments.utils import (
    P3_GROUND_TRUTH,
    RESULTS_DIR,
    load_p3_circuit,
)


def run(qubits=None, weights=None, n_samples=1000, seed=42, verbose=True):
    """
    Run error certificate experiment.

    Parameters
    ----------
    qubits : list[int], optional
        Qubits to test. Default: 5 representative qubits [0, 5, 10, 15, 20].
    weights : list[int], optional
        Weight cutoffs. Default: [3, 5, 7, 10, 15].
    n_samples : int
        Monte Carlo samples per (qubit, k).
    seed : int
        Base random seed.
    verbose : bool

    Returns
    -------
    dict
        Results keyed by qubit, containing per-weight certificate data.
    """
    if qubits is None:
        qubits = [0, 5, 10, 15, 20]
    if weights is None:
        weights = [10, 15]

    from pps.backends.numpy_backend import NumpyBackend, _extract_gate_data
    from pps.error_certificate import error_certificate_sweep
    from pps.lightcone import prune_to_lightcone

    if verbose:
        print("\n" + "=" * 70)
        print("  Experiment 7: Numerical Error Certificates")
        print(f"  Qubits: {qubits}")
        print(f"  Weight cutoffs: {weights}")
        print(f"  Samples per (qubit, k): {n_samples}")
        print("=" * 70)

    qc = load_p3_circuit()
    backend = NumpyBackend()
    qc = backend._ensure_supported_basis(qc)
    n = qc.num_qubits
    gate_data = _extract_gate_data(qc)

    all_results = {}
    t_total = time.perf_counter()

    for qi in qubits:
        if verbose:
            print(f"\n  Qubit {qi} (ground truth bit: {P3_GROUND_TRUTH[qi]})")
            print(
                f"  {'k':>4} | {'MSE':>10} | {'±stderr':>10} | {'(2/3)^k+1':>10} "
                f"| {'exceed_k':>8} | {'d_γ>0':>6} | {'contrib':>7}"
            )
            print(
                f"  {'-' * 4}-+-{'-' * 10}-+-{'-' * 10}-+-{'-' * 10}"
                f"-+-{'-' * 8}-+-{'-' * 6}-+-{'-' * 7}"
            )

        # Use lightcone-pruned gates for efficiency
        pruned = prune_to_lightcone(gate_data, n, qi)

        t0 = time.perf_counter()
        sweep = error_certificate_sweep(pruned, n, qi, weights, n_samples=n_samples, seed=seed)
        elapsed = time.perf_counter() - t0

        for entry in sweep:
            entry["qubit"] = qi
            entry["elapsed"] = elapsed / len(weights)
            if verbose:
                print(
                    f"  {entry['max_weight']:>4} | {entry['mse']:>10.2e} "
                    f"| {entry['std_error']:>10.2e} | {entry['theoretical_bound']:>10.2e} "
                    f"| {entry['n_exceeding_k']:>8} | {entry['n_nonzero_dgamma']:>6} "
                    f"| {entry['n_contributing']:>7}"
                )

        all_results[qi] = sweep

        if verbose:
            print(f"  Time for qubit {qi}: {elapsed:.1f}s")

    total_elapsed = time.perf_counter() - t_total

    # Summary analysis
    if verbose:
        print(f"\n{'=' * 70}")
        print("  SUMMARY")
        print(f"{'=' * 70}")
        print(f"\n  Total time: {total_elapsed:.1f}s")

        # Check monotonicity: MSE should decrease as k increases
        print("\n  Monotonicity check (MSE should decrease with k):")
        for qi in qubits:
            mse_vals = [e["mse"] for e in all_results[qi]]
            monotone = all(a >= b for a, b in zip(mse_vals[:-1], mse_vals[1:]))
            status = "PASS" if monotone else "WARN (non-monotone — increase M?)"
            print(f"    Qubit {qi}: {status}")

        # Check if MSE < theoretical bound
        print("\n  Bound check (MSE should be <= theoretical bound):")
        for qi in qubits:
            for entry in all_results[qi]:
                k = entry["max_weight"]
                bounded = entry["mse"] <= entry["theoretical_bound"] + 2 * entry["std_error"]
                if not bounded:
                    print(
                        f"    Qubit {qi}, k={k}: MSE={entry['mse']:.2e} > "
                        f"bound={entry['theoretical_bound']:.2e} (may need more samples)"
                    )

    # Save results
    import json

    result_data = {
        "experiment": "exp07",
        "method": "Error Certificates (Theorem 5)",
        "params": {
            "n_samples": n_samples,
            "seed": seed,
            "qubits": qubits,
            "weights": weights,
        },
        "total_elapsed": total_elapsed,
        "results": {str(k): v for k, v in all_results.items()},
    }
    path = RESULTS_DIR / "exp07_error_certificates.json"
    with open(path, "w") as f:
        json.dump(result_data, f, indent=2, default=float)
    if verbose:
        print(f"\n  Saved: {path}")

    return all_results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Exp07: Numerical error certificates")
    parser.add_argument("--qubits", type=int, nargs="+", help="Qubits to test")
    parser.add_argument("--weights", type=int, nargs="+", help="Weight cutoffs")
    parser.add_argument("--samples", type=int, default=1000, help="MC samples per (qubit, k)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    run(
        qubits=args.qubits,
        weights=args.weights,
        n_samples=args.samples,
        seed=args.seed,
        verbose=not args.quiet,
    )
