#!/usr/bin/env python
"""
Experiment 8: Circuit Structure Analysis.

Analyzes P3's circuit structure to understand *why* certain qubits are harder
to simulate than others. Computes per-qubit metrics that predict optimal
truncation parameters.

Paper reference: Angrisani et al. §2 (algorithm), §A.2.1 (geometric dimension),
§A.4 (lightcone complexity), González-García §3 ((Q,k)-sparseness).

Key analyses:
  1. Gate composition profile (rotation vs Clifford density)
  2. Per-qubit rotation gate counts and lightcone composition
  3. Weight growth analysis during backward propagation
  4. Qubit interaction graph from CZ gates
"""

import json
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

from experiments.utils import (
    P3_GROUND_TRUTH,
    P3_N_QUBITS,
    RESULTS_DIR,
    load_p3_circuit,
)


def gate_composition_profile(gate_data):
    """
    Analyze gate composition of the transpiled circuit.

    Returns
    -------
    dict with gate counts, rotation/Clifford breakdown, and ratios.
    """
    gate_counts = Counter()
    for gate_name, _, _ in gate_data:
        gate_counts[gate_name] += 1

    rotation_gates = {"rz", "rx", "ry"}
    clifford_gates = {"cz", "cx", "cnot", "h", "s", "x", "swap"}

    n_rotation = sum(gate_counts.get(g, 0) for g in rotation_gates)
    n_clifford = sum(gate_counts.get(g, 0) for g in clifford_gates)
    total = len(gate_data)

    return {
        "total_gates": total,
        "gate_counts": dict(gate_counts),
        "n_rotation": n_rotation,
        "n_clifford": n_clifford,
        "rotation_fraction": n_rotation / total if total > 0 else 0,
        "clifford_fraction": n_clifford / total if total > 0 else 0,
    }


def per_qubit_gate_counts(gate_data, n_qubits):
    """
    Count how many rotation and Clifford gates touch each qubit.

    Returns
    -------
    dict mapping qubit_idx -> {"rotation": int, "clifford": int, "total": int}
    """
    rotation_gates = {"rz", "rx", "ry"}
    counts = {}
    for qi in range(n_qubits):
        counts[qi] = {"rotation": 0, "clifford": 0, "total": 0}

    for gate_name, qubits, _ in gate_data:
        is_rot = gate_name in rotation_gates
        for q in qubits:
            counts[q]["total"] += 1
            if is_rot:
                counts[q]["rotation"] += 1
            else:
                counts[q]["clifford"] += 1

    return counts


def lightcone_rotation_analysis(gate_data, n_qubits, qubits=None):
    """
    For each target qubit, count rotation gates in its backward lightcone.

    Parameters
    ----------
    gate_data : list
    n_qubits : int
    qubits : list[int], optional
        Qubits to analyze. Default: all.

    Returns
    -------
    dict mapping qubit_idx -> dict with lightcone stats + rotation counts.
    """
    from pps.lightcone import compute_backward_lightcone, lightcone_stats

    if qubits is None:
        qubits = list(range(n_qubits))

    rotation_gates = {"rz", "rx", "ry"}
    results = {}

    for qi in qubits:
        stats = lightcone_stats(gate_data, n_qubits, qi)
        lc_indices = compute_backward_lightcone(gate_data, n_qubits, qi)

        # Count rotation gates in lightcone
        lc_rotations = 0
        lc_cliffords = 0
        for idx in lc_indices:
            gate_name = gate_data[idx][0]
            if gate_name in rotation_gates:
                lc_rotations += 1
            else:
                lc_cliffords += 1

        stats["lightcone_rotations"] = lc_rotations
        stats["lightcone_cliffords"] = lc_cliffords
        stats["lightcone_rotation_fraction"] = (
            lc_rotations / stats["lightcone_gates"] if stats["lightcone_gates"] > 0 else 0
        )
        results[qi] = stats

    return results


def weight_growth_analysis(gate_data, n, target_qubit, delta=1e-4, max_terms=1_000_000):
    """
    Track weight distribution during backward propagation for a single qubit.

    Instruments the propagation loop to record weight statistics at
    regular intervals.

    Parameters
    ----------
    gate_data : list
    n : int
    target_qubit : int
    delta : float
    max_terms : int

    Returns
    -------
    list of dict, each with:
        step, gate_name, num_terms, max_weight, mean_weight, weight_histogram
    """
    from pps.backends.numpy_backend import GATE_MAP, truncate

    # Initialize with Z on target
    pauli = tuple(3 if i == target_qubit else 0 for i in range(n))
    pauli_sum = {pauli: complex(1.0)}

    snapshots = []
    total_gates = len(gate_data)
    # Take snapshots every ~5% of gates, plus first and last
    snapshot_interval = max(1, total_gates // 20)

    for step, (gate_name, qubits, params) in enumerate(reversed(gate_data)):
        handler_info = GATE_MAP.get(gate_name)
        if handler_info is None:
            continue

        mode, func = handler_info
        if mode == "single":
            pauli_sum = func(pauli_sum, qubits[0], params[0])
        elif mode == "single_no_param":
            pauli_sum = func(pauli_sum, qubits[0])
        elif mode == "double":
            pauli_sum = func(pauli_sum, qubits[0], qubits[1], params[0])
        elif mode == "double_no_param":
            pauli_sum = func(pauli_sum, qubits[0], qubits[1])

        # Truncate
        if delta > 0:
            pauli_sum = truncate(pauli_sum, delta)
        if len(pauli_sum) > max_terms:
            sorted_items = sorted(pauli_sum.items(), key=lambda x: abs(x[1]), reverse=True)
            pauli_sum = dict(sorted_items[:max_terms])

        # Record snapshot at intervals
        if step % snapshot_interval == 0 or step == total_gates - 1:
            weights = [sum(1 for pi in p if pi != 0) for p in pauli_sum]
            hist = Counter(weights)
            snapshots.append(
                {
                    "step": step,
                    "gate_name": gate_name,
                    "progress_pct": 100.0 * (step + 1) / total_gates,
                    "num_terms": len(pauli_sum),
                    "max_weight": max(weights) if weights else 0,
                    "mean_weight": sum(weights) / len(weights) if weights else 0,
                    "weight_histogram": dict(sorted(hist.items())),
                }
            )

    return snapshots


def connectivity_analysis(gate_data, n_qubits):
    """
    Build qubit interaction graph from two-qubit gates and compute
    graph statistics.

    Returns
    -------
    dict with adjacency info, degree distribution, and graph metrics.
    """
    two_qubit_gates = {"cz", "cx", "cnot", "swap", "rzz"}
    edges = defaultdict(int)
    adj = defaultdict(set)

    for gate_name, qubits, _ in gate_data:
        if gate_name in two_qubit_gates and len(qubits) == 2:
            q0, q1 = sorted(qubits)
            edges[(q0, q1)] += 1
            adj[q0].add(q1)
            adj[q1].add(q0)

    # Degree distribution
    degrees = {q: len(adj.get(q, set())) for q in range(n_qubits)}

    # Clustering coefficient per node
    clustering = {}
    for q in range(n_qubits):
        neighbors = adj.get(q, set())
        k = len(neighbors)
        if k < 2:
            clustering[q] = 0.0
            continue
        # Count edges between neighbors
        neighbor_edges = 0
        nlist = list(neighbors)
        for i, ni in enumerate(nlist):
            for nj in nlist[i + 1 :]:
                if nj in adj.get(ni, set()):
                    neighbor_edges += 1
        max_edges = k * (k - 1) / 2
        clustering[q] = neighbor_edges / max_edges if max_edges > 0 else 0.0

    avg_clustering = sum(clustering.values()) / n_qubits if n_qubits > 0 else 0
    avg_degree = sum(degrees.values()) / n_qubits if n_qubits > 0 else 0

    return {
        "n_edges": len(edges),
        "total_two_qubit_gates": sum(edges.values()),
        "edge_weights": {f"{q0}-{q1}": c for (q0, q1), c in sorted(edges.items())},
        "degrees": degrees,
        "avg_degree": avg_degree,
        "max_degree": max(degrees.values()) if degrees else 0,
        "clustering_coefficients": clustering,
        "avg_clustering": avg_clustering,
    }


def run(qubits=None, verbose=True):
    """
    Run circuit structure analysis experiment.

    Parameters
    ----------
    qubits : list[int], optional
        Qubits for detailed analysis. Default: all 30.
    verbose : bool

    Returns
    -------
    dict with all analysis results.
    """
    if qubits is None:
        qubits = list(range(P3_N_QUBITS))

    from pps.backends.numpy_backend import NumpyBackend, _extract_gate_data

    if verbose:
        print("\n" + "=" * 70)
        print("  Experiment 8: Circuit Structure Analysis")
        print("=" * 70)

    qc = load_p3_circuit()
    backend = NumpyBackend()
    qc = backend._ensure_supported_basis(qc)
    n = qc.num_qubits
    gate_data = _extract_gate_data(qc)

    t_total = time.perf_counter()

    # 1. Gate composition
    if verbose:
        print("\n  1. Gate Composition Profile")
        print("  " + "-" * 40)
    composition = gate_composition_profile(gate_data)
    if verbose:
        print(f"  Total gates: {composition['total_gates']}")
        for g, c in sorted(composition["gate_counts"].items(), key=lambda x: -x[1]):
            print(f"    {g:>6}: {c:>5}")
        print(
            f"  Rotation gates: {composition['n_rotation']} "
            f"({composition['rotation_fraction']:.1%})"
        )
        print(
            f"  Clifford gates: {composition['n_clifford']} "
            f"({composition['clifford_fraction']:.1%})"
        )

    # 2. Per-qubit gate counts
    if verbose:
        print("\n  2. Per-Qubit Gate Counts")
        print("  " + "-" * 40)
    qubit_counts = per_qubit_gate_counts(gate_data, n)
    if verbose:
        print(f"  {'Qubit':>5} | {'Rotation':>8} | {'Clifford':>8} | {'Total':>6} | GT")
        print(f"  {'-' * 5}-+-{'-' * 8}-+-{'-' * 8}-+-{'-' * 6}-+---")
        for qi in qubits:
            qc_info = qubit_counts[qi]
            print(
                f"  {qi:>5} | {qc_info['rotation']:>8} | {qc_info['clifford']:>8} "
                f"| {qc_info['total']:>6} | {P3_GROUND_TRUTH[qi]}"
            )

    # 3. Lightcone + rotation interaction
    if verbose:
        print("\n  3. Lightcone + Rotation Analysis")
        print("  " + "-" * 40)
    lc_analysis = lightcone_rotation_analysis(gate_data, n, qubits)
    if verbose:
        print(
            f"  {'Qubit':>5} | {'LC gates':>8} | {'LC rot':>6} | {'LC clf':>6} "
            f"| {'Rot%':>5} | {'Reduction':>9}"
        )
        print(f"  {'-' * 5}-+-{'-' * 8}-+-{'-' * 6}-+-{'-' * 6}-+-{'-' * 5}-+-{'-' * 9}")
        for qi in qubits:
            lc = lc_analysis[qi]
            print(
                f"  {qi:>5} | {lc['lightcone_gates']:>8} | {lc['lightcone_rotations']:>6} "
                f"| {lc['lightcone_cliffords']:>6} | {lc['lightcone_rotation_fraction']:>4.0%} "
                f"| {lc['reduction_pct']:>8.1f}%"
            )

    # 4. Connectivity analysis
    if verbose:
        print("\n  4. Qubit Connectivity (from CZ/CNOT gates)")
        print("  " + "-" * 40)
    connectivity = connectivity_analysis(gate_data, n)
    if verbose:
        print(f"  Unique edges: {connectivity['n_edges']}")
        print(f"  Total 2-qubit gates: {connectivity['total_two_qubit_gates']}")
        print(f"  Avg degree: {connectivity['avg_degree']:.1f}")
        print(f"  Max degree: {connectivity['max_degree']}")
        print(f"  Avg clustering coefficient: {connectivity['avg_clustering']:.3f}")
        print("\n  Degree distribution:")
        for qi in qubits:
            d = connectivity["degrees"].get(qi, 0)
            cc = connectivity["clustering_coefficients"].get(qi, 0)
            print(f"    Qubit {qi:>2}: degree={d:>2}, clustering={cc:.2f}")

    # 5. Weight growth for representative qubits
    repr_qubits = [0, 10, 20] if len(qubits) > 5 else qubits[:3]
    if verbose:
        print(f"\n  5. Weight Growth Analysis (qubits {repr_qubits})")
        print("  " + "-" * 40)

    weight_growth = {}
    for qi in repr_qubits:
        if verbose:
            print(f"\n  Qubit {qi}:")
        from pps.lightcone import prune_to_lightcone

        pruned = prune_to_lightcone(gate_data, n, qi)
        snapshots = weight_growth_analysis(pruned, n, qi, delta=1e-4)
        weight_growth[qi] = snapshots

        if verbose:
            print(
                f"  {'Step':>6} | {'%':>5} | {'#terms':>8} | {'max_w':>5} | {'mean_w':>6} | gate"
            )
            print(f"  {'-' * 6}-+-{'-' * 5}-+-{'-' * 8}-+-{'-' * 5}-+-{'-' * 6}-+------")
            for s in snapshots:
                print(
                    f"  {s['step']:>6} | {s['progress_pct']:>4.0f}% "
                    f"| {s['num_terms']:>8} | {s['max_weight']:>5} "
                    f"| {s['mean_weight']:>5.1f} | {s['gate_name']}"
                )

    total_elapsed = time.perf_counter() - t_total

    # Difficulty ranking
    if verbose:
        print(f"\n{'=' * 70}")
        print("  DIFFICULTY RANKING (by lightcone rotation count)")
        print(f"{'=' * 70}")
        ranked = sorted(qubits, key=lambda q: lc_analysis[q]["lightcone_rotations"], reverse=True)
        for rank, qi in enumerate(ranked, 1):
            lc = lc_analysis[qi]
            print(
                f"  {rank:>2}. Qubit {qi:>2}: {lc['lightcone_rotations']:>4} rotations "
                f"in {lc['lightcone_gates']:>4} LC gates "
                f"(GT={P3_GROUND_TRUTH[qi]})"
            )

        print(f"\n  Total analysis time: {total_elapsed:.1f}s")

    # Save results
    result_data = {
        "experiment": "exp08",
        "method": "Circuit Structure Analysis",
        "total_elapsed": total_elapsed,
        "composition": composition,
        "qubit_gate_counts": {str(k): v for k, v in qubit_counts.items()},
        "lightcone_analysis": {str(k): v for k, v in lc_analysis.items()},
        "connectivity": {
            "n_edges": connectivity["n_edges"],
            "total_two_qubit_gates": connectivity["total_two_qubit_gates"],
            "avg_degree": connectivity["avg_degree"],
            "max_degree": connectivity["max_degree"],
            "avg_clustering": connectivity["avg_clustering"],
            "degrees": {str(k): v for k, v in connectivity["degrees"].items()},
        },
        "weight_growth": {str(k): v for k, v in weight_growth.items()},
    }
    path = RESULTS_DIR / "exp08_circuit_analysis.json"
    with open(path, "w") as f:
        json.dump(result_data, f, indent=2, default=float)
    if verbose:
        print(f"\n  Saved: {path}")

    return result_data


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Exp08: Circuit structure analysis")
    parser.add_argument("--quick", action="store_true", help="Quick mode (qubits 0-9 only)")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    qubits = list(range(10)) if args.quick else None
    run(qubits=qubits, verbose=not args.quiet)
