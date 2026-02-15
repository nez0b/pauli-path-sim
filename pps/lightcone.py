"""
Backward lightcone pruning for Pauli-path propagation.

For each target qubit, identifies the set of gates in the backward
lightcone — i.e., gates that can affect the qubit's measurement outcome.
Gates outside the lightcone commute with the observable and can be skipped,
giving a "free" speedup with zero accuracy cost.

Reference: Eddins et al. (arXiv:2409.04401) — lightcone shading for
error mitigation via Pauli transfer matrices.
"""


def compute_backward_lightcone(gate_data, n_qubits, target_qubit):
    """
    Compute the backward lightcone for a target qubit.

    Starting from the target qubit at the end of the circuit, trace
    backward: any gate touching an "active" qubit adds all its qubits
    to the active set.

    Parameters
    ----------
    gate_data : list of (gate_name, qubit_indices, params)
        Gate list from _extract_gate_data().
    n_qubits : int
        Total number of qubits in the circuit.
    target_qubit : int
        Qubit whose Z expectation we want to compute.

    Returns
    -------
    set[int]
        Indices of gates in the backward lightcone.
    """
    active = {target_qubit}
    in_lightcone = set()

    for idx in range(len(gate_data) - 1, -1, -1):
        _, qubits, _ = gate_data[idx]
        if set(qubits) & active:
            in_lightcone.add(idx)
            active.update(qubits)

    return in_lightcone


def prune_to_lightcone(gate_data, n_qubits, target_qubit):
    """
    Return a pruned gate list containing only backward-lightcone gates.

    Parameters
    ----------
    gate_data : list of (gate_name, qubit_indices, params)
    n_qubits : int
    target_qubit : int

    Returns
    -------
    list of (gate_name, qubit_indices, params)
        Pruned gate list (order preserved).
    """
    lc = compute_backward_lightcone(gate_data, n_qubits, target_qubit)
    return [gate_data[i] for i in sorted(lc)]


def lightcone_stats(gate_data, n_qubits, target_qubit):
    """
    Compute lightcone statistics for a target qubit.

    Returns
    -------
    dict with keys:
        target_qubit, total_gates, lightcone_gates, reduction_pct, active_qubits
    """
    active = {target_qubit}
    in_lightcone = set()

    for idx in range(len(gate_data) - 1, -1, -1):
        _, qubits, _ = gate_data[idx]
        if set(qubits) & active:
            in_lightcone.add(idx)
            active.update(qubits)

    total = len(gate_data)
    lc_size = len(in_lightcone)
    return {
        "target_qubit": target_qubit,
        "total_gates": total,
        "lightcone_gates": lc_size,
        "reduction_pct": 100.0 * (1 - lc_size / total) if total > 0 else 0.0,
        "active_qubits": len(active),
    }
