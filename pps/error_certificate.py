"""
Numerical error certificates for Pauli weight truncation.

Implements Monte Carlo estimation of the MSE introduced by weight truncation
at cutoff k, following Angrisani et al. (arXiv:2409.01706v2) §A.5, Theorem 5.

For observable O = Z_i and initial state |0⟩^⊗n, samples individual Pauli
paths backward through the circuit. At each rotation gate, one branch is
chosen with probability proportional to cos²θ or sin²θ. Paths that exceed
weight k contribute to the MSE estimate; paths that stay within k contribute
zero.

This provides a *certified* MSE estimate without requiring ground truth,
making it applicable to circuits where exact simulation is infeasible.

Caveat: The rigorous bound requires orthogonal Pauli paths (holds for
random/locally-scrambling circuits). For fixed correlated angles (like P3),
the estimate is a heuristic but should still be informative.
"""

import numpy as np

# Pauli labels (matching numpy_backend.py)
I, X, Y, Z = 0, 1, 2, 3

# Gate types that cause branching (rotation gates)
_ROTATION_GATES = {"rz", "rx", "ry"}


def _sample_one_path(gate_data_reversed, n, target_qubit, rng):
    """
    Sample one Pauli path backward through the circuit.

    Starting from Z_i, propagate backward gate-by-gate. Clifford gates
    apply deterministic 1-to-1 conjugation. Rotation gates branch: we
    sample one branch with probability proportional to the squared
    coefficient (cos²θ or sin²θ).

    Parameters
    ----------
    gate_data_reversed : list of (gate_name, qubit_indices, params)
        Gate list in reversed order (output → input).
    n : int
        Number of qubits.
    target_qubit : int
        Target qubit for Z observable.
    rng : numpy.random.Generator
        Random number generator for reproducibility.

    Returns
    -------
    (max_weight_seen, d_gamma)
        max_weight_seen: maximum Pauli weight encountered along the path
        d_gamma: Tr[s_0 · |0⟩⟨0|^⊗n] — 1 if s_0 ∈ {I,Z}^n, else 0
    """
    # Start with Z on target qubit
    pauli = [I] * n
    pauli[target_qubit] = Z

    max_weight = 1  # Z_i has weight 1

    for gate_name, qubits, params in gate_data_reversed:
        if gate_name == "rz":
            q = qubits[0]
            p = pauli[q]
            if p == I or p == Z:
                pass  # commutes, no change
            elif p == X or p == Y:
                theta = params[0]
                cos2 = np.cos(theta) ** 2
                # X → cos(θ)X + sin(θ)Y  or  Y → cos(θ)Y − sin(θ)X
                # Sample: keep same with prob cos², flip X↔Y with prob sin²
                if rng.random() >= cos2:
                    pauli[q] = Y if p == X else X

        elif gate_name == "rx":
            q = qubits[0]
            p = pauli[q]
            if p == I or p == X:
                pass  # commutes
            elif p == Z or p == Y:
                theta = params[0]
                cos2 = np.cos(theta) ** 2
                # Z → cos(θ)Z − sin(θ)Y  or  Y → cos(θ)Y + sin(θ)Z
                if rng.random() >= cos2:
                    pauli[q] = Y if p == Z else Z

        elif gate_name == "ry":
            q = qubits[0]
            p = pauli[q]
            if p == I or p == Y:
                pass  # commutes
            elif p == X or p == Z:
                theta = params[0]
                cos2 = np.cos(theta) ** 2
                # X → cos(θ)X + sin(θ)Z  or  Z → cos(θ)Z − sin(θ)X
                if rng.random() >= cos2:
                    pauli[q] = Z if p == X else X

        elif gate_name == "cz":
            # CZ conjugation (Clifford, deterministic)
            q0, q1 = qubits
            p0, p1 = pauli[q0], pauli[q1]
            # X_q ⊗ I → X_q ⊗ Z, I ⊗ X → Z ⊗ X (anti-commuting picks up Z)
            if p0 in (X, Y):
                # p0 anti-commutes with Z on q0 → toggle Z on q1
                pauli[q1] ^= Z  # I↔Z or X↔Y
            if p1 in (X, Y):
                pauli[q0] ^= Z

        elif gate_name in ("cx", "cnot"):
            # CNOT conjugation (Clifford, deterministic)
            ctrl, tgt = qubits
            pc, pt = pauli[ctrl], pauli[tgt]
            # X_ctrl → X_ctrl ⊗ X_tgt
            # Z_tgt → Z_ctrl ⊗ Z_tgt
            if pc in (X, Y):
                pauli[tgt] ^= X  # toggle X on target
            if pt in (Z, Y):
                pauli[ctrl] ^= Z  # toggle Z on control

        elif gate_name == "swap":
            q0, q1 = qubits
            pauli[q0], pauli[q1] = pauli[q1], pauli[q0]

        elif gate_name == "h":
            q = qubits[0]
            p = pauli[q]
            if p == X:
                pauli[q] = Z
            elif p == Z:
                pauli[q] = X
            elif p == Y:
                pass  # Y → -Y (sign only, doesn't affect weight)

        elif gate_name == "s":
            q = qubits[0]
            p = pauli[q]
            if p == X:
                pauli[q] = Y
            elif p == Y:
                pauli[q] = X

        elif gate_name == "x":
            pass  # X gate: Y → -Y, Z → -Z (sign only)

        elif gate_name == "rzz":
            q0, q1 = qubits
            theta = params[0]
            p0, p1 = pauli[q0], pauli[q1]
            # RZZ commutes with ZZ, II, ZI, IZ
            # Non-commuting: sample branch
            nc0 = p0 in (X, Y)
            nc1 = p1 in (X, Y)
            if nc0 and nc1:
                # Both anti-commute: e.g. XX → cos²: XX, sin²: YY
                cos2 = np.cos(theta) ** 2
                if rng.random() >= cos2:
                    # Flip both: X↔Y
                    pauli[q0] = Y if p0 == X else X
                    pauli[q1] = Y if p1 == X else X
            elif nc0:
                cos2 = np.cos(theta) ** 2
                if rng.random() >= cos2:
                    pauli[q0] = Y if p0 == X else X
            elif nc1:
                cos2 = np.cos(theta) ** 2
                if rng.random() >= cos2:
                    pauli[q1] = Y if p1 == X else X

        # Track maximum weight along the path
        w = sum(1 for pi in pauli if pi != I)
        if w > max_weight:
            max_weight = w

    # d_gamma = Tr[s_0 · |0⟩⟨0|^⊗n]
    # = 1 if s_0 ∈ {I,Z}^n (all components are I or Z), else 0
    d_gamma = 1.0 if all(p == I or p == Z for p in pauli) else 0.0

    return max_weight, d_gamma


def estimate_truncation_mse(gate_data, n, target_qubit, max_weight, n_samples=1000, seed=None):
    """
    Monte Carlo estimate of MSE for weight truncation at max_weight.

    For each sampled path, if the path exceeded the weight cutoff k at any
    point AND reaches a contributing initial Pauli (all I/Z), it contributes
    d_gamma² = 1 to the MSE. Otherwise it contributes 0.

    Parameters
    ----------
    gate_data : list of (gate_name, qubit_indices, params)
        Gate list from _extract_gate_data().
    n : int
        Number of qubits.
    target_qubit : int
        Target qubit for Z observable.
    max_weight : int
        Weight cutoff k.
    n_samples : int
        Number of Monte Carlo samples.
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    dict with keys:
        mse: float — estimated MSE
        std_error: float — standard error of the estimate
        n_contributing: int — paths that contributed to MSE (exceeded k AND had d_gamma=1)
        n_exceeding_k: int — paths that exceeded weight k at any point
        n_nonzero_dgamma: int — paths that reached an all-{I,Z} initial state
    """
    rng = np.random.default_rng(seed)
    gate_data_rev = list(reversed(gate_data))

    x_values = []
    n_exceeding = 0
    n_nonzero = 0
    n_contributing = 0

    for _ in range(n_samples):
        max_w, d_gamma = _sample_one_path(gate_data_rev, n, target_qubit, rng)

        exceeded_k = max_w > max_weight
        if exceeded_k:
            n_exceeding += 1

        if d_gamma > 0:
            n_nonzero += 1

        # MSE contribution: d_gamma² if path exited S_k, else 0
        if exceeded_k:
            x = d_gamma * d_gamma  # 0 or 1
            if x > 0:
                n_contributing += 1
        else:
            x = 0.0

        x_values.append(x)

    x_arr = np.array(x_values)
    mse = float(np.mean(x_arr))
    std_error = float(np.std(x_arr, ddof=1) / np.sqrt(n_samples)) if n_samples > 1 else 0.0

    return {
        "mse": mse,
        "std_error": std_error,
        "n_contributing": n_contributing,
        "n_exceeding_k": n_exceeding,
        "n_nonzero_dgamma": n_nonzero,
    }


def error_certificate_sweep(gate_data, n, target_qubit, weight_range, n_samples=1000, seed=None):
    """
    Compute error certificates for a range of weight cutoffs.

    Parameters
    ----------
    gate_data : list of (gate_name, qubit_indices, params)
    n : int
    target_qubit : int
    weight_range : list[int]
        Weight cutoffs to test.
    n_samples : int
        Samples per (qubit, k) pair.
    seed : int, optional
        Base random seed (incremented per weight level for independence).

    Returns
    -------
    list of dict
        Each dict contains: max_weight, mse, std_error, n_contributing,
        n_exceeding_k, n_nonzero_dgamma, theoretical_bound.
    """
    results = []
    for k in weight_range:
        s = seed + k if seed is not None else None
        est = estimate_truncation_mse(gate_data, n, target_qubit, k, n_samples, seed=s)
        est["max_weight"] = k
        est["theoretical_bound"] = (2 / 3) ** (k + 1)
        results.append(est)
    return results
