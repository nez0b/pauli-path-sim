"""
Delta-sequence convergence testing for PPS.

Tests whether <Z_i> converges to a stable sign as delta → 0,
indicating a reliable bit prediction.
"""

from dataclasses import dataclass
from typing import Optional

from pps.constants import DEFAULT_DELTAS


@dataclass
class ConvergenceResult:
    """Result of convergence testing for a single qubit."""

    qubit: int
    z_values: list  # <Z_i> at each delta
    signs: list  # sign(Z_i) at each delta: +1 or -1
    deltas: list  # delta values tested
    converged: bool
    converged_at_delta: Optional[float] = None
    predicted_bit: str = "?"

    def to_dict(self):
        return {
            "qubit": self.qubit,
            "z_values": self.z_values,
            "signs": self.signs,
            "deltas": self.deltas,
            "converged": self.converged,
            "converged_at_delta": self.converged_at_delta,
            "predicted_bit": self.predicted_bit,
        }


def _check_stability(signs, window):
    """
    Check if the last `window` signs are all the same.

    Returns (converged, converged_at_index) or (False, None).
    """
    for i in range(len(signs) - window + 1):
        segment = signs[i : i + window]
        if len(segment) == window and len(set(segment)) == 1 and segment[0] != 0:
            return True, i
    return False, None


def check_convergence(
    backend,
    qc,
    qubit,
    deltas=None,
    stability_window=3,
    max_terms=1_000_000,
    truncation_mode="absolute",
):
    """
    Test convergence of <Z_i> across decreasing delta values.

    Parameters
    ----------
    backend : PPSBackend
        Backend to use for computation.
    qc : QuantumCircuit
        Quantum circuit.
    qubit : int
        Qubit index.
    deltas : list[float], optional
        Delta schedule (default: DEFAULT_DELTAS).
    stability_window : int
        Number of consecutive same-sign results needed for convergence.
    max_terms : int
        Maximum Pauli terms per computation.
    truncation_mode : str
        "absolute" or "relative".

    Returns
    -------
    ConvergenceResult
    """
    if deltas is None:
        deltas = DEFAULT_DELTAS

    z_values = []
    signs = []

    for delta in deltas:
        result = backend.compute_z_expectation(
            qc,
            qubit,
            delta,
            max_terms,
            truncation_mode=truncation_mode,
        )
        if result.status == "success":
            z_values.append(result.z_expectation)
            signs.append(1 if result.z_expectation > 0 else -1)
        else:
            z_values.append(None)
            signs.append(0)

    # Check for stability
    valid_signs = [s for s in signs if s != 0]
    converged, conv_idx = _check_stability(valid_signs, stability_window)
    conv_delta = None
    predicted = "?"

    if converged:
        # Map back to delta index
        valid_count = 0
        for i, s in enumerate(signs):
            if s != 0:
                if valid_count == conv_idx:
                    conv_delta = deltas[i]
                    break
                valid_count += 1
        predicted = "0" if valid_signs[-1] == 1 else "1"

    return ConvergenceResult(
        qubit=qubit,
        z_values=z_values,
        signs=signs,
        deltas=deltas,
        converged=converged,
        converged_at_delta=conv_delta,
        predicted_bit=predicted,
    )


def check_convergence_batch(
    backend,
    qc,
    qubits,
    deltas=None,
    stability_window=3,
    max_terms=1_000_000,
    truncation_mode="absolute",
):
    """
    Test convergence for multiple qubits.

    Returns
    -------
    dict[int, ConvergenceResult]
    """
    if deltas is None:
        deltas = DEFAULT_DELTAS
    return {
        q: check_convergence(
            backend, qc, q, deltas, stability_window, max_terms, truncation_mode=truncation_mode
        )
        for q in qubits
    }
