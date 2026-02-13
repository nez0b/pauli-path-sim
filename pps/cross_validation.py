"""
Cross-backend validation for PPS.

Compares results from multiple backends to verify correctness.
"""

from dataclasses import dataclass


@dataclass
class CrossValidationResult:
    """Result of cross-validation for a single qubit."""

    qubit: int
    backend_results: dict  # backend_name → PPSResult
    signs_agree: bool
    predicted_bit: str = "?"

    def to_dict(self):
        return {
            "qubit": self.qubit,
            "backend_results": {name: r.to_dict() for name, r in self.backend_results.items()},
            "signs_agree": self.signs_agree,
            "predicted_bit": self.predicted_bit,
        }


def cross_validate(
    backends, qc, qubits, delta=1e-3, max_terms=1_000_000, truncation_mode="absolute"
):
    """
    Cross-validate PPS results across multiple backends.

    Parameters
    ----------
    backends : list[PPSBackend]
        Backends to compare.
    qc : QuantumCircuit
        Quantum circuit.
    qubits : list[int]
        Qubit indices to validate.
    delta : float
        Truncation threshold.
    max_terms : int
        Maximum Pauli terms.
    truncation_mode : str
        "absolute" or "relative".

    Returns
    -------
    list[CrossValidationResult]
    """
    results = []

    for q in qubits:
        backend_results = {}
        for backend in backends:
            r = backend.compute_z_expectation(
                qc,
                q,
                delta,
                max_terms,
                truncation_mode=truncation_mode,
            )
            backend_results[backend.name] = r

        # Check sign agreement
        signs = []
        for name, r in backend_results.items():
            if r.status == "success":
                signs.append(1 if r.z_expectation > 0 else -1)

        agree = len(set(signs)) <= 1 and len(signs) > 0
        predicted = "?"
        if agree and signs:
            predicted = "0" if signs[0] == 1 else "1"

        results.append(
            CrossValidationResult(
                qubit=q,
                backend_results=backend_results,
                signs_agree=agree,
                predicted_bit=predicted,
            )
        )

    return results


def cross_validate_report(results, ground_truth=None):
    """
    Generate a summary report from cross-validation results.

    Parameters
    ----------
    results : list[CrossValidationResult]
    ground_truth : str, optional
        Ground truth bitstring for accuracy comparison.

    Returns
    -------
    dict
        Summary with agreement rate, accuracy, etc.
    """
    total = len(results)
    agreed = sum(1 for r in results if r.signs_agree)

    report = {
        "total_qubits": total,
        "signs_agree": agreed,
        "agreement_rate": agreed / total if total > 0 else 0.0,
    }

    if ground_truth:
        correct = 0
        total_resolved = 0
        for r in results:
            if r.predicted_bit != "?":
                total_resolved += 1
                if r.qubit < len(ground_truth) and r.predicted_bit == ground_truth[r.qubit]:
                    correct += 1
        report["correct"] = correct
        report["total_resolved"] = total_resolved
        report["accuracy"] = correct / total_resolved if total_resolved > 0 else 0.0

    return report
