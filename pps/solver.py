"""
High-level PPS solver API.

Provides a unified interface for solving quantum circuits using
Pauli-path simulation with optional convergence testing and
cross-backend validation.
"""

import time
from dataclasses import dataclass
from typing import Optional

from pps.circuit_prep import load_circuit, parse_qubit_range
from pps.constants import GROUND_TRUTH


@dataclass
class SolverResult:
    """Complete result of solving a circuit with PPS."""

    circuit_name: str
    bitstring: str
    resolved_count: int
    total_qubits: int
    qubit_results: list  # list of PPSResult
    total_elapsed: float
    backend_name: str
    hamming_distance: Optional[int] = None
    accuracy: Optional[float] = None
    convergence: Optional[dict] = None
    cross_validation: Optional[dict] = None

    def to_dict(self):
        d = {
            "circuit": self.circuit_name,
            "method": f"PPS ({self.backend_name})",
            "bitstring": self.bitstring,
            "resolved_count": self.resolved_count,
            "total_qubits": self.total_qubits,
            "total_elapsed": self.total_elapsed,
            "backend": self.backend_name,
            "qubit_results": [r.to_dict() for r in self.qubit_results],
        }
        if self.hamming_distance is not None:
            d["hamming_distance"] = self.hamming_distance
            d["accuracy"] = self.accuracy
        if self.convergence:
            d["convergence"] = self.convergence
        if self.cross_validation:
            d["cross_validation"] = self.cross_validation
        return d


class PPSSolver:
    """
    High-level Pauli-path propagation solver.

    Parameters
    ----------
    backend : str
        Backend name: "auto", "pauli_prop", or "numpy".
    convergence : bool
        Whether to run convergence testing.
    cross_validate : bool
        Whether to cross-validate against a second backend.
    """

    def __init__(
        self, backend="auto", convergence=False, cross_validate=False, truncation_mode="absolute"
    ):
        from pps.backends import get_backend

        self._backend = get_backend(backend)
        self._convergence = convergence
        self._cross_validate = cross_validate
        self._truncation_mode = truncation_mode

    @property
    def backend(self):
        return self._backend

    def solve(
        self,
        circuit_name,
        delta=1e-3,
        qubits="all",
        max_terms=1_000_000,
        verify=False,
        truncation_mode=None,
    ):
        """
        Solve a circuit: compute <Z_i> for all specified qubits.

        Parameters
        ----------
        circuit_name : str
            Circuit name (P4, P5) or QASM file path.
        delta : float
            Truncation threshold.
        qubits : str
            Qubit specification: "all", "0-9", "0,5,10", etc.
        max_terms : int
            Maximum Pauli terms per computation.
        verify : bool
            Compare against ground truth if available.
        truncation_mode : str, optional
            "absolute" or "relative". Overrides instance default if set.

        Returns
        -------
        SolverResult
        """
        effective_mode = truncation_mode or self._truncation_mode
        t0 = time.perf_counter()

        qc = load_circuit(circuit_name)
        nq = qc.num_qubits
        qubit_list = parse_qubit_range(qubits, nq)

        qubit_results = []
        bitstring = ["?"] * nq

        for qi in qubit_list:
            result = self._backend.compute_z_expectation(
                qc,
                qi,
                delta,
                max_terms,
                truncation_mode=effective_mode,
            )
            qubit_results.append(result)
            if result.status == "success":
                bitstring[qi] = result.predicted_bit

        bs = "".join(bitstring)
        resolved = sum(1 for b in bitstring if b != "?")
        total_elapsed = time.perf_counter() - t0

        # Verification
        hd = None
        acc = None
        if verify and circuit_name in GROUND_TRUTH:
            gt = GROUND_TRUTH[circuit_name]
            correct = 0
            total_compared = 0
            for qi in qubit_list:
                if bitstring[qi] != "?" and qi < len(gt):
                    total_compared += 1
                    if bitstring[qi] == gt[qi]:
                        correct += 1
            if total_compared > 0:
                hd = total_compared - correct
                acc = correct / total_compared

        # Convergence testing
        conv_data = None
        if self._convergence:
            from pps.convergence import check_convergence_batch

            conv_results = check_convergence_batch(
                self._backend,
                qc,
                qubit_list,
                max_terms=max_terms,
                truncation_mode=effective_mode,
            )
            conv_data = {q: cr.to_dict() for q, cr in conv_results.items()}

        # Cross-validation
        xval_data = None
        if self._cross_validate:
            from pps.backends import detect_backends
            from pps.cross_validation import cross_validate, cross_validate_report

            backends_dict = detect_backends()
            if len(backends_dict) >= 2:
                all_backends = list(backends_dict.values())
                xval_results = cross_validate(
                    all_backends,
                    qc,
                    qubit_list,
                    delta,
                    max_terms,
                    truncation_mode=effective_mode,
                )
                gt_str = GROUND_TRUTH.get(circuit_name)
                xval_data = cross_validate_report(xval_results, gt_str)
                xval_data["per_qubit"] = [r.to_dict() for r in xval_results]

        return SolverResult(
            circuit_name=circuit_name,
            bitstring=bs,
            resolved_count=resolved,
            total_qubits=nq,
            qubit_results=qubit_results,
            total_elapsed=total_elapsed,
            backend_name=self._backend.name,
            hamming_distance=hd,
            accuracy=acc,
            convergence=conv_data,
            cross_validation=xval_data,
        )

    def solve_with_convergence(
        self, circuit_name, qubits="all", deltas=None, max_terms=1_000_000, truncation_mode=None
    ):
        """
        Solve using convergence testing across multiple deltas.

        Parameters
        ----------
        circuit_name : str
            Circuit name or path.
        qubits : str
            Qubit specification.
        deltas : list[float], optional
            Delta schedule.
        max_terms : int
            Maximum Pauli terms.
        truncation_mode : str, optional
            "absolute" or "relative". Overrides instance default if set.

        Returns
        -------
        SolverResult
        """
        from pps.convergence import check_convergence_batch

        effective_mode = truncation_mode or self._truncation_mode
        t0 = time.perf_counter()

        qc = load_circuit(circuit_name)
        nq = qc.num_qubits
        qubit_list = parse_qubit_range(qubits, nq)

        conv_results = check_convergence_batch(
            self._backend,
            qc,
            qubit_list,
            deltas=deltas,
            max_terms=max_terms,
            truncation_mode=effective_mode,
        )

        # Build bitstring from converged results
        bitstring = ["?"] * nq
        qubit_results = []
        for q, cr in conv_results.items():
            if cr.converged:
                bitstring[q] = cr.predicted_bit
            # Create a summary PPSResult for the final delta
            from pps.backends.base import PPSResult

            final_z = cr.z_values[-1] if cr.z_values else None
            qubit_results.append(
                PPSResult(
                    qubit=q,
                    status="converged" if cr.converged else "not_converged",
                    z_expectation=final_z if final_z is not None else 0.0,
                    predicted_bit=cr.predicted_bit,
                    backend_name=self._backend.name,
                )
            )

        bs = "".join(bitstring)
        resolved = sum(1 for b in bitstring if b != "?")
        total_elapsed = time.perf_counter() - t0

        conv_data = {q: cr.to_dict() for q, cr in conv_results.items()}

        return SolverResult(
            circuit_name=circuit_name,
            bitstring=bs,
            resolved_count=resolved,
            total_qubits=nq,
            qubit_results=qubit_results,
            total_elapsed=total_elapsed,
            backend_name=self._backend.name,
            convergence=conv_data,
        )
