"""
Rust-accelerated PPS backend using the pauli-prop package.

This is the primary (fast) backend. It requires ``pip install pauli-prop``.

Pipeline:
1. Transpile circuit to {rz, rx, cz} (cached per circuit id)
2. Separate Cliffords via evolve_through_cliffords (cached)
3. Evolve Z_i through Clifford per qubit
4. Propagate through rotation gates (Rust-accelerated)
5. Sum IZ-only Pauli string coefficients → <Z_i>
"""

import time

from pps.backends.base import PPSBackend, PPSResult


class PauliPropBackend(PPSBackend):
    """Rust-accelerated Pauli propagation backend."""

    def __init__(self):
        self._circuit_cache = {}

    @property
    def name(self) -> str:
        return "pauli_prop"

    def is_available(self) -> bool:
        try:
            import pauli_prop  # noqa: F401

            return True
        except ImportError:
            return False

    def _get_prepared(self, qc):
        """
        Get transpiled + Clifford-separated circuit, cached by circuit id.

        Returns (clifford, rotation_circuit, transpiled_circuit).
        """
        key = id(qc)
        if key not in self._circuit_cache:
            from pps.circuit_prep import separate_cliffords, transpile_for_pps

            transpiled = transpile_for_pps(qc)
            clifford, rot_circuit = separate_cliffords(transpiled)
            self._circuit_cache[key] = (clifford, rot_circuit, transpiled)
        return self._circuit_cache[key]

    def compute_z_expectation(
        self, qc, qubit_idx, delta=1e-3, max_terms=1_000_000, truncation_mode="absolute"
    ):
        """Compute <Z_i> using pauli-prop Rust engine."""
        try:
            from pauli_prop import (
                circuit_to_rotation_gates,
                propagate_through_rotation_gates,
            )
        except ImportError:
            return PPSResult(
                qubit=qubit_idx,
                status="error",
                error="pauli-prop not installed",
                backend_name=self.name,
            )

        t0 = time.perf_counter()

        try:
            actual_mode = truncation_mode
            if truncation_mode == "relative":
                import warnings

                warnings.warn(
                    "PauliPropBackend does not support relative truncation. "
                    f"Falling back to absolute truncation with delta={delta}.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                actual_mode = "absolute"

            from pps.circuit_prep import (
                evolve_observable_through_clifford,
                make_z_observable,
            )

            clifford, rot_circuit, transpiled = self._get_prepared(qc)
            nq = qc.num_qubits

            # Create Z_i and evolve through Clifford
            z_obs = make_z_observable(nq, qubit_idx)
            evolved_obs = evolve_observable_through_clifford(z_obs, clifford)

            # Convert rotation circuit to RotationGates and propagate
            rot_gates = circuit_to_rotation_gates(rot_circuit)
            result_op, surviving_weight = propagate_through_rotation_gates(
                operator=evolved_obs,
                rot_gates=rot_gates,
                max_terms=max_terms,
                atol=delta,
                frame="h",
            )

            # Evaluate <0|O|0>: sum coefficients of IZ-only strings
            z_exp = 0.0
            num_terms = len(result_op)
            for label, coeff in result_op.label_iter():
                if "X" not in label and "Y" not in label:
                    z_exp += coeff.real

            elapsed = time.perf_counter() - t0

            return PPSResult(
                qubit=qubit_idx,
                status="success",
                z_expectation=z_exp,
                predicted_bit="0" if z_exp > 0 else "1",
                num_terms_final=num_terms,
                max_num_terms=max_terms,
                surviving_weight=surviving_weight,
                elapsed=elapsed,
                delta=delta,
                truncation_mode=actual_mode,
                max_terms=max_terms,
                backend_name=self.name,
            )

        except Exception as e:
            elapsed = time.perf_counter() - t0
            return PPSResult(
                qubit=qubit_idx,
                status="error",
                error=str(e),
                elapsed=elapsed,
                backend_name=self.name,
            )

    def clear_cache(self):
        """Clear the circuit preparation cache."""
        self._circuit_cache.clear()
