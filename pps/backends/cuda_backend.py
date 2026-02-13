"""
CUDA-accelerated PPS backend using cuPauliProp (cuquantum.pauliprop.experimental).

Uses NVIDIA's GPU-accelerated Pauli propagation library for Heisenberg-picture
backward evolution. Handles u3 gates directly via Rz-Ry-Rz decomposition —
no Qiskit transpilation needed.

Requires: cuquantum (with pauliprop.experimental), cupy, CUDA GPU.
"""

import math
import time

from pps.backends.base import PPSBackend, PPSResult


class CudaBackend(PPSBackend):
    """GPU-accelerated Pauli propagation backend using cuPauliProp."""

    def __init__(self):
        self._handle = None
        self._gate_cache = {}

    @property
    def name(self) -> str:
        return "cuda"

    def is_available(self) -> bool:
        try:
            import cupy  # noqa: F401
            from cuquantum.pauliprop.experimental import LibraryHandle  # noqa: F401

            # Check that a GPU is actually present
            cupy.cuda.Device(0).compute_capability
            return True
        except Exception:
            return False

    def _ensure_handle(self):
        """Lazy-create cuquantum Handle (expensive GPU context setup)."""
        if self._handle is None:
            from cuquantum.pauliprop.experimental import LibraryHandle

            self._handle = LibraryHandle()
        return self._handle

    def _build_gate_list(self, qc):
        """
        Convert Qiskit circuit to list of (gate_type, params, qubits) dicts.

        Caches by circuit id for repeated calls on the same circuit.
        Handles: cz, cx, h, s, sdg, x, y, z, swap, iswap, rz, rx, ry, rzz, u3.
        u3(theta, phi, lam) is decomposed to [Rz(lam), Ry(theta), Rz(phi)].
        """
        key = id(qc)
        if key in self._gate_cache:
            return self._gate_cache[key]

        gates = []
        for inst in qc.data:
            name = inst.operation.name.lower()
            qubits = tuple(qc.find_bit(q).index for q in inst.qubits)
            params = [float(p) for p in inst.operation.params]

            if name in ("barrier", "id", "measure"):
                continue

            gates.append(
                {
                    "name": name,
                    "qubits": qubits,
                    "params": params,
                }
            )

        self._gate_cache[key] = gates
        return gates

    def _make_z_expansion(self, nq, qubit_idx):
        """
        Create PauliExpansion for Z_i using bit-packed xz_bits.

        Z is encoded with z-bit set, x-bit clear in the uint64 array.
        """
        import cupy as cp
        from cuquantum.pauliprop.experimental import PauliExpansion

        handle = self._ensure_handle()

        n_words = (nq + 63) // 64
        xz_bits = cp.zeros((1, 2 * n_words), dtype=cp.uint64)
        z_offset = n_words  # z portion starts after x portion
        word_idx = qubit_idx // 64
        bit_idx = qubit_idx % 64
        xz_bits[0, z_offset + word_idx] = cp.uint64(1 << bit_idx)

        coeffs = cp.ones(1, dtype=cp.complex128)

        expansion = PauliExpansion(
            handle,
            nq,
            num_terms=1,
            xz_bits=xz_bits,
            coeffs=coeffs,
            sort_order="little_endian_bitwise",
        )
        return expansion

    def _make_zz_expansion(self, nq, qubit_idx1, qubit_idx2):
        """
        Create PauliExpansion for Z_i Z_j using bit-packed xz_bits.

        Sets z-bits on both qubits (x-bits clear) to represent ZZ.
        """
        import cupy as cp
        from cuquantum.pauliprop.experimental import PauliExpansion

        handle = self._ensure_handle()

        n_words = (nq + 63) // 64
        xz_bits = cp.zeros((1, 2 * n_words), dtype=cp.uint64)
        z_offset = n_words  # z portion starts after x portion
        for qi in [qubit_idx1, qubit_idx2]:
            word_idx = qi // 64
            bit_idx = qi % 64
            xz_bits[0, z_offset + word_idx] |= cp.uint64(1 << bit_idx)

        coeffs = cp.ones(1, dtype=cp.complex128)

        expansion = PauliExpansion(
            handle,
            nq,
            num_terms=1,
            xz_bits=xz_bits,
            coeffs=coeffs,
            sort_order="little_endian_bitwise",
        )
        return expansion

    def compute_z_expectation(
        self, qc, qubit_idx, delta=1e-3, max_terms=1_000_000, truncation_mode="absolute"
    ):
        """
        Compute <Z_i> using cuPauliProp GPU-accelerated backward propagation.

        Parameters
        ----------
        qc : QuantumCircuit
            The quantum circuit.
        qubit_idx : int
            Qubit index to measure.
        delta : float
            Truncation threshold for Pauli coefficients.
        max_terms : int
            Maximum number of Pauli terms to retain.
        truncation_mode : str
            "absolute" or "relative" (HQAP-style δ·‖O‖₁).

        Returns
        -------
        PPSResult
        """
        t0 = time.perf_counter()

        try:
            from cuquantum.pauliprop.experimental import (
                CliffordGate,
                PauliRotationGate,
                Truncation,
            )

            gates = self._build_gate_list(qc)
            nq = qc.num_qubits
            expansion = self._make_z_expansion(nq, qubit_idx)

            max_num_terms = 1

            # Backward propagation through adjoint circuit
            for gate_idx in range(len(gates) - 1, -1, -1):
                gate = gates[gate_idx]
                name = gate["name"]
                qubits = gate["qubits"]
                params = gate["params"]

                if name == "cz":
                    pp_gate = CliffordGate("CZ", qubit_indices=qubits)
                elif name in ("cx", "cnot"):
                    # cuquantum CX(a,b) = target=a, control=b
                    # Qiskit CX(a,b) = control=a, target=b → reverse
                    pp_gate = CliffordGate("CX", qubit_indices=qubits[::-1])
                elif name == "h":
                    pp_gate = CliffordGate("H", qubit_indices=qubits)
                elif name == "s":
                    pp_gate = CliffordGate("S", qubit_indices=qubits)
                elif name == "sdg":
                    # Sdg = Rz(-π/2); not in CliffordGate.SUPPORTED_GATES
                    pp_gate = PauliRotationGate(
                        angle=-math.pi / 2,
                        pauli_string="Z",
                        qubit_indices=qubits,
                    )
                elif name == "x":
                    pp_gate = CliffordGate("X", qubit_indices=qubits)
                elif name == "y":
                    pp_gate = CliffordGate("Y", qubit_indices=qubits)
                elif name == "z":
                    pp_gate = CliffordGate("Z", qubit_indices=qubits)
                elif name == "swap":
                    pp_gate = CliffordGate("SWAP", qubit_indices=qubits)
                elif name == "iswap":
                    pp_gate = CliffordGate("iSWAP", qubit_indices=qubits)
                elif name == "rz":
                    pp_gate = PauliRotationGate(
                        angle=params[0],
                        pauli_string="Z",
                        qubit_indices=qubits,
                    )
                elif name == "rx":
                    pp_gate = PauliRotationGate(
                        angle=params[0],
                        pauli_string="X",
                        qubit_indices=qubits,
                    )
                elif name == "ry":
                    pp_gate = PauliRotationGate(
                        angle=params[0],
                        pauli_string="Y",
                        qubit_indices=qubits,
                    )
                elif name == "rzz":
                    pp_gate = PauliRotationGate(
                        angle=params[0],
                        pauli_string="ZZ",
                        qubit_indices=qubits,
                    )
                elif name in ("u3", "u"):
                    # U3(theta, phi, lam) = Rz(phi) Ry(theta) Rz(lam)
                    # Apply in reverse order for backward propagation
                    theta, phi, lam = params[0], params[1], params[2]
                    g1 = PauliRotationGate(
                        angle=lam,
                        pauli_string="Z",
                        qubit_indices=qubits,
                    )
                    g2 = PauliRotationGate(
                        angle=theta,
                        pauli_string="Y",
                        qubit_indices=qubits,
                    )
                    g3 = PauliRotationGate(
                        angle=phi,
                        pauli_string="Z",
                        qubit_indices=qubits,
                    )
                    expansion = expansion.apply_gate(g3, adjoint=True)
                    expansion = expansion.apply_gate(g2, adjoint=True)
                    expansion = expansion.apply_gate(g1, adjoint=True)
                    max_num_terms = max(max_num_terms, expansion.num_terms)
                    # Truncate after u3 decomposition
                    if expansion.num_terms > 1 and delta > 0:
                        if truncation_mode == "relative":
                            import cupy as cp

                            l1_norm = float(cp.sum(cp.abs(expansion.coeffs)))
                            effective_cutoff = delta * l1_norm
                        else:
                            effective_cutoff = delta
                        expansion = expansion.truncate(
                            truncation=Truncation(pauli_coeff_cutoff=effective_cutoff)
                        )
                    if expansion.num_terms == 0:
                        break
                    if max_terms and expansion.num_terms > max_terms:
                        break
                    continue
                else:
                    continue  # Skip unsupported gates silently

                expansion = expansion.apply_gate(pp_gate, adjoint=True)
                max_num_terms = max(max_num_terms, expansion.num_terms)

                # Truncate after non-Clifford gates cause branching
                if expansion.num_terms > 1 and delta > 0:
                    if truncation_mode == "relative":
                        import cupy as cp

                        l1_norm = float(cp.sum(cp.abs(expansion.coeffs)))
                        effective_cutoff = delta * l1_norm
                    else:
                        effective_cutoff = delta
                    expansion = expansion.truncate(
                        truncation=Truncation(pauli_coeff_cutoff=effective_cutoff)
                    )

                if expansion.num_terms == 0:
                    break
                if max_terms and expansion.num_terms > max_terms:
                    break

            # Compute <0^n|O|0^n>
            z_exp = expansion.trace_with_zero_state()
            if hasattr(z_exp, "item"):
                z_exp = z_exp.item()
            if isinstance(z_exp, complex):
                z_exp = z_exp.real

            elapsed = time.perf_counter() - t0

            return PPSResult(
                qubit=qubit_idx,
                status="success",
                z_expectation=float(z_exp),
                predicted_bit="0" if z_exp > 0 else "1",
                num_terms_final=int(expansion.num_terms),
                max_num_terms=int(max_num_terms),
                elapsed=elapsed,
                delta=delta,
                truncation_mode=truncation_mode,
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

    def compute_zz_expectation(
        self,
        qc,
        qubit_idx1,
        qubit_idx2,
        delta=1e-3,
        max_terms=1_000_000,
        truncation_mode="absolute",
    ):
        """
        Compute <Z_i Z_j> using cuPauliProp GPU-accelerated backward propagation.

        Parameters
        ----------
        qc : QuantumCircuit
            The quantum circuit.
        qubit_idx1 : int
            First qubit index.
        qubit_idx2 : int
            Second qubit index.
        delta : float
            Truncation threshold for Pauli coefficients.
        max_terms : int
            Maximum number of Pauli terms to retain.
        truncation_mode : str
            "absolute" or "relative".

        Returns
        -------
        PPSResult
            Result with z_expectation = <Z_i Z_j>.
        """
        t0 = time.perf_counter()

        try:
            from cuquantum.pauliprop.experimental import (
                CliffordGate,
                PauliRotationGate,
                Truncation,
            )

            gates = self._build_gate_list(qc)
            nq = qc.num_qubits
            expansion = self._make_zz_expansion(nq, qubit_idx1, qubit_idx2)

            max_num_terms = 1

            for gate_idx in range(len(gates) - 1, -1, -1):
                gate = gates[gate_idx]
                name = gate["name"]
                qubits = gate["qubits"]
                params = gate["params"]

                if name == "cz":
                    pp_gate = CliffordGate("CZ", qubit_indices=qubits)
                elif name in ("cx", "cnot"):
                    pp_gate = CliffordGate("CX", qubit_indices=qubits[::-1])
                elif name == "h":
                    pp_gate = CliffordGate("H", qubit_indices=qubits)
                elif name == "s":
                    pp_gate = CliffordGate("S", qubit_indices=qubits)
                elif name == "sdg":
                    pp_gate = PauliRotationGate(
                        angle=-math.pi / 2,
                        pauli_string="Z",
                        qubit_indices=qubits,
                    )
                elif name == "x":
                    pp_gate = CliffordGate("X", qubit_indices=qubits)
                elif name == "y":
                    pp_gate = CliffordGate("Y", qubit_indices=qubits)
                elif name == "z":
                    pp_gate = CliffordGate("Z", qubit_indices=qubits)
                elif name == "swap":
                    pp_gate = CliffordGate("SWAP", qubit_indices=qubits)
                elif name == "iswap":
                    pp_gate = CliffordGate("iSWAP", qubit_indices=qubits)
                elif name == "rz":
                    pp_gate = PauliRotationGate(
                        angle=params[0],
                        pauli_string="Z",
                        qubit_indices=qubits,
                    )
                elif name == "rx":
                    pp_gate = PauliRotationGate(
                        angle=params[0],
                        pauli_string="X",
                        qubit_indices=qubits,
                    )
                elif name == "ry":
                    pp_gate = PauliRotationGate(
                        angle=params[0],
                        pauli_string="Y",
                        qubit_indices=qubits,
                    )
                elif name == "rzz":
                    pp_gate = PauliRotationGate(
                        angle=params[0],
                        pauli_string="ZZ",
                        qubit_indices=qubits,
                    )
                elif name in ("u3", "u"):
                    theta, phi, lam = params[0], params[1], params[2]
                    g1 = PauliRotationGate(
                        angle=lam,
                        pauli_string="Z",
                        qubit_indices=qubits,
                    )
                    g2 = PauliRotationGate(
                        angle=theta,
                        pauli_string="Y",
                        qubit_indices=qubits,
                    )
                    g3 = PauliRotationGate(
                        angle=phi,
                        pauli_string="Z",
                        qubit_indices=qubits,
                    )
                    expansion = expansion.apply_gate(g3, adjoint=True)
                    expansion = expansion.apply_gate(g2, adjoint=True)
                    expansion = expansion.apply_gate(g1, adjoint=True)
                    max_num_terms = max(max_num_terms, expansion.num_terms)
                    if expansion.num_terms > 1 and delta > 0:
                        if truncation_mode == "relative":
                            import cupy as cp

                            l1_norm = float(cp.sum(cp.abs(expansion.coeffs)))
                            effective_cutoff = delta * l1_norm
                        else:
                            effective_cutoff = delta
                        expansion = expansion.truncate(
                            truncation=Truncation(pauli_coeff_cutoff=effective_cutoff)
                        )
                    if expansion.num_terms == 0:
                        break
                    if max_terms and expansion.num_terms > max_terms:
                        break
                    continue
                else:
                    continue

                expansion = expansion.apply_gate(pp_gate, adjoint=True)
                max_num_terms = max(max_num_terms, expansion.num_terms)

                if expansion.num_terms > 1 and delta > 0:
                    if truncation_mode == "relative":
                        import cupy as cp

                        l1_norm = float(cp.sum(cp.abs(expansion.coeffs)))
                        effective_cutoff = delta * l1_norm
                    else:
                        effective_cutoff = delta
                    expansion = expansion.truncate(
                        truncation=Truncation(pauli_coeff_cutoff=effective_cutoff)
                    )

                if expansion.num_terms == 0:
                    break
                if max_terms and expansion.num_terms > max_terms:
                    break

            zz_exp = expansion.trace_with_zero_state()
            if hasattr(zz_exp, "item"):
                zz_exp = zz_exp.item()
            if isinstance(zz_exp, complex):
                zz_exp = zz_exp.real

            elapsed = time.perf_counter() - t0

            return PPSResult(
                qubit=qubit_idx1,
                status="success",
                z_expectation=float(zz_exp),
                predicted_bit="",
                num_terms_final=int(expansion.num_terms),
                max_num_terms=int(max_num_terms),
                elapsed=elapsed,
                delta=delta,
                truncation_mode=truncation_mode,
                max_terms=max_terms,
                backend_name=self.name,
                metadata={"qubit2": qubit_idx2, "observable": "ZZ"},
            )

        except Exception as e:
            elapsed = time.perf_counter() - t0
            return PPSResult(
                qubit=qubit_idx1,
                status="error",
                error=str(e),
                elapsed=elapsed,
                backend_name=self.name,
                metadata={"qubit2": qubit_idx2, "observable": "ZZ"},
            )

    def clear_cache(self):
        """Clear the gate list cache."""
        self._gate_cache.clear()
