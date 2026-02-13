"""
Circuit preparation pipeline for PPS.

Handles loading QASM circuits, transpiling u3+cz → rz+rx+cz basis,
Clifford separation, and observable construction.

Critical: All HQAP circuits use u3+cz gates. pauli-prop does NOT support u3.
This module transpiles to {rz, rx, cz} basis before passing to pauli-prop.
"""

from pathlib import Path

from qiskit import QuantumCircuit
from qiskit.compiler import transpile
from qiskit.quantum_info import SparsePauliOp

from pps.constants import CIRCUIT_DIR, CIRCUIT_FILES


def load_circuit(name_or_path):
    """
    Load a quantum circuit by name (e.g. "P4") or file path.

    Parameters
    ----------
    name_or_path : str
        Either a circuit name key (P4, P5) or a path to a QASM file.

    Returns
    -------
    QuantumCircuit
    """
    if name_or_path in CIRCUIT_FILES:
        path = CIRCUIT_DIR / CIRCUIT_FILES[name_or_path]
        if path.exists():
            return QuantumCircuit.from_qasm_file(str(path))

    # Try as direct path
    path = Path(name_or_path)
    if not path.exists():
        raise FileNotFoundError(f"Circuit file not found: {path}")

    return QuantumCircuit.from_qasm_file(str(path))


def transpile_for_pps(qc):
    """
    Transpile a circuit to the {rz, rx, cz} basis supported by pauli-prop.

    This removes u3 gates (unsupported by pauli-prop) and decomposes them
    into rz + rx rotations.

    Parameters
    ----------
    qc : QuantumCircuit
        Input circuit (may contain u3, cz, etc.)

    Returns
    -------
    QuantumCircuit
        Circuit using only {rz, rx, cz} gates.
    """
    return transpile(
        qc,
        basis_gates=["rz", "rx", "cz"],
        optimization_level=1,
    )


def separate_cliffords(qc):
    """
    Separate a transpiled circuit into Clifford + rotation-only parts.

    Uses pauli_prop.evolve_through_cliffords() to absorb all CZ gates
    into a single Clifford object, leaving only Rz/Rx rotations.

    Parameters
    ----------
    qc : QuantumCircuit
        Circuit in {rz, rx, cz} basis.

    Returns
    -------
    (Clifford, QuantumCircuit)
        The Clifford part and the rotation-only circuit.
    """
    from pauli_prop import evolve_through_cliffords

    return evolve_through_cliffords(qc)


def make_z_observable(n, qubit_idx):
    """
    Create a Z_i observable as a SparsePauliOp on n qubits.

    Parameters
    ----------
    n : int
        Total number of qubits.
    qubit_idx : int
        Index of the qubit to measure (0-indexed).

    Returns
    -------
    SparsePauliOp
        Single-qubit Z observable at position qubit_idx.
    """
    pauli_str = ["I"] * n
    pauli_str[n - 1 - qubit_idx] = "Z"  # Qiskit reverse qubit ordering
    return SparsePauliOp("".join(pauli_str))


def make_zz_observable(n, qubit_idx1, qubit_idx2):
    """
    Create a Z_i Z_j observable as a SparsePauliOp on n qubits.

    Parameters
    ----------
    n : int
        Total number of qubits.
    qubit_idx1 : int
        First qubit index (0-indexed).
    qubit_idx2 : int
        Second qubit index (0-indexed).

    Returns
    -------
    SparsePauliOp
        Two-qubit ZZ observable at positions qubit_idx1 and qubit_idx2.
    """
    pauli_str = ["I"] * n
    pauli_str[n - 1 - qubit_idx1] = "Z"  # Qiskit reverse qubit ordering
    pauli_str[n - 1 - qubit_idx2] = "Z"
    return SparsePauliOp("".join(pauli_str))


def evolve_observable_through_clifford(observable, clifford):
    """
    Evolve an observable through a Clifford in the Heisenberg picture.

    Computes C† O C where C is the Clifford.

    Parameters
    ----------
    observable : SparsePauliOp
        The observable to evolve.
    clifford : Clifford
        The Clifford operator.

    Returns
    -------
    SparsePauliOp
        The evolved observable.
    """
    from qiskit.quantum_info import Pauli

    terms = []
    for label, coeff in observable.label_iter():
        p = Pauli(label)
        evolved_p = p.evolve(clifford, frame="h")
        # SparsePauliOp(Pauli) correctly handles the phase
        evolved_op = SparsePauliOp(evolved_p)
        for elabel, ecoeff in evolved_op.label_iter():
            terms.append((elabel, coeff * ecoeff))

    return SparsePauliOp.from_list(terms)


def parse_qubit_range(spec, n):
    """
    Parse a qubit specification string.

    Parameters
    ----------
    spec : str
        One of: "all", "0-9", "0,5,10", or mixed "0-3,7,10-12"
    n : int
        Total number of qubits (for range validation).

    Returns
    -------
    list[int]
        Sorted, deduplicated list of valid qubit indices.
    """
    if spec == "all":
        return list(range(n))
    qubits = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            start, end = part.split("-", 1)
            qubits.extend(range(int(start), int(end) + 1))
        else:
            qubits.append(int(part))
    return sorted(set(q for q in qubits if 0 <= q < n))
