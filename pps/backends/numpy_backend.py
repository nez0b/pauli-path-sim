"""
Pure NumPy reference backend for PPS.

Implements Pauli-path propagation from scratch using Heisenberg-picture
gate conjugation rules. Designed for independent verification and
future parallelization.

Pauli string representation:
    tuple of ints (p0, p1, ..., pn-1) where 0=I, 1=X, 2=Y, 3=Z

Sparse Pauli sum:
    dict[tuple[int,...], complex] mapping Pauli string → coefficient
"""

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from pps.backends.base import PPSBackend, PPSResult

# Pauli labels
I, X, Y, Z = 0, 1, 2, 3


# ── Gate conjugation rules ───────────────────────────────────────────
#
# Each function takes a PauliSum (dict[tuple, complex]) and returns a
# new PauliSum after Heisenberg-picture conjugation: U† P U.
#
# For Heisenberg evolution backward through the circuit, we apply gates
# in reverse order.


def _apply_rz(pauli_sum, qubit, theta):
    """
    Heisenberg conjugation by Rz(theta) on qubit.

    Rz†(θ) P Rz(θ):
      I → I,  Z → Z  (commutes)
      X → cos(θ)X + sin(θ)Y
      Y → cos(θ)Y − sin(θ)X
    """
    c, s = np.cos(theta), np.sin(theta)
    new_sum = {}
    for pauli, coeff in pauli_sum.items():
        p = pauli[qubit]
        if p == I or p == Z:
            _add(new_sum, pauli, coeff)
        elif p == X:
            _add(new_sum, pauli, coeff * c)
            _add(new_sum, _replace(pauli, qubit, Y), coeff * s)
        elif p == Y:
            _add(new_sum, pauli, coeff * c)
            _add(new_sum, _replace(pauli, qubit, X), -coeff * s)
    return new_sum


def _apply_rx(pauli_sum, qubit, theta):
    """
    Heisenberg conjugation by Rx(theta) on qubit.

    Rx†(θ) P Rx(θ):
      I → I,  X → X  (commutes)
      Z → cos(θ)Z − sin(θ)Y
      Y → cos(θ)Y + sin(θ)Z
    """
    c, s = np.cos(theta), np.sin(theta)
    new_sum = {}
    for pauli, coeff in pauli_sum.items():
        p = pauli[qubit]
        if p == I or p == X:
            _add(new_sum, pauli, coeff)
        elif p == Z:
            _add(new_sum, pauli, coeff * c)
            _add(new_sum, _replace(pauli, qubit, Y), -coeff * s)
        elif p == Y:
            _add(new_sum, pauli, coeff * c)
            _add(new_sum, _replace(pauli, qubit, Z), coeff * s)
    return new_sum


def _apply_ry(pauli_sum, qubit, theta):
    """
    Heisenberg conjugation by Ry(theta) on qubit.

    Ry†(θ) P Ry(θ):
      I → I,  Y → Y  (commutes)
      X → cos(θ)X + sin(θ)Z
      Z → cos(θ)Z − sin(θ)X
    """
    c, s = np.cos(theta), np.sin(theta)
    new_sum = {}
    for pauli, coeff in pauli_sum.items():
        p = pauli[qubit]
        if p == I or p == Y:
            _add(new_sum, pauli, coeff)
        elif p == X:
            _add(new_sum, pauli, coeff * c)
            _add(new_sum, _replace(pauli, qubit, Z), coeff * s)
        elif p == Z:
            _add(new_sum, pauli, coeff * c)
            _add(new_sum, _replace(pauli, qubit, X), -coeff * s)
    return new_sum


def _apply_cz(pauli_sum, q0, q1):
    """
    Heisenberg conjugation by CZ on (q0, q1).

    CZ is Clifford and self-inverse. CZ P CZ:
      II → II,  IZ → IZ,  ZI → ZI,  ZZ → ZZ  (commute)
      XI → XZ,  IX → ZX
      XZ → XI,  ZX → IX
      YI → YZ,  IY → ZY
      YZ → YI,  ZY → IY
      XX → YY,  YY → XX
      XY → -YX, YX → -XY
    """
    new_sum = {}
    for pauli, coeff in pauli_sum.items():
        p0, p1 = pauli[q0], pauli[q1]

        if p0 in (I, Z) and p1 in (I, Z):
            # Commutes with CZ
            _add(new_sum, pauli, coeff)
        elif p0 == X and p1 == I:
            _add(new_sum, _replace2(pauli, q0, X, q1, Z), coeff)
        elif p0 == I and p1 == X:
            _add(new_sum, _replace2(pauli, q0, Z, q1, X), coeff)
        elif p0 == X and p1 == Z:
            _add(new_sum, _replace2(pauli, q0, X, q1, I), coeff)
        elif p0 == Z and p1 == X:
            _add(new_sum, _replace2(pauli, q0, I, q1, X), coeff)
        elif p0 == Y and p1 == I:
            _add(new_sum, _replace2(pauli, q0, Y, q1, Z), coeff)
        elif p0 == I and p1 == Y:
            _add(new_sum, _replace2(pauli, q0, Z, q1, Y), coeff)
        elif p0 == Y and p1 == Z:
            _add(new_sum, _replace2(pauli, q0, Y, q1, I), coeff)
        elif p0 == Z and p1 == Y:
            _add(new_sum, _replace2(pauli, q0, I, q1, Y), coeff)
        elif p0 == X and p1 == X:
            _add(new_sum, _replace2(pauli, q0, Y, q1, Y), coeff)
        elif p0 == Y and p1 == Y:
            _add(new_sum, _replace2(pauli, q0, X, q1, X), coeff)
        elif p0 == X and p1 == Y:
            _add(new_sum, _replace2(pauli, q0, Y, q1, X), -coeff)
        elif p0 == Y and p1 == X:
            _add(new_sum, _replace2(pauli, q0, X, q1, Y), -coeff)
    return new_sum


def _apply_h(pauli_sum, qubit):
    """
    Heisenberg conjugation by H on qubit.

    H P H:  X → Z,  Z → X,  Y → −Y,  I → I
    """
    new_sum = {}
    for pauli, coeff in pauli_sum.items():
        p = pauli[qubit]
        if p == I:
            _add(new_sum, pauli, coeff)
        elif p == X:
            _add(new_sum, _replace(pauli, qubit, Z), coeff)
        elif p == Z:
            _add(new_sum, _replace(pauli, qubit, X), coeff)
        elif p == Y:
            _add(new_sum, pauli, -coeff)
    return new_sum


def _apply_s(pauli_sum, qubit):
    """
    Heisenberg conjugation by S on qubit.

    S† P S:  X → Y,  Y → −X,  Z → Z,  I → I
    """
    new_sum = {}
    for pauli, coeff in pauli_sum.items():
        p = pauli[qubit]
        if p == I or p == Z:
            _add(new_sum, pauli, coeff)
        elif p == X:
            _add(new_sum, _replace(pauli, qubit, Y), coeff)
        elif p == Y:
            _add(new_sum, _replace(pauli, qubit, X), -coeff)
    return new_sum


def _apply_x(pauli_sum, qubit):
    """
    Heisenberg conjugation by X on qubit.

    X P X:  X → X,  Y → −Y,  Z → −Z,  I → I
    """
    new_sum = {}
    for pauli, coeff in pauli_sum.items():
        p = pauli[qubit]
        if p == I or p == X:
            _add(new_sum, pauli, coeff)
        elif p == Y:
            _add(new_sum, pauli, -coeff)
        elif p == Z:
            _add(new_sum, pauli, -coeff)
    return new_sum


def _apply_cnot(pauli_sum, ctrl, tgt):
    """
    Heisenberg conjugation by CNOT(ctrl → tgt).

    CNOT† P CNOT:
      XI → XX,  IX → IX
      ZI → ZI,  IZ → ZZ
      XX → XI,  ZZ → IZ
      XZ → -YY, YY → -XZ
      YI → YX,  IY → ZY
      YX → YI,  ZY → IY
      XY → YZ,  YZ → XY
    """
    new_sum = {}
    for pauli, coeff in pauli_sum.items():
        pc, pt = pauli[ctrl], pauli[tgt]

        if pc == I and pt == I:
            _add(new_sum, pauli, coeff)
        elif pc == X and pt == I:
            _add(new_sum, _replace2(pauli, ctrl, X, tgt, X), coeff)
        elif pc == I and pt == X:
            _add(new_sum, pauli, coeff)
        elif pc == Z and pt == I:
            _add(new_sum, pauli, coeff)
        elif pc == I and pt == Z:
            _add(new_sum, _replace2(pauli, ctrl, Z, tgt, Z), coeff)
        elif pc == X and pt == X:
            _add(new_sum, _replace2(pauli, ctrl, X, tgt, I), coeff)
        elif pc == Z and pt == Z:
            _add(new_sum, _replace2(pauli, ctrl, I, tgt, Z), coeff)
        elif pc == X and pt == Z:
            _add(new_sum, _replace2(pauli, ctrl, Y, tgt, Y), -coeff)
        elif pc == Y and pt == Y:
            _add(new_sum, _replace2(pauli, ctrl, X, tgt, Z), -coeff)
        elif pc == Y and pt == I:
            _add(new_sum, _replace2(pauli, ctrl, Y, tgt, X), coeff)
        elif pc == I and pt == Y:
            _add(new_sum, _replace2(pauli, ctrl, Z, tgt, Y), coeff)
        elif pc == Y and pt == X:
            _add(new_sum, _replace2(pauli, ctrl, Y, tgt, I), coeff)
        elif pc == Z and pt == Y:
            _add(new_sum, _replace2(pauli, ctrl, I, tgt, Y), coeff)
        elif pc == X and pt == Y:
            _add(new_sum, _replace2(pauli, ctrl, Y, tgt, Z), coeff)
        elif pc == Y and pt == Z:
            _add(new_sum, _replace2(pauli, ctrl, X, tgt, Y), coeff)
        elif pc == Z and pt == X:
            _add(new_sum, _replace2(pauli, ctrl, Z, tgt, X), coeff)
        elif pc == Y and pt == Z:
            _add(new_sum, _replace2(pauli, ctrl, X, tgt, Y), coeff)
    return new_sum


def _apply_swap(pauli_sum, q0, q1):
    """
    Heisenberg conjugation by SWAP on (q0, q1).

    SWAP simply exchanges the Pauli operators on the two qubits.
    """
    new_sum = {}
    for pauli, coeff in pauli_sum.items():
        new_pauli = _replace2(pauli, q0, pauli[q1], q1, pauli[q0])
        _add(new_sum, new_pauli, coeff)
    return new_sum


def _apply_rzz(pauli_sum, q0, q1, theta):
    """
    Heisenberg conjugation by Rzz(theta) on (q0, q1).

    Rzz†(θ) P Rzz(θ):
      ZZ, ZI, IZ, II all commute.
      For single-qubit non-Z on one qubit, the result branches.

    Full 2-qubit rotation: exp(-i θ/2 ZZ).
    Conjugation rules derived from Baker-Campbell-Hausdorff:
      If [P, ZZ] = 0: P → P
      Otherwise branch into cos/sin terms.
    """
    c, s = np.cos(theta), np.sin(theta)
    new_sum = {}
    for pauli, coeff in pauli_sum.items():
        p0, p1 = pauli[q0], pauli[q1]

        # Both commute with ZZ → no change
        commutes_0 = p0 in (I, Z)
        commutes_1 = p1 in (I, Z)

        if commutes_0 and commutes_1:
            _add(new_sum, pauli, coeff)
        elif not commutes_0 and commutes_1:
            # qubit q0 has X or Y; q1 has I or Z
            # The sign from q1 matters: s1 = +1 if I, -1 if Z
            s1 = 1 if p1 == I else -1
            if p0 == X:
                _add(new_sum, pauli, coeff * c)
                _add(new_sum, _replace(pauli, q0, Y), coeff * s * s1)
            elif p0 == Y:
                _add(new_sum, pauli, coeff * c)
                _add(new_sum, _replace(pauli, q0, X), -coeff * s * s1)
        elif commutes_0 and not commutes_1:
            # qubit q1 has X or Y; q0 has I or Z
            s0 = 1 if p0 == I else -1
            if p1 == X:
                _add(new_sum, pauli, coeff * c)
                _add(new_sum, _replace(pauli, q1, Y), coeff * s * s0)
            elif p1 == Y:
                _add(new_sum, pauli, coeff * c)
                _add(new_sum, _replace(pauli, q1, X), -coeff * s * s0)
        else:
            # Both non-commuting (X or Y on both qubits)
            # P commutes with ZZ iff both are X or both are Y,
            # or one is X and the other is Y with appropriate signs.
            # [XX, ZZ] = 0, [YY, ZZ] = 0, [XY, ZZ] = 0, [YX, ZZ] = 0
            # Actually all products of {X,Y}⊗{X,Y} commute with ZZ:
            # ZZ·XX = (ZX)(ZX) = (-iY)(-iY) = -YY... let me recalculate.
            # ZZ and XX: ZZ·XX = (ZX)⊗(ZX) = (iY)(iY) = -YY
            #            XX·ZZ = (XZ)⊗(XZ) = (-iY)(-iY) = -YY
            # So [XX, ZZ] = 0. Same for YY, XY, YX.
            # All 2-qubit non-identity Paulis either fully commute or
            # fully anticommute with ZZ. If both qubits anticommute
            # with Z individually, the product commutes with ZZ.
            _add(new_sum, pauli, coeff)
    return new_sum


# ── Helper functions ─────────────────────────────────────────────────


def _add(pauli_sum, pauli, coeff):
    """Add coefficient to a Pauli string in the sum."""
    if pauli in pauli_sum:
        pauli_sum[pauli] += coeff
    else:
        pauli_sum[pauli] = coeff


def _replace(pauli, qubit, new_p):
    """Return a new Pauli tuple with one qubit changed."""
    lst = list(pauli)
    lst[qubit] = new_p
    return tuple(lst)


def _replace2(pauli, q0, p0, q1, p1):
    """Return a new Pauli tuple with two qubits changed."""
    lst = list(pauli)
    lst[q0] = p0
    lst[q1] = p1
    return tuple(lst)


def truncate(pauli_sum, delta):
    """
    Remove Pauli terms with |coefficient| < delta.

    Parameters
    ----------
    pauli_sum : dict[tuple, complex]
    delta : float

    Returns
    -------
    dict[tuple, complex]
        Truncated Pauli sum.
    """
    return {p: c for p, c in pauli_sum.items() if abs(c) >= delta}


def truncate_relative(pauli_sum, delta):
    """
    Remove Pauli terms with |coefficient| < delta * L1_norm(operator).

    This implements HQAP-style relative truncation (arXiv:2510.25838),
    where the cutoff adapts to the operator's current scale.

    Parameters
    ----------
    pauli_sum : dict[tuple, complex]
    delta : float
        Relative threshold (fraction of L1 norm).

    Returns
    -------
    dict[tuple, complex]
        Truncated Pauli sum.
    """
    if not pauli_sum:
        return {}
    l1_norm = sum(abs(c) for c in pauli_sum.values())
    cutoff = delta * l1_norm
    return {p: c for p, c in pauli_sum.items() if abs(c) >= cutoff}


def truncate_weight(pauli_sum, max_weight):
    """
    Remove Pauli strings with weight > max_weight.

    Weight = number of non-identity positions in the Pauli string.
    Based on González-García et al. (arXiv:2407.16068): Pauli-path
    simulations are efficient when high-weight terms are negligible.

    Parameters
    ----------
    pauli_sum : dict[tuple, complex]
    max_weight : int
        Maximum allowed Pauli weight.

    Returns
    -------
    dict[tuple, complex]
        Truncated Pauli sum.
    """
    return {p: c for p, c in pauli_sum.items() if sum(1 for pi in p if pi != 0) <= max_weight}


def evaluate(pauli_sum, n):
    """
    Evaluate <0^n|O|0^n> for a Pauli sum operator O.

    Only Pauli strings containing exclusively I and Z contribute,
    since <0|X|0> = <0|Y|0> = 0 and <0|I|0> = <0|Z|0> = 1.

    Parameters
    ----------
    pauli_sum : dict[tuple, complex]
    n : int
        Number of qubits.

    Returns
    -------
    float
        Real part of the expectation value.
    """
    total = 0.0
    for pauli, coeff in pauli_sum.items():
        if all(p == I or p == Z for p in pauli):
            total += coeff.real
    return total


# ── Gate dispatch ────────────────────────────────────────────────────

# Map gate names to conjugation functions.
# Each entry: (func, qubit_arg_mode)
#   qubit_arg_mode: "single" = func(sum, qubit, *params)
#                   "double" = func(sum, q0, q1, *params)
GATE_MAP = {
    "rz": ("single", _apply_rz),
    "rx": ("single", _apply_rx),
    "ry": ("single", _apply_ry),
    "h": ("single_no_param", _apply_h),
    "s": ("single_no_param", _apply_s),
    "x": ("single_no_param", _apply_x),
    "cz": ("double_no_param", _apply_cz),
    "cx": ("double_no_param", _apply_cnot),
    "cnot": ("double_no_param", _apply_cnot),
    "swap": ("double_no_param", _apply_swap),
    "rzz": ("double", _apply_rzz),
}


def _propagate_single_qubit(
    qc_data, n, qubit_idx, delta, max_terms, truncation_mode="absolute", max_weight=None
):
    """
    Propagate Z_i backward through a circuit.

    This is a standalone function (not a method) so it can be pickled
    for multiprocessing.

    Parameters
    ----------
    qc_data : list of (gate_name, qubit_indices, params)
        Pre-extracted gate data from the circuit.
    n : int
        Number of qubits.
    qubit_idx : int
        Which qubit's Z operator to propagate.
    delta : float
        Truncation threshold.
    max_terms : int
        Maximum number of Pauli terms.
    truncation_mode : str
        "absolute" or "relative".
    max_weight : int, optional
        Maximum Pauli weight to retain. If None, no weight truncation.

    Returns
    -------
    (float, int, int)
        (z_expectation, num_terms_final, max_num_terms_seen)
    """
    # Start with Z on the target qubit
    pauli = tuple(Z if i == qubit_idx else I for i in range(n))
    pauli_sum = {pauli: complex(1.0)}

    max_seen = 1

    # Backward propagation: iterate gates in reverse
    for gate_name, qubits, params in reversed(qc_data):
        handler_info = GATE_MAP.get(gate_name)
        if handler_info is None:
            raise ValueError(f"Unsupported gate: {gate_name}")

        mode, func = handler_info

        if mode == "single":
            pauli_sum = func(pauli_sum, qubits[0], params[0])
        elif mode == "single_no_param":
            pauli_sum = func(pauli_sum, qubits[0])
        elif mode == "double":
            pauli_sum = func(pauli_sum, qubits[0], qubits[1], params[0])
        elif mode == "double_no_param":
            pauli_sum = func(pauli_sum, qubits[0], qubits[1])

        # Truncate after each gate
        if delta > 0:
            if truncation_mode == "relative":
                pauli_sum = truncate_relative(pauli_sum, delta)
            else:
                pauli_sum = truncate(pauli_sum, delta)

        # Weight truncation
        if max_weight is not None:
            pauli_sum = truncate_weight(pauli_sum, max_weight)

        # Enforce max_terms by keeping largest
        if len(pauli_sum) > max_terms:
            sorted_items = sorted(pauli_sum.items(), key=lambda x: abs(x[1]), reverse=True)
            pauli_sum = dict(sorted_items[:max_terms])

        if len(pauli_sum) > max_seen:
            max_seen = len(pauli_sum)

    z_exp = evaluate(pauli_sum, n)
    return z_exp, len(pauli_sum), max_seen


def _propagate_single_qubit_adaptive(
    qc_data, n, qubit_idx, delta, max_terms, truncation_mode="absolute", weight_schedule=None
):
    """
    Propagate Z_i backward with an adaptive weight schedule.

    Like _propagate_single_qubit, but accepts a weight_schedule callable
    that determines the weight cutoff at each gate step, allowing the
    truncation aggressiveness to vary during propagation.

    Parameters
    ----------
    qc_data : list of (gate_name, qubit_indices, params)
        Pre-extracted gate data from the circuit.
    n : int
        Number of qubits.
    qubit_idx : int
        Which qubit's Z operator to propagate.
    delta : float
        Truncation threshold.
    max_terms : int
        Maximum number of Pauli terms.
    truncation_mode : str
        "absolute" or "relative".
    weight_schedule : callable(gate_idx: int, total_gates: int) -> int or None
        Returns the max_weight to apply at gate step gate_idx out of
        total_gates steps. If it returns None, no weight truncation
        at that step. If weight_schedule itself is None, no weight
        truncation at all (equivalent to _propagate_single_qubit
        with max_weight=None).

    Returns
    -------
    (float, int, int)
        (z_expectation, num_terms_final, max_num_terms_seen)
    """
    pauli = tuple(Z if i == qubit_idx else I for i in range(n))
    pauli_sum = {pauli: complex(1.0)}

    max_seen = 1
    total_gates = len(qc_data)

    for step, (gate_name, qubits, params) in enumerate(reversed(qc_data)):
        handler_info = GATE_MAP.get(gate_name)
        if handler_info is None:
            raise ValueError(f"Unsupported gate: {gate_name}")

        mode, func = handler_info

        if mode == "single":
            pauli_sum = func(pauli_sum, qubits[0], params[0])
        elif mode == "single_no_param":
            pauli_sum = func(pauli_sum, qubits[0])
        elif mode == "double":
            pauli_sum = func(pauli_sum, qubits[0], qubits[1], params[0])
        elif mode == "double_no_param":
            pauli_sum = func(pauli_sum, qubits[0], qubits[1])

        # Coefficient truncation
        if delta > 0:
            if truncation_mode == "relative":
                pauli_sum = truncate_relative(pauli_sum, delta)
            else:
                pauli_sum = truncate(pauli_sum, delta)

        # Adaptive weight truncation
        if weight_schedule is not None:
            mw = weight_schedule(step, total_gates)
            if mw is not None:
                pauli_sum = truncate_weight(pauli_sum, mw)

        if len(pauli_sum) > max_terms:
            sorted_items = sorted(pauli_sum.items(), key=lambda x: abs(x[1]), reverse=True)
            pauli_sum = dict(sorted_items[:max_terms])

        if len(pauli_sum) > max_seen:
            max_seen = len(pauli_sum)

    z_exp = evaluate(pauli_sum, n)
    return z_exp, len(pauli_sum), max_seen


def _propagate_two_qubit(
    qc_data, n, qubit_idx1, qubit_idx2, delta, max_terms, truncation_mode="absolute"
):
    """
    Propagate Z_i Z_j backward through a circuit.

    Standalone function (not a method) so it can be pickled for multiprocessing.

    Parameters
    ----------
    qc_data : list of (gate_name, qubit_indices, params)
        Pre-extracted gate data from the circuit.
    n : int
        Number of qubits.
    qubit_idx1 : int
        First qubit index for ZZ observable.
    qubit_idx2 : int
        Second qubit index for ZZ observable.
    delta : float
        Truncation threshold.
    max_terms : int
        Maximum number of Pauli terms.
    truncation_mode : str
        "absolute" or "relative".

    Returns
    -------
    (float, int, int)
        (zz_expectation, num_terms_final, max_num_terms_seen)
    """
    # Start with Z on both target qubits
    pauli = tuple(Z if i in (qubit_idx1, qubit_idx2) else I for i in range(n))
    pauli_sum = {pauli: complex(1.0)}

    max_seen = 1

    for gate_name, qubits, params in reversed(qc_data):
        handler_info = GATE_MAP.get(gate_name)
        if handler_info is None:
            raise ValueError(f"Unsupported gate: {gate_name}")

        mode, func = handler_info

        if mode == "single":
            pauli_sum = func(pauli_sum, qubits[0], params[0])
        elif mode == "single_no_param":
            pauli_sum = func(pauli_sum, qubits[0])
        elif mode == "double":
            pauli_sum = func(pauli_sum, qubits[0], qubits[1], params[0])
        elif mode == "double_no_param":
            pauli_sum = func(pauli_sum, qubits[0], qubits[1])

        if truncation_mode == "relative":
            pauli_sum = truncate_relative(pauli_sum, delta)
        else:
            pauli_sum = truncate(pauli_sum, delta)

        if len(pauli_sum) > max_terms:
            sorted_items = sorted(pauli_sum.items(), key=lambda x: abs(x[1]), reverse=True)
            pauli_sum = dict(sorted_items[:max_terms])

        if len(pauli_sum) > max_seen:
            max_seen = len(pauli_sum)

    zz_exp = evaluate(pauli_sum, n)
    return zz_exp, len(pauli_sum), max_seen


def _extract_gate_data(qc):
    """
    Extract gate information from a QuantumCircuit into a picklable list.

    Returns
    -------
    list of (gate_name, qubit_indices, params)
    """
    data = []
    for instruction in qc.data:
        gate = instruction.operation
        gate_name = gate.name.lower()
        qubit_indices = [qc.find_bit(q).index for q in instruction.qubits]
        params = list(gate.params)
        data.append((gate_name, qubit_indices, params))
    return data


class NumpyBackend(PPSBackend):
    """Pure NumPy reference implementation of Pauli-path propagation."""

    def __init__(self, n_workers=1):
        self.n_workers = n_workers
        self._transpile_cache = {}

    @property
    def name(self) -> str:
        return "numpy"

    def is_available(self) -> bool:
        return True

    def _ensure_supported_basis(self, qc):
        """Transpile circuit to supported basis if needed."""
        key = id(qc)
        if key in self._transpile_cache:
            return self._transpile_cache[key]

        ops = set(qc.count_ops().keys())
        supported = set(GATE_MAP.keys())
        if ops <= supported:
            self._transpile_cache[key] = qc
            return qc

        from pps.circuit_prep import transpile_for_pps

        transpiled = transpile_for_pps(qc)
        self._transpile_cache[key] = transpiled
        return transpiled

    def compute_z_expectation(
        self,
        qc,
        qubit_idx,
        delta=1e-3,
        max_terms=1_000_000,
        truncation_mode="absolute",
        max_weight=None,
    ):
        """Compute <Z_i> using pure NumPy Pauli propagation."""
        t0 = time.perf_counter()

        try:
            qc = self._ensure_supported_basis(qc)
            n = qc.num_qubits
            gate_data = _extract_gate_data(qc)

            z_exp, num_final, max_seen = _propagate_single_qubit(
                gate_data,
                n,
                qubit_idx,
                delta,
                max_terms,
                truncation_mode=truncation_mode,
                max_weight=max_weight,
            )

            elapsed = time.perf_counter() - t0

            return PPSResult(
                qubit=qubit_idx,
                status="success",
                z_expectation=z_exp,
                predicted_bit="0" if z_exp > 0 else "1",
                num_terms_final=num_final,
                max_num_terms=max_seen,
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
        """Compute <Z_i Z_j> using pure NumPy Pauli propagation."""
        t0 = time.perf_counter()

        try:
            qc = self._ensure_supported_basis(qc)
            n = qc.num_qubits
            gate_data = _extract_gate_data(qc)

            zz_exp, num_final, max_seen = _propagate_two_qubit(
                gate_data,
                n,
                qubit_idx1,
                qubit_idx2,
                delta,
                max_terms,
                truncation_mode=truncation_mode,
            )

            elapsed = time.perf_counter() - t0

            return PPSResult(
                qubit=qubit_idx1,
                status="success",
                z_expectation=zz_exp,
                predicted_bit="",
                num_terms_final=num_final,
                max_num_terms=max_seen,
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

    def compute_batch(
        self,
        qc,
        qubit_indices,
        delta=1e-3,
        max_terms=1_000_000,
        truncation_mode="absolute",
        max_weight=None,
    ):
        """
        Compute <Z_i> for multiple qubits, optionally in parallel.

        Parameters
        ----------
        qc : QuantumCircuit
        qubit_indices : list[int]
        delta : float
        max_terms : int
        truncation_mode : str
            "absolute" or "relative".
        max_weight : int, optional
            Maximum Pauli weight to retain.

        Returns
        -------
        list[PPSResult]
        """
        qc = self._ensure_supported_basis(qc)
        n = qc.num_qubits
        gate_data = _extract_gate_data(qc)

        if self.n_workers > 1:
            results = []
            with ProcessPoolExecutor(max_workers=self.n_workers) as pool:
                futures = {
                    pool.submit(
                        _propagate_single_qubit,
                        gate_data,
                        n,
                        qi,
                        delta,
                        max_terms,
                        truncation_mode,
                        max_weight,
                    ): qi
                    for qi in qubit_indices
                }
                for future in futures:
                    qi = futures[future]
                    t0 = time.perf_counter()
                    try:
                        z_exp, num_final, max_seen = future.result()
                        elapsed = time.perf_counter() - t0
                        results.append(
                            PPSResult(
                                qubit=qi,
                                status="success",
                                z_expectation=z_exp,
                                predicted_bit="0" if z_exp > 0 else "1",
                                num_terms_final=num_final,
                                max_num_terms=max_seen,
                                elapsed=elapsed,
                                delta=delta,
                                truncation_mode=truncation_mode,
                                max_terms=max_terms,
                                backend_name=self.name,
                            )
                        )
                    except Exception as e:
                        elapsed = time.perf_counter() - t0
                        results.append(
                            PPSResult(
                                qubit=qi,
                                status="error",
                                error=str(e),
                                elapsed=elapsed,
                                backend_name=self.name,
                            )
                        )
            return sorted(results, key=lambda r: r.qubit)
        else:
            return [
                self.compute_z_expectation(
                    qc,
                    qi,
                    delta,
                    max_terms,
                    truncation_mode=truncation_mode,
                    max_weight=max_weight,
                )
                for qi in qubit_indices
            ]
