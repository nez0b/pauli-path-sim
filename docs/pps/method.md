# Pauli-Path Simulation: Method

## What is Pauli-Path Simulation?

Pauli-path simulation (PPS) computes single-qubit expectation values `<Z_i>` by
evolving the observable *backward* through a quantum circuit in the Heisenberg
picture. Instead of propagating a 2^n-dimensional state vector forward through
gates, PPS tracks how the Pauli-basis expansion of the observable transforms
under each gate's adjoint action. Clifford gates (CZ, H, S, X) permute Pauli
strings without branching, while non-Clifford rotation gates (Rz, Rx, RZZ)
split each Pauli string into at most two terms with trigonometric coefficients.

This approach is efficient for **peaked circuits** --- circuits whose output
probability concentrates on a single bitstring. In such circuits, the sign of
`<Z_i>` directly determines the bit value: positive means `0`, negative means
`1`. By truncating Pauli strings with small coefficients, PPS trades a
controlled amount of accuracy for exponential speedup, making it practical for
circuits with moderate non-Clifford gate counts.

## Algorithm

```
Input:  Circuit C with gates g_1, g_2, ..., g_L
        Target qubit i, truncation threshold delta
Output: <psi|Z_i|psi> and predicted bit value

Step 1: Initialize observable
   O = Z_i  (single Pauli string: Z on qubit i, I on all others)
   Represented as a weighted sum: {(Z_i, 1.0)}

Step 2: Backward propagation (Heisenberg picture)
   For each gate g in REVERSE order (g_L, g_{L-1}, ..., g_1):
     For each Pauli string P with coefficient c_P:
       Compute g† · P · g using Pauli conjugation rules:

       - Clifford gates (CZ, H, S, X, Y, SWAP, iSWAP):
         Map P to exactly one P' (no branching, no path explosion)

       - Rotation gates Rz(θ), Rx(θ):
         Branch P into at most 2 terms with cos/sin coefficients

       - Two-qubit rotations RZZ(θ):
         Branch factor 1-2 depending on commutation

Step 3: Truncate
   After each gate (or periodically):
     Discard Pauli strings with |c_P| < delta
     Merge duplicate Pauli strings (add their coefficients)

Step 4: Evaluate
   <psi|Z_i|psi> = <0^n|O|0^n> = coefficient of I^n in the final sum
   (The all-zeros state |0^n> is a +1 eigenstate of all Z operators,
    so only the identity string I^n contributes.)

Step 5: Determine bit value
   bit_i = '0' if <Z_i> > 0, else '1'
```

## Mathematical Foundation

A Pauli string on n qubits is a tensor product:

```
P = σ_{a_1} ⊗ σ_{a_2} ⊗ ... ⊗ σ_{a_n}
```

where each `σ_{a_k} ∈ {I, X, Y, Z}`. At any point during propagation, the
observable is a weighted sum:

```
O = Σ_P  c_P · P
```

### Clifford conjugation

Clifford gates map each Pauli string to exactly one other Pauli string (up to a
phase). For example:

- `H† · X · H = Z`,  `H† · Z · H = X`
- `S† · X · S = Y`,  `S† · Y · S = -X`
- `CZ† · XI · CZ = XI`,  `CZ† · IX · CZ = IX`,  `CZ† · XX · CZ = -YY`

No branching occurs --- the number of active Pauli strings is unchanged.

### Pauli rotation conjugation

For a Pauli rotation gate `exp(-iθ/2 · Q)` acting on string P:

```
exp(iθ/2 · Q) · P · exp(-iθ/2 · Q)
  = cos(θ) · P + i·sin(θ) · [Q, P] / 2     if {Q, P} = 0  (anticommute)
  = P                                         if [Q, P] = 0  (commute)
```

When P anticommutes with the rotation generator Q, P splits into two terms with
`cos(θ)` and `sin(θ)` coefficients. This is the source of exponential path
growth --- each non-Clifford gate can double the number of active strings.

## Truncation Strategies

### Absolute truncation

Discard any Pauli string whose coefficient satisfies `|c_P| < δ`. Simple and
effective. The parameter `δ` directly controls the trade-off between accuracy
and computational cost.

### Relative truncation (HQAP-style)

Discard strings where `|c_P| < δ · ‖O_k‖₁`, where `‖O_k‖₁` is the L1 norm of
the observable at gate step k. This adapts the threshold to the current scale of
the observable, as prescribed by the HQAP protocol (arXiv:2510.25838).

### Weight truncation

Discard any Pauli string whose **weight** (number of non-identity single-qubit
factors) exceeds a cutoff `k`. The truncation error is bounded by `(2/3)^{k+1}`
per González-García et al. (arXiv:2407.16068). This is complementary to
coefficient truncation: coefficient truncation removes terms with small
amplitudes, while weight truncation removes terms that are too spread across
qubits.

In the NumPy backend, weight truncation is applied via the `max_weight`
parameter in `compute_z_expectation()` and the standalone `truncate_weight()`
function. Typical effective cutoffs for P3 are k=10-15.

### Adaptive weight schedules

Since the observable starts at weight 1 (just Z on the target qubit) and weight
grows gradually during backward propagation, early gates need less aggressive
weight truncation than later gates. Two adaptive strategies are implemented:

- **Graduated (step-function)**: Use `k_start` for the first half of gates,
  then switch to `k_end` for the second half.
- **Ramp (linear)**: Linearly interpolate k from `k_min` to `k_max` across
  the propagation depth.

These are exposed via `_propagate_single_qubit_adaptive()` in the NumPy backend,
which accepts a `weight_schedule` callable `(gate_idx, total_gates) → int|None`.

### Convergence protocol

To verify that truncation hasn't corrupted the result, use a geometric delta
schedule and check for sign stability:

```
Delta schedule: [3.2e-3, 1.6e-3, 8e-4, 4e-4, 2e-4, 1e-4, 5e-5, 2.5e-5]
```

A bit is accepted as **converged** when the sign of `<Z_i>` is identical across
3 successive delta values. The `pps convergence` CLI command automates this
protocol.

### Error certificates (Monte Carlo MSE estimation)

To estimate truncation error *without ground truth*, use Monte Carlo path
sampling (Theorem 5, Angrisani et al. arXiv:2409.01706v2, §A.5). The idea:
sample individual Pauli paths backward through the circuit, choosing rotation
branches probabilistically (cos²θ vs sin²θ). For each sample, record whether
the path's maximum weight exceeds the cutoff `k`. The fraction of such paths
gives an MSE estimate for weight truncation at cutoff `k`.

Implemented in `pps/error_certificate.py`:
- `estimate_truncation_mse(gate_data, n, target_qubit, max_weight, n_samples)`
- `error_certificate_sweep(gate_data, n, target_qubit, weight_range, n_samples)`

## Lightcone Pruning

For each target qubit, only gates in the **backward causal cone** (lightcone)
affect the expectation value. Starting from the target qubit, trace backward
through the circuit: any gate touching an "active" qubit adds all its qubits to
the active set, and only those gates participate in propagation. This is a "free"
optimization — it reduces gate count without affecting accuracy.

On P3 (30 qubits, ~4700 total gates), lightcone pruning typically reduces the
per-qubit gate count to ~2000-3000 gates, depending on the qubit's connectivity.

Implemented in `pps/lightcone.py` (references Eddins et al., arXiv:2409.04401):
- `compute_backward_lightcone(gate_data, n_qubits, target_qubit)` → set of gate indices
- `prune_to_lightcone(gate_data, n_qubits, target_qubit)` → pruned gate list
- `lightcone_stats(gate_data, n_qubits, target_qubit)` → reduction statistics

## When Does PPS Work?

PPS is most effective when:

- **The circuit is peaked**: most output amplitude concentrates on one bitstring,
  so `|<Z_i>|` is close to 1 for most qubits.
- **The Clifford-to-rotation ratio is high**: CZ, H, S gates are free (no
  branching). Circuits with many Cliffords relative to rotations keep the
  active path count manageable.
- **The non-Clifford depth is moderate**: The paper reports PPS succeeds through
  ~388 RZZ gates on H100 (96 GB). Beyond that, memory is exhausted even with
  aggressive truncation.

PPS performance degrades on:

- Highly entangled circuits with flat output distributions (weak `<Z_i>` signal)
- Circuits dominated by non-Clifford rotations (exponential path explosion)
- Very deep circuits (> ~2000 two-qubit gates with many rotations)

## References

- Shtanko et al., "Uncovering Local Integrability in Quantum Many-Body Dynamics",
  [arXiv:2307.07552](https://arxiv.org/abs/2307.07552)
- Hangleiter et al., "How to Verify a Quantum Advantage",
  [arXiv:2510.25838](https://arxiv.org/abs/2510.25838)
- Shao et al., "Simulating Quantum Circuits by Model Counting",
  [arXiv:2507.10771](https://arxiv.org/abs/2507.10771)
- González-García et al., "Pauli path simulations of noisy quantum circuits beyond
  average case", [arXiv:2407.16068](https://arxiv.org/abs/2407.16068)
- Angrisani et al., "Classically estimating observables of noiseless quantum circuits",
  [arXiv:2409.01706](https://arxiv.org/abs/2409.01706)
- Eddins et al., "Doubling the size of quantum simulators by entanglement forging",
  [arXiv:2409.04401](https://arxiv.org/abs/2409.04401)
- NVIDIA cuQuantum Documentation: `pauliprop.experimental` module
