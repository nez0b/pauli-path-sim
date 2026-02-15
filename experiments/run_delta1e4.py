#!/usr/bin/env python
"""
Run PPS on all 30 P3 qubits with delta=1e-4, max_terms=1M, weights 10 and 15.
Uses lightcone pruning and 6 parallel workers.
"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from pps.backends.numpy_backend import _extract_gate_data, _propagate_single_qubit, NumpyBackend
from pps.circuit_prep import load_circuit
from pps.lightcone import prune_to_lightcone

GROUND = "100010101100001101111100011100"
N_QUBITS = 30
DELTA = 1e-4
MAX_TERMS = 1_000_000
WEIGHTS = [10, 15]
WORKERS = 2


def solve(args):
    gd, n, qi, delta, max_terms, k = args
    t0 = time.perf_counter()
    z, nf, ms = _propagate_single_qubit(gd, n, qi, delta, max_terms, max_weight=k)
    elapsed = time.perf_counter() - t0
    bit = "0" if z > 0 else "1"
    return qi, z, nf, ms, elapsed, bit, bit == GROUND[qi]


def main():
    qc = load_circuit("P3")
    backend = NumpyBackend()
    qc = backend._ensure_supported_basis(qc)
    n = qc.num_qubits
    gate_data = _extract_gate_data(qc)

    # Precompute lightcone-pruned gates
    print("Precomputing lightcones...")
    lc = {qi: prune_to_lightcone(gate_data, n, qi) for qi in range(N_QUBITS)}

    for k in WEIGHTS:
        print(f"\n{'=' * 80}")
        print(f"  delta={DELTA:.0e}  max_weight={k}  max_terms={MAX_TERMS:,}  (+ lightcone)")
        print(f"{'=' * 80}")

        tasks = [(lc[qi], n, qi, DELTA, MAX_TERMS, k) for qi in range(N_QUBITS)]

        t_total = time.perf_counter()
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            results = list(pool.map(solve, tasks))
        wall = time.perf_counter() - t_total

        hdr = f"  {'Qubit':>5} | {'z_exp':>12} | {'bit':>3} | {'GT':>2} | {'ok':>3} | {'final':>6} | {'peak':>10} | {'time':>6}"
        print(hdr)
        print(f"  {'-'*5}-+-{'-'*12}-+-{'-'*3}-+-{'-'*2}-+-{'-'*3}-+-{'-'*6}-+-{'-'*10}-+-{'-'*6}")

        bitstring = ["?"] * N_QUBITS
        correct = 0
        total_cpu = 0.0
        for qi, z, nf, ms, elapsed, bit, ok in sorted(results):
            bitstring[qi] = bit
            if ok:
                correct += 1
            total_cpu += elapsed
            marker = "." if ok else "X"
            print(
                f"  {qi:>5} | {z:>+12.6f} | {bit:>3} | {GROUND[qi]:>2} "
                f"| {marker:>3} | {nf:>6} | {ms:>10,} | {elapsed:>5.1f}s"
            )

        bs = "".join(bitstring)
        hd = sum(1 for a, b in zip(bs, GROUND) if a != b)
        acc = correct / N_QUBITS
        print(f"\n  Predicted:    {bs}")
        print(f"  Ground truth: {GROUND}")
        print(f"  HD: {hd}/{N_QUBITS}  Accuracy: {acc:.1%}")
        print(f"  Wall time: {wall:.0f}s  Total CPU: {total_cpu:.0f}s")


if __name__ == "__main__":
    main()
