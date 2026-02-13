"""
Benchmark runner for PPS.

Runs a matrix of circuits × backends × deltas and generates
a consolidated report.
"""

import json
import time

from pps.circuit_prep import load_circuit
from pps.constants import CIRCUIT_FILES, GROUND_TRUTH, RESULTS_DIR


def run_benchmark(
    circuits, backend_name="auto", deltas=None, max_terms=1_000_000, truncation_mode="absolute"
):
    """
    Run PPS benchmark suite.

    Parameters
    ----------
    circuits : list[str]
        Circuit names to benchmark.
    backend_name : str
        Backend to use.
    deltas : list[float]
        Delta values to test.
    max_terms : int
        Maximum Pauli terms.
    truncation_mode : str
        "absolute" or "relative".
    """
    from pps.backends import get_backend

    if deltas is None:
        deltas = [1e-2, 1e-3]

    backend = get_backend(backend_name)
    print(f"PPS Benchmark (backend={backend.name})")
    print(f"  Circuits: {circuits}")
    print(f"  Deltas: {deltas}")
    print(f"  Max terms: {max_terms}")

    all_results = []

    for circuit_name in circuits:
        if circuit_name not in CIRCUIT_FILES:
            print(f"\n  SKIP {circuit_name}: not found in CIRCUIT_FILES")
            continue

        print(f"\n{'=' * 60}")
        print(f"Circuit: {circuit_name}")

        qc = load_circuit(circuit_name)
        nq = qc.num_qubits
        print(f"  Qubits: {nq}, Gates: {sum(qc.count_ops().values())}")

        gt = GROUND_TRUTH.get(circuit_name)

        for delta in deltas:
            print(f"\n  Delta: {delta}")
            t0 = time.perf_counter()

            qubit_results = []
            bitstring = ["?"] * nq

            for qi in range(nq):
                r = backend.compute_z_expectation(
                    qc,
                    qi,
                    delta,
                    max_terms,
                    truncation_mode=truncation_mode,
                )
                qubit_results.append(r)
                if r.status == "success":
                    bitstring[qi] = r.predicted_bit
                    print(
                        f"    q{qi}: <Z>={r.z_expectation:.6f} "
                        f"bit={r.predicted_bit} terms={r.num_terms_final} "
                        f"t={r.elapsed:.2f}s"
                    )
                else:
                    print(f"    q{qi}: ERROR {r.error}")

            elapsed = time.perf_counter() - t0
            bs = "".join(bitstring)
            resolved = sum(1 for b in bitstring if b != "?")

            # Accuracy
            hd = None
            acc = None
            if gt:
                correct = sum(
                    1
                    for qi in range(min(nq, len(gt)))
                    if bitstring[qi] != "?" and bitstring[qi] == gt[qi]
                )
                total_resolved = sum(1 for qi in range(min(nq, len(gt))) if bitstring[qi] != "?")
                if total_resolved > 0:
                    hd = total_resolved - correct
                    acc = correct / total_resolved

            # Peak terms
            peak_terms = max(
                (r.max_num_terms for r in qubit_results if r.status == "success"),
                default=0,
            )
            avg_terms = sum(r.num_terms_final for r in qubit_results if r.status == "success")
            success_count = sum(1 for r in qubit_results if r.status == "success")
            if success_count > 0:
                avg_terms /= success_count

            entry = {
                "circuit": circuit_name,
                "backend": backend.name,
                "delta": delta,
                "max_terms": max_terms,
                "total_qubits": nq,
                "resolved": resolved,
                "bitstring": bs,
                "elapsed": elapsed,
                "peak_terms": peak_terms,
                "avg_final_terms": avg_terms,
                "hamming_distance": hd,
                "accuracy": acc,
                "qubit_results": [r.to_dict() for r in qubit_results],
            }
            all_results.append(entry)

            print(f"\n  Summary: {resolved}/{nq} resolved, {elapsed:.1f}s")
            if acc is not None:
                print(f"  Accuracy: {acc:.1%} (HD={hd})")

    # Save consolidated report
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    report_path = RESULTS_DIR / f"pps_benchmark_{timestamp}.json"

    report = {
        "backend": backend.name,
        "circuits": circuits,
        "deltas": deltas,
        "max_terms": max_terms,
        "results": all_results,
    }

    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n{'=' * 60}")
    print(f"Benchmark report saved to: {report_path}")

    return report
