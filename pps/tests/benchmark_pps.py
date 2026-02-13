#!/usr/bin/env python3
"""
PPS Benchmark Suite - Test PPS performance on circuits P4-P5.

Runs PPS with various delta values and compares against ground truth.
Reports accuracy, runtime, and identifies any regressions.

Usage:
    python -m pps.tests.benchmark_pps
    python -m pps.tests.benchmark_pps --circuits P4 P5
    python -m pps.tests.benchmark_pps --delta 1e-4 --max-terms 1000000
"""

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from pps.constants import (
    CIRCUIT_DIR,
    CIRCUIT_FILES,
    GROUND_TRUTH,
)
from pps.solver import PPSSolver


@dataclass
class BenchmarkResult:
    """Result of a single benchmark run."""

    circuit: str
    n_qubits: int
    n_gates: Optional[int]
    delta: float
    max_terms: int
    backend: str
    bitstring: str
    ground_truth: str
    hamming_distance: int
    accuracy: float
    n_strong: int  # |Z| > 0.15
    n_moderate: int  # 0.05 < |Z| <= 0.15
    n_weak: int  # |Z| <= 0.05
    mean_abs_z: float
    elapsed_seconds: float
    status: str  # PASS, FAIL, or ERROR


def hamming_distance(s1: str, s2: str) -> int:
    """Compute Hamming distance between two bitstrings."""
    if len(s1) != len(s2):
        return -1
    return sum(c1 != c2 for c1, c2 in zip(s1, s2))


def run_benchmark(
    circuit: str,
    delta: float = 1e-4,
    max_terms: int = 1_000_000,
    backend: str = "cuda",
) -> BenchmarkResult:
    """Run PPS benchmark on a single circuit."""

    ground_truth = GROUND_TRUTH.get(circuit)
    if ground_truth is None:
        return BenchmarkResult(
            circuit=circuit,
            n_qubits=0,
            n_gates=None,
            delta=delta,
            max_terms=max_terms,
            backend=backend,
            bitstring="",
            ground_truth="",
            hamming_distance=-1,
            accuracy=0.0,
            n_strong=0,
            n_moderate=0,
            n_weak=0,
            mean_abs_z=0.0,
            elapsed_seconds=0.0,
            status="ERROR: No ground truth",
        )

    path = CIRCUIT_DIR / CIRCUIT_FILES.get(circuit, "")
    if not path.exists():
        return BenchmarkResult(
            circuit=circuit,
            n_qubits=len(ground_truth),
            n_gates=None,
            delta=delta,
            max_terms=max_terms,
            backend=backend,
            bitstring="",
            ground_truth=ground_truth,
            hamming_distance=-1,
            accuracy=0.0,
            n_strong=0,
            n_moderate=0,
            n_weak=0,
            mean_abs_z=0.0,
            elapsed_seconds=0.0,
            status=f"ERROR: File not found: {path}",
        )

    try:
        solver = PPSSolver(backend=backend)

        t0 = time.time()
        result = solver.solve(
            str(path),
            delta=delta,
            max_terms=max_terms,
            truncation_mode="absolute",
        )
        elapsed = time.time() - t0

        # Count qubit categories
        z_values = [abs(qr.z_expectation) for qr in result.qubit_results]
        n_strong = sum(1 for z in z_values if z > 0.15)
        n_moderate = sum(1 for z in z_values if 0.05 < z <= 0.15)
        n_weak = sum(1 for z in z_values if z <= 0.05)
        mean_abs_z = sum(z_values) / len(z_values) if z_values else 0.0

        hd = hamming_distance(result.bitstring, ground_truth)
        accuracy = 1 - hd / len(ground_truth) if hd >= 0 else 0.0

        # Determine status
        if hd == 0:
            status = "PASS (perfect)"
        elif accuracy >= 0.95:
            status = "PASS (≥95%)"
        elif accuracy >= 0.90:
            status = "PASS (≥90%)"
        elif accuracy >= 0.80:
            status = "MARGINAL (80-90%)"
        else:
            status = f"FAIL ({accuracy:.0%})"

        return BenchmarkResult(
            circuit=circuit,
            n_qubits=result.total_qubits,
            n_gates=None,  # Could add gate count
            delta=delta,
            max_terms=max_terms,
            backend=backend,
            bitstring=result.bitstring,
            ground_truth=ground_truth,
            hamming_distance=hd,
            accuracy=accuracy,
            n_strong=n_strong,
            n_moderate=n_moderate,
            n_weak=n_weak,
            mean_abs_z=mean_abs_z,
            elapsed_seconds=elapsed,
            status=status,
        )

    except Exception as e:
        return BenchmarkResult(
            circuit=circuit,
            n_qubits=len(ground_truth),
            n_gates=None,
            delta=delta,
            max_terms=max_terms,
            backend=backend,
            bitstring="",
            ground_truth=ground_truth,
            hamming_distance=-1,
            accuracy=0.0,
            n_strong=0,
            n_moderate=0,
            n_weak=0,
            mean_abs_z=0.0,
            elapsed_seconds=0.0,
            status=f"ERROR: {str(e)[:50]}",
        )


def print_results(results: list[BenchmarkResult]):
    """Print benchmark results in a table."""
    print()
    print("=" * 90)
    print("PPS BENCHMARK RESULTS")
    print("=" * 90)
    print(
        f"{'Circuit':8} {'Qubits':>7} {'HD':>4} {'Accuracy':>9} {'Strong':>7} "
        f"{'Mean|Z|':>8} {'Time':>7} {'Status'}"
    )
    print("-" * 90)

    for r in results:
        print(
            f"{r.circuit:8} {r.n_qubits:>7} {r.hamming_distance:>4} "
            f"{r.accuracy:>8.1%} {r.n_strong:>7} {r.mean_abs_z:>8.3f} "
            f"{r.elapsed_seconds:>6.1f}s {r.status}"
        )

    print("-" * 90)

    # Summary
    n_pass = sum(1 for r in results if r.status.startswith("PASS"))
    n_total = len(results)
    print(f"Total: {n_pass}/{n_total} passed")


def main():
    parser = argparse.ArgumentParser(description="PPS Benchmark Suite")
    parser.add_argument(
        "--circuits",
        nargs="+",
        default=["P4", "P5"],
        help="Circuits to benchmark (default: P4 P5)",
    )
    parser.add_argument(
        "--delta",
        type=float,
        default=1e-4,
        help="Truncation threshold (default: 1e-4)",
    )
    parser.add_argument(
        "--max-terms",
        type=int,
        default=1_000_000,
        help="Maximum Pauli terms (default: 1000000)",
    )
    parser.add_argument(
        "--backend",
        choices=["cuda", "numpy", "auto"],
        default="cuda",
        help="Backend to use (default: cuda)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run on all circuits P4-P5",
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Save results to JSON file",
    )

    args = parser.parse_args()

    if args.all:
        circuits = ["P4", "P5"]
    else:
        circuits = args.circuits

    print(f"PPS Benchmark: {', '.join(circuits)}")
    print(f"Parameters: delta={args.delta}, max_terms={args.max_terms}, backend={args.backend}")

    results = []
    for circuit in circuits:
        print(f"\nRunning {circuit}...", end=" ", flush=True)
        result = run_benchmark(
            circuit,
            delta=args.delta,
            max_terms=args.max_terms,
            backend=args.backend,
        )
        results.append(result)
        print(f"HD={result.hamming_distance}, {result.status}")

    print_results(results)

    if args.save:
        save_path = Path(args.save)
        with open(save_path, "w") as f:
            json.dump([asdict(r) for r in results], f, indent=2)
        print(f"\nResults saved to {save_path}")


if __name__ == "__main__":
    main()
