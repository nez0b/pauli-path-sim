"""
CLI entry point for PPS.

Usage:
    python -m pps solve --circuit P4 --delta 1e-3 --verify
    python -m pps solve --circuit P4 --backend numpy --delta 1e-2 --qubits 0-9
    python -m pps convergence --circuit P4 --qubits 0-9
    python -m pps benchmark --circuits P4 P5 P6
    python -m pps validate --circuit P4 --qubits 0-9
"""

import argparse
import json
import sys

from pps.constants import RESULTS_DIR


def cmd_solve(args):
    """Run PPS solver on a circuit."""
    from pps.solver import PPSSolver

    solver = PPSSolver(
        backend=args.backend,
        convergence=args.convergence,
        cross_validate=args.cross_validate,
        truncation_mode=args.truncation_mode,
    )

    print(f"PPS Solver: {args.circuit} (backend={solver.backend.name})")
    print(
        f"  delta={args.delta}, max_terms={args.max_terms}, "
        f"qubits={args.qubits}, truncation_mode={args.truncation_mode}"
    )

    result = solver.solve(
        circuit_name=args.circuit,
        delta=args.delta,
        qubits=args.qubits,
        max_terms=args.max_terms,
        verify=args.verify,
        truncation_mode=args.truncation_mode,
    )

    # Print results
    print("\nResults:")
    print(f"  Resolved: {result.resolved_count}/{result.total_qubits} qubits")
    print(f"  Bitstring: {result.bitstring}")
    print(f"  Time: {result.total_elapsed:.2f}s")

    if result.hamming_distance is not None:
        print(f"  Hamming distance: {result.hamming_distance}")
        print(f"  Accuracy: {result.accuracy:.1%}")

    # Per-qubit details
    for r in result.qubit_results:
        if r.status == "success":
            print(
                f"    q{r.qubit}: <Z>={r.z_expectation:.6f} "
                f"bit={r.predicted_bit} terms={r.num_terms_final} "
                f"t={r.elapsed:.2f}s"
            )
        else:
            print(f"    q{r.qubit}: ERROR {r.error}")

    # Save results
    if args.output:
        output_path = args.output
    else:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        output_path = str(RESULTS_DIR / f"pps_{args.circuit.lower()}_{solver.backend.name}.json")
    with open(output_path, "w") as f:
        json.dump(result.to_dict(), f, indent=2)
    print(f"\nSaved to: {output_path}")


def cmd_convergence(args):
    """Run convergence testing."""
    from pps.solver import PPSSolver

    solver = PPSSolver(backend=args.backend, truncation_mode=args.truncation_mode)
    print(f"PPS Convergence: {args.circuit} (backend={solver.backend.name})")

    result = solver.solve_with_convergence(
        circuit_name=args.circuit,
        qubits=args.qubits,
        max_terms=args.max_terms,
        truncation_mode=args.truncation_mode,
    )

    print("\nConvergence Results:")
    print(f"  Resolved: {result.resolved_count}/{result.total_qubits}")
    print(f"  Time: {result.total_elapsed:.2f}s")

    if result.convergence:
        converged_count = sum(1 for cr in result.convergence.values() if cr["converged"])
        print(f"  Converged: {converged_count}/{len(result.convergence)}")

        for q, cr in sorted(result.convergence.items()):
            status = "CONV" if cr["converged"] else "----"
            bit = cr["predicted_bit"]
            vals = [f"{v:.4f}" if v is not None else "None" for v in cr["z_values"]]
            print(f"    q{q}: [{status}] bit={bit} Z={', '.join(vals)}")

    # Save
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = str(RESULTS_DIR / f"pps_convergence_{args.circuit.lower()}.json")
    with open(output_path, "w") as f:
        json.dump(result.to_dict(), f, indent=2)
    print(f"\nSaved to: {output_path}")


def cmd_validate(args):
    """Cross-validate backends on a circuit."""
    from pps.backends import detect_backends
    from pps.circuit_prep import load_circuit, parse_qubit_range
    from pps.constants import GROUND_TRUTH
    from pps.cross_validation import cross_validate, cross_validate_report

    backends_dict = detect_backends()
    if len(backends_dict) < 2:
        print("ERROR: Need at least 2 backends for cross-validation.")
        print(f"  Available: {list(backends_dict.keys())}")
        sys.exit(1)

    backends = list(backends_dict.values())
    print(f"PPS Cross-Validation: {args.circuit}")
    print(f"  Backends: {[b.name for b in backends]}")

    qc = load_circuit(args.circuit)
    qubits = parse_qubit_range(args.qubits, qc.num_qubits)

    results = cross_validate(
        backends,
        qc,
        qubits,
        delta=args.delta,
        max_terms=args.max_terms,
        truncation_mode=args.truncation_mode,
    )

    gt = GROUND_TRUTH.get(args.circuit)
    report = cross_validate_report(results, gt)

    print("\nResults:")
    print(
        f"  Agreement rate: {report['agreement_rate']:.1%} "
        f"({report['signs_agree']}/{report['total_qubits']})"
    )

    if gt:
        print(f"  Accuracy vs ground truth: {report.get('accuracy', 0):.1%}")

    for r in results:
        status = "AGREE" if r.signs_agree else "DISAGREE"
        z_vals = {
            name: f"{res.z_expectation:.4f}"
            for name, res in r.backend_results.items()
            if res.status == "success"
        }
        print(f"    q{r.qubit}: [{status}] bit={r.predicted_bit} {z_vals}")

    # Save
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report["per_qubit"] = [r.to_dict() for r in results]
    output_path = str(RESULTS_DIR / f"pps_validate_{args.circuit.lower()}.json")
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved to: {output_path}")


def cmd_benchmark(args):
    """Run benchmark suite."""
    from pps.benchmark import run_benchmark

    run_benchmark(
        circuits=args.circuits,
        backend_name=args.backend,
        deltas=[float(d) for d in args.deltas],
        max_terms=args.max_terms,
        truncation_mode=args.truncation_mode,
    )


def main():
    parser = argparse.ArgumentParser(
        prog="pps",
        description="Pauli-Path Propagation Solver",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # solve
    p_solve = subparsers.add_parser("solve", help="Solve a circuit")
    p_solve.add_argument("--circuit", required=True, help="Circuit name (P4, P5) or QASM path")
    p_solve.add_argument("--delta", type=float, default=1e-3)
    p_solve.add_argument("--max-terms", type=int, default=1_000_000)
    p_solve.add_argument("--qubits", type=str, default="all")
    p_solve.add_argument(
        "--backend", type=str, default="auto", choices=["auto", "pauli_prop", "numpy", "cuda"]
    )
    p_solve.add_argument("--verify", action="store_true")
    p_solve.add_argument("--convergence", action="store_true")
    p_solve.add_argument("--cross-validate", action="store_true")
    p_solve.add_argument(
        "--truncation-mode",
        type=str,
        default="absolute",
        choices=["absolute", "relative"],
        help="'absolute' (default) or 'relative' (HQAP-style delta*||O||_1)",
    )
    p_solve.add_argument("--output", type=str, default=None)

    # convergence
    p_conv = subparsers.add_parser("convergence", help="Run convergence testing")
    p_conv.add_argument("--circuit", required=True)
    p_conv.add_argument("--qubits", type=str, default="all")
    p_conv.add_argument("--max-terms", type=int, default=1_000_000)
    p_conv.add_argument(
        "--backend", type=str, default="auto", choices=["auto", "pauli_prop", "numpy", "cuda"]
    )
    p_conv.add_argument(
        "--truncation-mode",
        type=str,
        default="absolute",
        choices=["absolute", "relative"],
        help="'absolute' (default) or 'relative' (HQAP-style)",
    )

    # validate
    p_val = subparsers.add_parser("validate", help="Cross-validate backends")
    p_val.add_argument("--circuit", required=True)
    p_val.add_argument("--qubits", type=str, default="0-9")
    p_val.add_argument("--delta", type=float, default=1e-2)
    p_val.add_argument("--max-terms", type=int, default=1_000_000)
    p_val.add_argument(
        "--truncation-mode",
        type=str,
        default="absolute",
        choices=["absolute", "relative"],
        help="'absolute' (default) or 'relative' (HQAP-style)",
    )

    # benchmark
    p_bench = subparsers.add_parser("benchmark", help="Run benchmark suite")
    p_bench.add_argument("--circuits", nargs="+", default=["P4", "P5"])
    p_bench.add_argument(
        "--backend", type=str, default="auto", choices=["auto", "pauli_prop", "numpy", "cuda"]
    )
    p_bench.add_argument("--deltas", nargs="+", default=["1e-2", "1e-3"])
    p_bench.add_argument("--max-terms", type=int, default=1_000_000)
    p_bench.add_argument(
        "--truncation-mode",
        type=str,
        default="absolute",
        choices=["absolute", "relative"],
        help="'absolute' (default) or 'relative' (HQAP-style)",
    )

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    commands = {
        "solve": cmd_solve,
        "convergence": cmd_convergence,
        "validate": cmd_validate,
        "benchmark": cmd_benchmark,
    }
    commands[args.command](args)
