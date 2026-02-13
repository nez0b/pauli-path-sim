"""
PPS — Pauli-Path Propagation Solver

A standalone package for computing quantum circuit expectation values
using Pauli-path simulation with both Rust-accelerated and pure NumPy backends.
"""

from pps.backends.base import PPSResult
from pps.solver import PPSSolver, SolverResult

__all__ = ["PPSSolver", "SolverResult", "PPSResult"]
