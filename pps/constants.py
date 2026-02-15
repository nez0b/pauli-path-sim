"""
Single source of truth for circuit metadata, ground truth bitstrings,
and default PPS parameters.
"""

from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────
CIRCUIT_DIR = Path(__file__).parent.parent / "hackathon"
RESULTS_DIR = Path(__file__).parent.parent / "results"

# ── Ground truth bitstrings (verified via MPS/statevector) ───────────
GROUND_TRUTH = {
    "P3": "100010101100001101111100011100",  # 30 qubits
    "P4": "0110101000010111001100100001010001101101",  # 40 qubits
    "P5": "01111111000111101000000111010101010000100100010110",  # 50 qubits
}

# ── QASM circuit filenames (in hackathon/ folder) ────────────────────
CIRCUIT_FILES = {
    "P3": "P3_tiny_ripple.qasm",
    "P4": "P4_gentle_mound.qasm",
    "P5": "P5_soft_rise.qasm",
}

# ── Default delta (truncation threshold) schedule ────────────────────
DEFAULT_DELTAS = [3.2e-3, 1.6e-3, 8e-4, 4e-4, 2e-4, 1e-4, 5e-5, 2.5e-5]
