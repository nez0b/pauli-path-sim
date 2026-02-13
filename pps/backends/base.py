"""
Base classes and data structures for PPS backends.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PPSResult:
    """Result of computing <Z_i> for a single qubit."""

    qubit: int
    status: str  # "success" or "error"
    z_expectation: float = 0.0
    predicted_bit: str = "?"
    num_terms_final: int = 0
    max_num_terms: int = 0
    surviving_weight: float = 0.0
    elapsed: float = 0.0
    delta: float = 0.0
    truncation_mode: str = "absolute"
    max_terms: int = 0
    error: Optional[str] = None
    backend_name: str = ""
    metadata: dict = field(default_factory=dict)

    def to_dict(self):
        """Convert to JSON-serializable dict."""
        d = {
            "qubit": self.qubit,
            "status": self.status,
            "z_expectation": self.z_expectation,
            "predicted_bit": self.predicted_bit,
            "num_terms_final": self.num_terms_final,
            "max_num_terms": self.max_num_terms,
            "surviving_weight": self.surviving_weight,
            "elapsed": self.elapsed,
            "delta": self.delta,
            "truncation_mode": self.truncation_mode,
            "max_terms": self.max_terms,
            "backend_name": self.backend_name,
        }
        if self.error:
            d["error"] = self.error
        if self.metadata:
            d["metadata"] = self.metadata
        return d


class PPSBackend(ABC):
    """Abstract base class for PPS backends."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Backend identifier string."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this backend's dependencies are installed."""
        ...

    @abstractmethod
    def compute_z_expectation(
        self, qc, qubit_idx, delta=1e-3, max_terms=1_000_000, truncation_mode="absolute"
    ) -> PPSResult:
        """
        Compute <Z_i> expectation value for a single qubit.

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
            "absolute" (default): discard terms with |c| < delta.
            "relative" (HQAP-style): discard terms with |c| < delta * L1_norm(O_k).

        Returns
        -------
        PPSResult
        """
        ...
