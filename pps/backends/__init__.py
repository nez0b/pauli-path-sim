"""
PPS backends — pluggable Pauli propagation engines.
"""

from pps.backends.base import PPSBackend, PPSResult


def detect_backends():
    """Return dict of available backend instances."""
    backends = {}

    from pps.backends.numpy_backend import NumpyBackend

    nb = NumpyBackend()
    if nb.is_available():
        backends[nb.name] = nb

    try:
        from pps.backends.pauli_prop_backend import PauliPropBackend

        pb = PauliPropBackend()
        if pb.is_available():
            backends[pb.name] = pb
    except Exception:
        pass

    try:
        from pps.backends.cuda_backend import CudaBackend

        cb = CudaBackend()
        if cb.is_available():
            backends[cb.name] = cb
    except Exception:
        pass

    return backends


def get_backend(name="auto"):
    """Get a backend by name, or auto-select the best available."""
    if name == "auto":
        avail = detect_backends()
        if "cuda" in avail:
            return avail["cuda"]
        if "pauli_prop" in avail:
            return avail["pauli_prop"]
        if "numpy" in avail:
            return avail["numpy"]
        raise RuntimeError("No PPS backends available")

    if name == "pauli_prop":
        from pps.backends.pauli_prop_backend import PauliPropBackend

        return PauliPropBackend()
    elif name == "numpy":
        from pps.backends.numpy_backend import NumpyBackend

        return NumpyBackend()
    elif name == "cuda":
        from pps.backends.cuda_backend import CudaBackend

        return CudaBackend()
    else:
        raise ValueError(f"Unknown backend: {name}")


__all__ = ["PPSBackend", "PPSResult", "detect_backends", "get_backend"]
