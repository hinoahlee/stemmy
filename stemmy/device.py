"""Compute device selection: DirectML (AMD/Intel/NVIDIA on Windows), CUDA, or CPU."""

from __future__ import annotations

import torch


def dml_device():
    try:
        import torch_directml
    except ImportError:
        return None
    if torch_directml.device_count() == 0:
        return None
    return torch_directml.device(torch_directml.default_device())


def pick_device(pref: str = "auto"):
    """pref: auto | cpu | cuda | dml. Returns (torch device, label)."""
    pref = pref.lower()
    if pref in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda"), f"cuda ({torch.cuda.get_device_name(0)})"
    if pref in ("auto", "dml"):
        dev = dml_device()
        if dev is not None:
            import torch_directml
            return dev, f"directml ({torch_directml.device_name(torch_directml.default_device())})"
        if pref == "dml":
            raise RuntimeError("DirectML requested but torch-directml is not installed or no device found")
    if pref == "cuda":
        raise RuntimeError("CUDA requested but not available")
    return torch.device("cpu"), "cpu"
