"""
Auto-select the best available backend for the current machine.

Priority order
--------------
1. MLX  — Apple Silicon detected and ``mlx`` importable
2. TinyGrad CUDA  — NVIDIA GPU detected (``nvidia-smi`` present or
                    ``CUDA_VISIBLE_DEVICES`` set) and ``tinygrad`` importable
3. TinyGrad CPU  — Always available if ``tinygrad`` is installed
4. Raise ImportError with install instructions if nothing is available

You can override detection with the ``EXO_BACKEND`` environment variable:
  EXO_BACKEND=mlx          Force MLX
  EXO_BACKEND=cuda         Force TinyGrad + CUDA
  EXO_BACKEND=metal        Force TinyGrad + Metal (Apple, alternative to MLX)
  EXO_BACKEND=cpu          Force TinyGrad + CPU
"""

from __future__ import annotations

import os
import platform
import subprocess
from enum import Enum
from typing import Optional

from exo_compat.backends.base import Backend


class BackendType(str, Enum):
    MLX = "mlx"
    TINYGRAD_CUDA = "cuda"
    TINYGRAD_METAL = "metal"
    TINYGRAD_CPU = "cpu"


def _is_apple_silicon() -> bool:
    """Return True when running on an Apple Silicon Mac."""
    if platform.system() != "Darwin":
        return False
    machine = platform.machine().lower()
    return machine in ("arm64", "aarch64")


def _has_nvidia_gpu() -> bool:
    """Return True if an NVIDIA GPU is visible."""
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") == "-1":
        return False
    try:
        result = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True, text=True, timeout=5,
        )
        return result.returncode == 0 and "GPU" in result.stdout
    except FileNotFoundError:
        return False
    except Exception:
        return False


def _can_import(module: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(module) is not None


def detect_backend_type() -> BackendType:
    """Detect the best backend without constructing it."""
    override = os.environ.get("EXO_BACKEND", "").lower().strip()
    if override:
        _map = {
            "mlx": BackendType.MLX,
            "cuda": BackendType.TINYGRAD_CUDA,
            "metal": BackendType.TINYGRAD_METAL,
            "cpu": BackendType.TINYGRAD_CPU,
        }
        if override not in _map:
            raise ValueError(
                f"Unknown EXO_BACKEND={override!r}. "
                f"Valid values: {list(_map)}"
            )
        return _map[override]

    if _is_apple_silicon() and _can_import("mlx"):
        return BackendType.MLX

    if _has_nvidia_gpu() and _can_import("tinygrad"):
        return BackendType.TINYGRAD_CUDA

    if _is_apple_silicon() and _can_import("tinygrad"):
        return BackendType.TINYGRAD_METAL

    if _can_import("tinygrad"):
        return BackendType.TINYGRAD_CPU

    missing = []
    if _is_apple_silicon():
        missing.append("mlx (pip install mlx)")
    missing.append("tinygrad (pip install tinygrad)")
    raise ImportError(
        "No suitable ML backend found.  Install one of:\n  "
        + "\n  ".join(missing)
    )


def auto_backend(device: Optional[str] = None) -> Backend:
    """
    Construct and return the best available backend.

    Parameters
    ----------
    device:
        Override the device string passed to the backend constructor.
        Usually not needed — the backend picks the right device automatically.

    Returns
    -------
    Backend
        A fully-initialised backend ready for inference.

    Examples
    --------
    >>> backend = auto_backend()
    >>> print(backend.capabilities())
    mlx(Apple M3 Pro, unified)
    """
    btype = detect_backend_type()

    if btype == BackendType.MLX:
        from exo_compat.backends.mlx_backend import MLXBackend
        return MLXBackend(device=device)

    if btype == BackendType.TINYGRAD_CUDA:
        from exo_compat.backends.tinygrad_backend import TinyGradBackend
        return TinyGradBackend(device=device or "CUDA")

    if btype == BackendType.TINYGRAD_METAL:
        from exo_compat.backends.tinygrad_backend import TinyGradBackend
        return TinyGradBackend(device=device or "METAL")

    # CPU fallback
    from exo_compat.backends.tinygrad_backend import TinyGradBackend
    return TinyGradBackend(device=device or "CPU")


def backend_from_type(btype: BackendType, device: Optional[str] = None) -> Backend:
    """Construct a backend of the given type explicitly."""
    if btype == BackendType.MLX:
        from exo_compat.backends.mlx_backend import MLXBackend
        return MLXBackend(device=device)

    tg_device = {
        BackendType.TINYGRAD_CUDA: "CUDA",
        BackendType.TINYGRAD_METAL: "METAL",
        BackendType.TINYGRAD_CPU: "CPU",
    }[btype]
    from exo_compat.backends.tinygrad_backend import TinyGradBackend
    return TinyGradBackend(device=device or tg_device)
