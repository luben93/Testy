"""
exo_compat — MLX / TinyGrad compatibility layer for exo distributed inference.

Supports:
  - Apple M1/M2/M3 via MLX (Metal)
  - NVIDIA GPUs via TinyGrad (CUDA)
  - CPU fallback via TinyGrad

Quick start:
    from exo_compat import InferenceEngine
    engine = InferenceEngine.auto()
    output = await engine.generate("Hello, world!")
"""

from exo_compat.backends.auto import auto_backend, BackendType
from exo_compat.inference.engine import InferenceEngine

__all__ = ["InferenceEngine", "auto_backend", "BackendType"]
__version__ = "0.1.0"
