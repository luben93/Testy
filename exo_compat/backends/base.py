"""
Abstract base class for compute backends.

All backends expose the same tensor and model interface so the inference
engine and distributed scheduler can work with any hardware transparently.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class BackendCapabilities:
    """Hardware capabilities reported by a backend."""
    backend_name: str           # "mlx", "tinygrad_cuda", "tinygrad_cpu"
    device_name: str            # Human-readable device label
    vram_bytes: int             # 0 if unknown / unified memory
    supports_bf16: bool = True
    supports_fp16: bool = True
    supports_fp32: bool = True
    extra: dict = field(default_factory=dict)

    def __str__(self) -> str:
        vram = f"{self.vram_bytes // (1024**3)} GB" if self.vram_bytes else "unified"
        return f"{self.backend_name}({self.device_name}, {vram})"


class Backend(abc.ABC):
    """
    Common interface every compute backend must implement.

    Tensor convention
    -----------------
    All public methods accept and return **native** tensors for that backend.
    Use ``exo_compat.utils.tensor_bridge`` to convert between frameworks.

    Shape convention
    ----------------
    (batch, seq_len, hidden) for activations; standard weight shapes.
    """

    # ------------------------------------------------------------------ #
    # Life-cycle                                                           #
    # ------------------------------------------------------------------ #

    @abc.abstractmethod
    def __init__(self, device: Optional[str] = None) -> None:
        """
        Parameters
        ----------
        device:
            Backend-specific device string, e.g. ``"cuda:0"``, ``"gpu"``.
            ``None`` picks the default device for the backend.
        """

    @abc.abstractmethod
    def capabilities(self) -> BackendCapabilities:
        """Return static hardware capabilities."""

    # ------------------------------------------------------------------ #
    # Tensor creation                                                      #
    # ------------------------------------------------------------------ #

    @abc.abstractmethod
    def from_numpy(self, array) -> Any:
        """Convert a ``numpy.ndarray`` to a native tensor."""

    @abc.abstractmethod
    def to_numpy(self, tensor: Any):
        """Convert a native tensor to ``numpy.ndarray``."""

    @abc.abstractmethod
    def zeros(self, shape: tuple[int, ...], dtype: str = "float16") -> Any:
        """Allocate a zero tensor. ``dtype`` is a NumPy dtype string."""

    @abc.abstractmethod
    def ones(self, shape: tuple[int, ...], dtype: str = "float16") -> Any:
        """Allocate a ones tensor."""

    # ------------------------------------------------------------------ #
    # Core operations needed for transformer inference                    #
    # ------------------------------------------------------------------ #

    @abc.abstractmethod
    def matmul(self, a: Any, b: Any) -> Any:
        """Matrix multiplication (supports batched)."""

    @abc.abstractmethod
    def softmax(self, x: Any, axis: int = -1) -> Any:
        """Softmax along ``axis``."""

    @abc.abstractmethod
    def layer_norm(self, x: Any, weight: Any, bias: Optional[Any], eps: float = 1e-5) -> Any:
        """Layer normalisation."""

    @abc.abstractmethod
    def rms_norm(self, x: Any, weight: Any, eps: float = 1e-6) -> Any:
        """RMS normalisation (used by LLaMA)."""

    @abc.abstractmethod
    def embedding_lookup(self, weight: Any, ids: Any) -> Any:
        """Token embedding lookup. ``ids`` is an integer tensor."""

    @abc.abstractmethod
    def silu(self, x: Any) -> Any:
        """SiLU / Swish activation."""

    @abc.abstractmethod
    def mul(self, a: Any, b: Any) -> Any:
        """Element-wise multiplication."""

    @abc.abstractmethod
    def add(self, a: Any, b: Any) -> Any:
        """Element-wise addition."""

    @abc.abstractmethod
    def concatenate(self, tensors: list[Any], axis: int) -> Any:
        """Concatenate tensors along ``axis``."""

    @abc.abstractmethod
    def reshape(self, x: Any, shape: tuple[int, ...]) -> Any:
        """Return a tensor with the given shape (zero-copy if possible)."""

    @abc.abstractmethod
    def transpose(self, x: Any, axes: Optional[tuple[int, ...]] = None) -> Any:
        """Permute tensor dimensions."""

    @abc.abstractmethod
    def split(self, x: Any, n: int, axis: int) -> list[Any]:
        """Split ``x`` into ``n`` equal chunks along ``axis``."""

    # ------------------------------------------------------------------ #
    # Model weights                                                        #
    # ------------------------------------------------------------------ #

    @abc.abstractmethod
    def load_weight(self, data: bytes, dtype: str, shape: tuple[int, ...]) -> Any:
        """
        Deserialise raw weight bytes (little-endian float) into a native tensor.
        Used by the model loader to push weights onto the device.
        """

    # ------------------------------------------------------------------ #
    # Synchronisation                                                      #
    # ------------------------------------------------------------------ #

    @abc.abstractmethod
    def repeat(self, x: Any, repeats: int, axis: int) -> Any:
        """
        Repeat tensor *repeats* times along *axis*.
        Used to expand GQA key/value heads to match query head count.
        """

    @abc.abstractmethod
    def causal_mask(self, seq_len: int, past_len: int, dtype: str = "float16") -> Any:
        """
        Return an additive causal mask of shape ``(1, 1, seq_len, seq_len+past_len)``.
        Unmasked positions are 0.0; masked positions are -1e9.
        """

    def synchronize(self) -> None:
        """
        Block until all queued kernels have finished.
        Default is a no-op for backends that execute eagerly.
        """
