"""
MLX backend — Apple M1 / M2 / M3 (Metal GPU via unified memory).

MLX tensors live in unified memory shared between CPU and GPU; there is
no explicit host↔device copy.  Operations are lazy-evaluated and flushed
with ``mx.eval()``.
"""

from __future__ import annotations

import importlib
from typing import Any, Optional

import numpy as np

from exo_compat.backends.base import Backend, BackendCapabilities


def _require_mlx():
    try:
        import mlx.core as mx
        return mx
    except ImportError:
        raise RuntimeError(
            "MLX is not installed.  Install it with:  pip install mlx"
        )


_DTYPE_MAP = {
    "float32": None,   # filled in after import
    "float16": None,
    "bfloat16": None,
    "int32": None,
    "int64": None,
    "uint32": None,
}


def _build_dtype_map(mx):
    return {
        "float32": mx.float32,
        "float16": mx.float16,
        "bfloat16": mx.bfloat16,
        "int32": mx.int32,
        "int64": mx.int64,
        "uint32": mx.uint32,
    }


class MLXBackend(Backend):
    """
    Inference backend for Apple Silicon Macs using Apple's MLX framework.

    MLX uses a lazy execution model — operations are queued and only
    materialised when ``mx.eval()`` is called or a value is read back to
    Python.  Call ``backend.synchronize()`` to force evaluation.
    """

    def __init__(self, device: Optional[str] = None) -> None:
        self._mx = _require_mlx()
        self._dtype_map = _build_dtype_map(self._mx)
        # MLX only exposes one device (the Apple GPU); ``device`` is ignored.
        self._device = "gpu"

    # ------------------------------------------------------------------ #
    # Life-cycle                                                           #
    # ------------------------------------------------------------------ #

    def capabilities(self) -> BackendCapabilities:
        mx = self._mx
        try:
            import subprocess
            result = subprocess.run(
                ["system_profiler", "SPHardwareDataType"],
                capture_output=True, text=True, timeout=5,
            )
            device_name = "Apple Silicon"
            for line in result.stdout.splitlines():
                if "Chip" in line or "Processor" in line:
                    device_name = line.split(":")[-1].strip()
                    break
        except Exception:
            device_name = "Apple Silicon"

        return BackendCapabilities(
            backend_name="mlx",
            device_name=device_name,
            vram_bytes=0,           # unified memory — no dedicated VRAM
            supports_bf16=True,
            supports_fp16=True,
            supports_fp32=True,
        )

    # ------------------------------------------------------------------ #
    # Tensor creation                                                      #
    # ------------------------------------------------------------------ #

    def from_numpy(self, array: np.ndarray) -> Any:
        return self._mx.array(array)

    def to_numpy(self, tensor: Any) -> np.ndarray:
        self._mx.eval(tensor)
        return np.array(tensor)

    def zeros(self, shape: tuple[int, ...], dtype: str = "float16") -> Any:
        mx = self._mx
        return mx.zeros(shape, dtype=self._dtype_map[dtype])

    def ones(self, shape: tuple[int, ...], dtype: str = "float16") -> Any:
        mx = self._mx
        return mx.ones(shape, dtype=self._dtype_map[dtype])

    # ------------------------------------------------------------------ #
    # Core operations                                                      #
    # ------------------------------------------------------------------ #

    def matmul(self, a: Any, b: Any) -> Any:
        return self._mx.matmul(a, b)

    def softmax(self, x: Any, axis: int = -1) -> Any:
        return self._mx.softmax(x, axis=axis)

    def layer_norm(
        self,
        x: Any,
        weight: Any,
        bias: Optional[Any],
        eps: float = 1e-5,
    ) -> Any:
        mx = self._mx
        mean = mx.mean(x, axis=-1, keepdims=True)
        var = mx.var(x, axis=-1, keepdims=True)
        x_norm = (x - mean) / mx.sqrt(var + eps)
        out = x_norm * weight
        if bias is not None:
            out = out + bias
        return out

    def rms_norm(self, x: Any, weight: Any, eps: float = 1e-6) -> Any:
        mx = self._mx
        norm = x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps)
        return norm * weight

    def embedding_lookup(self, weight: Any, ids: Any) -> Any:
        return weight[ids]

    def silu(self, x: Any) -> Any:
        mx = self._mx
        return x * mx.sigmoid(x)

    def mul(self, a: Any, b: Any) -> Any:
        return a * b

    def add(self, a: Any, b: Any) -> Any:
        return a + b

    def concatenate(self, tensors: list[Any], axis: int) -> Any:
        return self._mx.concatenate(tensors, axis=axis)

    def reshape(self, x: Any, shape: tuple[int, ...]) -> Any:
        return self._mx.reshape(x, shape)

    def transpose(self, x: Any, axes: Optional[tuple[int, ...]] = None) -> Any:
        if axes is None:
            return self._mx.transpose(x)
        return self._mx.transpose(x, axes)

    def split(self, x: Any, n: int, axis: int) -> list[Any]:
        mx = self._mx
        return mx.split(x, n, axis=axis)

    def repeat(self, x: Any, repeats: int, axis: int) -> Any:
        return self._mx.repeat(x, repeats, axis=axis)

    def causal_mask(self, seq_len: int, past_len: int, dtype: str = "float16") -> Any:
        mx = self._mx
        # Shape: (1, 1, seq_len, past_len + seq_len)
        total = past_len + seq_len
        mask = mx.full((seq_len, total), -1e9)
        # Allow attending to past positions and causal future within current seq
        for i in range(seq_len):
            allowed = past_len + i + 1
            # Zero out positions up to (and including) current position
            indices = mx.arange(allowed)
            # Use a where-based approach
        # Simpler: create via numpy and convert
        import numpy as _np
        np_mask = _np.full((1, 1, seq_len, total), -1e9, dtype=_np.float32)
        for i in range(seq_len):
            np_mask[0, 0, i, :past_len + i + 1] = 0.0
        return self.from_numpy(np_mask.astype(_np.float16 if dtype == "float16"
                                              else _np.float32))

    # ------------------------------------------------------------------ #
    # Model weights                                                        #
    # ------------------------------------------------------------------ #

    def load_weight(self, data: bytes, dtype: str, shape: tuple[int, ...]) -> Any:
        np_dtype = np.dtype(dtype)
        arr = np.frombuffer(data, dtype=np_dtype).reshape(shape)
        return self.from_numpy(arr)

    # ------------------------------------------------------------------ #
    # Synchronisation                                                      #
    # ------------------------------------------------------------------ #

    def synchronize(self) -> None:
        self._mx.eval()

    # ------------------------------------------------------------------ #
    # MLX-specific helpers                                                 #
    # ------------------------------------------------------------------ #

    def attention(
        self,
        q: Any,
        k: Any,
        v: Any,
        scale: float,
        mask: Optional[Any] = None,
    ) -> Any:
        """
        Scaled dot-product attention.

        Shapes: (batch, heads, seq, head_dim)
        """
        mx = self._mx
        scores = mx.matmul(q, mx.transpose(k, (0, 1, 3, 2))) * scale
        if mask is not None:
            scores = scores + mask
        weights = mx.softmax(scores, axis=-1)
        return mx.matmul(weights, v)
