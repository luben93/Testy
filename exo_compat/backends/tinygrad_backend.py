"""
TinyGrad backend — NVIDIA (CUDA), AMD (HIP/ROCm), or CPU fallback.

TinyGrad selects the compute device via the ``TINYGRAD_DEVICE`` environment
variable **or** by setting ``Device.DEFAULT`` before the first operation.

Device strings understood by TinyGrad:
  CUDA   — NVIDIA GPU via CUDA
  GPU    — OpenCL (cross-vendor)
  METAL  — Apple Metal (alternative to MLX)
  CPU    — Pure Python / NumPy CPU
"""

from __future__ import annotations

import os
from typing import Any, Optional

import numpy as np

from exo_compat.backends.base import Backend, BackendCapabilities


def _require_tinygrad():
    try:
        from tinygrad.tensor import Tensor
        from tinygrad.device import Device
        import tinygrad.nn.optim  # noqa: F401 — ensure full init
        return Tensor, Device
    except ImportError:
        raise RuntimeError(
            "TinyGrad is not installed.  Install it with:  pip install tinygrad"
        )


_NP_DTYPE_MAP = {
    "float32": np.float32,
    "float16": np.float16,
    "bfloat16": np.float32,   # TinyGrad converts internally
    "int32": np.int32,
    "int64": np.int64,
    "uint32": np.uint32,
}


class TinyGradBackend(Backend):
    """
    Inference backend powered by TinyGrad.

    By default targets CUDA (NVIDIA).  Pass ``device="CPU"`` for CPU-only
    testing, or ``device="METAL"`` to use Apple Metal instead of MLX.

    TinyGrad uses lazy evaluation; tensors are not realised until ``.numpy()``
    is called or a backward pass is triggered.
    """

    def __init__(self, device: Optional[str] = None) -> None:
        Tensor, Device = _require_tinygrad()
        self._Tensor = Tensor
        self._Device = Device

        if device is not None:
            Device.DEFAULT = device.upper()
        # Surface the chosen device for reporting
        self._device: str = Device.DEFAULT

    # ------------------------------------------------------------------ #
    # Life-cycle                                                           #
    # ------------------------------------------------------------------ #

    def capabilities(self) -> BackendCapabilities:
        device = self._device
        vram = 0
        device_name = device

        if device == "CUDA":
            try:
                import subprocess
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=name,memory.total",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5,
                )
                if result.returncode == 0:
                    line = result.stdout.strip().splitlines()[0]
                    parts = line.split(",")
                    device_name = parts[0].strip()
                    vram = int(parts[1].strip()) * 1024 * 1024  # MiB → bytes
            except Exception:
                pass

        return BackendCapabilities(
            backend_name=f"tinygrad_{device.lower()}",
            device_name=device_name,
            vram_bytes=vram,
            supports_bf16=(device == "CUDA"),  # BF16 only on Ampere+
            supports_fp16=True,
            supports_fp32=True,
        )

    # ------------------------------------------------------------------ #
    # Tensor creation                                                      #
    # ------------------------------------------------------------------ #

    def from_numpy(self, array: np.ndarray) -> Any:
        return self._Tensor(array).to(self._device)

    def to_numpy(self, tensor: Any) -> np.ndarray:
        return tensor.numpy()

    def zeros(self, shape: tuple[int, ...], dtype: str = "float16") -> Any:
        np_arr = np.zeros(shape, dtype=_NP_DTYPE_MAP[dtype])
        return self.from_numpy(np_arr)

    def ones(self, shape: tuple[int, ...], dtype: str = "float16") -> Any:
        np_arr = np.ones(shape, dtype=_NP_DTYPE_MAP[dtype])
        return self.from_numpy(np_arr)

    # ------------------------------------------------------------------ #
    # Core operations                                                      #
    # ------------------------------------------------------------------ #

    def matmul(self, a: Any, b: Any) -> Any:
        return a.matmul(b)

    def softmax(self, x: Any, axis: int = -1) -> Any:
        return x.softmax(axis)

    def layer_norm(
        self,
        x: Any,
        weight: Any,
        bias: Optional[Any],
        eps: float = 1e-5,
    ) -> Any:
        mean = x.mean(axis=-1, keepdim=True)
        var = ((x - mean) ** 2).mean(axis=-1, keepdim=True)
        x_norm = (x - mean) / (var + eps).sqrt()
        out = x_norm * weight
        if bias is not None:
            out = out + bias
        return out

    def rms_norm(self, x: Any, weight: Any, eps: float = 1e-6) -> Any:
        norm = x * ((x * x).mean(axis=-1, keepdim=True) + eps).rsqrt()
        return norm * weight

    def embedding_lookup(self, weight: Any, ids: Any) -> Any:
        # TinyGrad supports integer-index gather
        return weight[ids]

    def silu(self, x: Any) -> Any:
        return x.silu()

    def mul(self, a: Any, b: Any) -> Any:
        return a * b

    def add(self, a: Any, b: Any) -> Any:
        return a + b

    def concatenate(self, tensors: list[Any], axis: int) -> Any:
        return self._Tensor.cat(*tensors, dim=axis)

    def reshape(self, x: Any, shape: tuple[int, ...]) -> Any:
        return x.reshape(shape)

    def transpose(self, x: Any, axes: Optional[tuple[int, ...]] = None) -> Any:
        if axes is None:
            return x.T
        return x.permute(axes)

    def split(self, x: Any, n: int, axis: int) -> list[Any]:
        return x.chunk(n, dim=axis)

    def repeat(self, x: Any, repeats: int, axis: int) -> Any:
        # Build repeat shape: 1 everywhere except axis → repeats
        reps = [1] * len(x.shape)
        reps[axis] = repeats
        return x.repeat(reps)

    def causal_mask(self, seq_len: int, past_len: int, dtype: str = "float16") -> Any:
        import numpy as _np
        total = past_len + seq_len
        np_mask = _np.full((1, 1, seq_len, total), -1e9, dtype=_np.float32)
        for i in range(seq_len):
            np_mask[0, 0, i, :past_len + i + 1] = 0.0
        np_dtype = _np.float16 if dtype == "float16" else _np.float32
        return self.from_numpy(np_mask.astype(np_dtype))

    # ------------------------------------------------------------------ #
    # Model weights                                                        #
    # ------------------------------------------------------------------ #

    def load_weight(self, data: bytes, dtype: str, shape: tuple[int, ...]) -> Any:
        np_dtype = _NP_DTYPE_MAP.get(dtype, np.float32)
        arr = np.frombuffer(data, dtype=np_dtype).reshape(shape)
        return self.from_numpy(arr)

    # ------------------------------------------------------------------ #
    # Synchronisation                                                      #
    # ------------------------------------------------------------------ #

    def synchronize(self) -> None:
        # Force realisation of any pending lazy ops by calling realize on
        # a no-op — TinyGrad does not expose an explicit sync primitive.
        # In practice, .numpy() on any tensor flushes the queue.
        pass

    # ------------------------------------------------------------------ #
    # TinyGrad-specific helpers                                            #
    # ------------------------------------------------------------------ #

    def attention(
        self,
        q: Any,
        k: Any,
        v: Any,
        scale: float,
        mask: Optional[Any] = None,
    ) -> Any:
        """Scaled dot-product attention. Shapes: (batch, heads, seq, head_dim)."""
        scores = q.matmul(k.transpose(-2, -1)) * scale
        if mask is not None:
            scores = scores + mask
        weights = scores.softmax(-1)
        return weights.matmul(v)
