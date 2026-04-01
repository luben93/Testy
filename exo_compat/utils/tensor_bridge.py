"""
Tensor bridge — convert tensors between MLX, TinyGrad, and NumPy.

When passing activations between distributed nodes the data travels as raw
bytes (little-endian float16 by default) to stay framework-agnostic.  The
bridge also handles direct in-process conversions for benchmarks / tests.

Conversion graph
----------------
    MLX array  <──>  NumPy ndarray  <──>  TinyGrad Tensor
                           │
                       raw bytes  (for network transport)
"""

from __future__ import annotations

import io
import struct
from typing import Any

import numpy as np


# ------------------------------------------------------------------ #
# Framework detection (lazy)                                          #
# ------------------------------------------------------------------ #

def _mlx_available() -> bool:
    try:
        import mlx.core  # noqa: F401
        return True
    except ImportError:
        return False


def _tinygrad_available() -> bool:
    try:
        from tinygrad.tensor import Tensor  # noqa: F401
        return True
    except ImportError:
        return False


def _is_mlx(tensor: Any) -> bool:
    if not _mlx_available():
        return False
    import mlx.core as mx
    return isinstance(tensor, mx.array)


def _is_tinygrad(tensor: Any) -> bool:
    if not _tinygrad_available():
        return False
    from tinygrad.tensor import Tensor
    return isinstance(tensor, Tensor)


# ------------------------------------------------------------------ #
# Public helpers                                                       #
# ------------------------------------------------------------------ #

def to_numpy(tensor: Any) -> np.ndarray:
    """
    Convert any supported tensor type to a NumPy array.

    Supported input types
    ---------------------
    - ``mlx.core.array``
    - ``tinygrad.tensor.Tensor``
    - ``numpy.ndarray`` (pass-through)
    - Python list / scalar (via ``np.array``)
    """
    if isinstance(tensor, np.ndarray):
        return tensor
    if _is_mlx(tensor):
        import mlx.core as mx
        mx.eval(tensor)
        return np.array(tensor)
    if _is_tinygrad(tensor):
        return tensor.numpy()
    # Fallback: attempt numpy conversion
    return np.array(tensor)


def from_numpy(array: np.ndarray, backend) -> Any:
    """
    Convert a NumPy array to a native tensor for *backend*.

    Parameters
    ----------
    array:   Source NumPy array.
    backend: An instance of ``exo_compat.backends.base.Backend``.
    """
    return backend.from_numpy(array)


def transfer(tensor: Any, src_backend, dst_backend) -> Any:
    """
    Move a tensor from one backend to another, going through NumPy.

    This is the canonical inter-backend transfer path; it is synchronous
    and involves a host copy.  For distributed transfers use
    ``pack_activation`` / ``unpack_activation`` instead.
    """
    np_arr = to_numpy(tensor)
    return dst_backend.from_numpy(np_arr)


# ------------------------------------------------------------------ #
# Network-safe serialisation                                           #
# ------------------------------------------------------------------ #

_DTYPE_TO_NP = {
    "float16": np.float16,
    "float32": np.float32,
    "bfloat16": np.float32,   # serialise as float32 since NumPy lacks bf16
    "int32": np.int32,
    "int64": np.int64,
}

_HEADER_MAGIC = b"ECMP"   # Exo Compat Micro Protocol
_HEADER_VERSION = 1


def pack_activation(tensor: Any, dtype: str = "float16") -> bytes:
    """
    Serialise a tensor to a compact byte buffer suitable for network transfer.

    Format (little-endian)
    ----------------------
    4 bytes  magic  "ECMP"
    1 byte   version
    1 byte   dtype_len
    N bytes  dtype string
    4 bytes  ndim
    ndim×8   shape (int64)
    data     raw tensor bytes in requested dtype
    """
    arr = to_numpy(tensor).astype(_DTYPE_TO_NP[dtype])
    shape = arr.shape
    ndim = len(shape)
    dtype_bytes = dtype.encode()

    header = (
        _HEADER_MAGIC
        + bytes([_HEADER_VERSION, len(dtype_bytes)])
        + dtype_bytes
        + struct.pack("<I", ndim)
        + struct.pack(f"<{ndim}q", *shape)
    )
    return header + arr.tobytes()


def unpack_activation(data: bytes) -> tuple[np.ndarray, str]:
    """
    Deserialise a byte buffer produced by ``pack_activation``.

    Returns
    -------
    (numpy_array, dtype_string)
    """
    if data[:4] != _HEADER_MAGIC:
        raise ValueError("Invalid magic bytes — not an exo_compat activation packet")

    offset = 4
    version = data[offset]; offset += 1
    if version != _HEADER_VERSION:
        raise ValueError(f"Unsupported packet version {version}")

    dtype_len = data[offset]; offset += 1
    dtype = data[offset:offset + dtype_len].decode(); offset += dtype_len

    (ndim,) = struct.unpack_from("<I", data, offset); offset += 4
    shape = struct.unpack_from(f"<{ndim}q", data, offset)
    offset += ndim * 8

    np_dtype = _DTYPE_TO_NP[dtype]
    arr = np.frombuffer(data[offset:], dtype=np_dtype).reshape(shape)
    return arr, dtype


class TensorBridge:
    """
    Stateful bridge that remembers the source and destination backends.

    Useful when you need to repeatedly transfer tensors between the same pair
    of backends (e.g. between two distributed worker nodes in the same process).
    """

    def __init__(self, src_backend, dst_backend) -> None:
        self.src = src_backend
        self.dst = dst_backend

    def transfer(self, tensor: Any) -> Any:
        """Transfer *tensor* from src to dst backend."""
        return transfer(tensor, self.src, self.dst)

    def pack(self, tensor: Any, dtype: str = "float16") -> bytes:
        """Pack *tensor* to bytes for network transport."""
        return pack_activation(tensor, dtype=dtype)

    def unpack(self, data: bytes) -> Any:
        """Unpack bytes and return a native tensor on the dst backend."""
        arr, _ = unpack_activation(data)
        return self.dst.from_numpy(arr)
