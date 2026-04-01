"""
Backend unit tests — run without real ML frameworks by mocking imports.

These tests verify the auto-detection logic and the Backend base class
contract without requiring MLX or TinyGrad to be installed.

Run:
    pytest tests/test_backends.py -v
"""

import sys
import types
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


# ------------------------------------------------------------------ #
# Helpers                                                              #
# ------------------------------------------------------------------ #

def _make_mlx_mock():
    """Build a minimal mlx.core mock that satisfies the MLXBackend."""
    mx = MagicMock()
    mx.array.side_effect = lambda x: np.array(x)
    mx.zeros.side_effect = lambda shape, dtype=None: np.zeros(shape, dtype=np.float16)
    mx.ones.side_effect = lambda shape, dtype=None: np.ones(shape, dtype=np.float16)
    mx.matmul.side_effect = np.matmul
    mx.softmax.side_effect = lambda x, axis=-1: (
        lambda e: e / e.sum(axis=axis, keepdims=True)
    )(np.exp(x - x.max(axis=axis, keepdims=True)))
    mx.mean.side_effect = lambda x, axis=None, keepdims=False: np.mean(x, axis=axis, keepdims=keepdims)
    mx.var.side_effect  = lambda x, axis=None, keepdims=False: np.var(x, axis=axis, keepdims=keepdims)
    mx.sqrt.side_effect = np.sqrt
    mx.rsqrt = MagicMock(side_effect=lambda x: 1.0 / np.sqrt(x))
    mx.sigmoid.side_effect = lambda x: 1.0 / (1.0 + np.exp(-x))
    mx.concatenate.side_effect = lambda tensors, axis=0: np.concatenate(tensors, axis=axis)
    mx.reshape.side_effect = lambda x, shape: np.reshape(x, shape)
    mx.transpose.side_effect = lambda x, axes=None: np.transpose(x, axes)
    mx.split.side_effect = lambda x, n, axis=0: np.array_split(x, n, axis=axis)
    mx.eval.return_value = None
    # dtype stubs
    mx.float16 = np.float16
    mx.float32 = np.float32
    mx.bfloat16 = np.float32
    mx.int32 = np.int32
    mx.int64 = np.int64
    mx.uint32 = np.uint32
    return mx


# ------------------------------------------------------------------ #
# Auto-detection tests                                                 #
# ------------------------------------------------------------------ #

class TestAutoDetection:
    def test_env_override_mlx(self, monkeypatch):
        monkeypatch.setenv("EXO_BACKEND", "mlx")
        from exo_compat.backends.auto import detect_backend_type, BackendType
        assert detect_backend_type() == BackendType.MLX

    def test_env_override_cuda(self, monkeypatch):
        monkeypatch.setenv("EXO_BACKEND", "cuda")
        from exo_compat.backends.auto import detect_backend_type, BackendType
        assert detect_backend_type() == BackendType.TINYGRAD_CUDA

    def test_env_override_cpu(self, monkeypatch):
        monkeypatch.setenv("EXO_BACKEND", "cpu")
        from exo_compat.backends.auto import detect_backend_type, BackendType
        assert detect_backend_type() == BackendType.TINYGRAD_CPU

    def test_env_override_invalid(self, monkeypatch):
        monkeypatch.setenv("EXO_BACKEND", "invalid_backend")
        from exo_compat.backends.auto import detect_backend_type
        with pytest.raises(ValueError, match="Unknown EXO_BACKEND"):
            detect_backend_type()

    def test_apple_silicon_prefers_mlx(self, monkeypatch):
        monkeypatch.delenv("EXO_BACKEND", raising=False)
        with (
            patch("exo_compat.backends.auto._is_apple_silicon", return_value=True),
            patch("exo_compat.backends.auto._can_import", return_value=True),
        ):
            from importlib import reload
            import exo_compat.backends.auto as auto_mod
            reload(auto_mod)
            assert auto_mod.detect_backend_type() == auto_mod.BackendType.MLX

    def test_nvidia_prefers_cuda(self, monkeypatch):
        monkeypatch.delenv("EXO_BACKEND", raising=False)
        with (
            patch("exo_compat.backends.auto._is_apple_silicon", return_value=False),
            patch("exo_compat.backends.auto._has_nvidia_gpu", return_value=True),
            patch("exo_compat.backends.auto._can_import", return_value=True),
        ):
            from importlib import reload
            import exo_compat.backends.auto as auto_mod
            reload(auto_mod)
            assert auto_mod.detect_backend_type() == auto_mod.BackendType.TINYGRAD_CUDA


# ------------------------------------------------------------------ #
# MLX backend (mocked)                                                 #
# ------------------------------------------------------------------ #

class TestMLXBackend:
    @pytest.fixture(autouse=True)
    def patch_mlx(self):
        mx = _make_mlx_mock()
        mlx_pkg = types.ModuleType("mlx")
        mlx_core = mx
        mlx_pkg.core = mlx_core
        with patch.dict(sys.modules, {"mlx": mlx_pkg, "mlx.core": mlx_core}):
            yield mx

    def test_from_to_numpy(self):
        from exo_compat.backends.mlx_backend import MLXBackend
        b = MLXBackend()
        arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float16)
        tensor = b.from_numpy(arr)
        back = b.to_numpy(tensor)
        np.testing.assert_allclose(back, arr)

    def test_zeros_ones(self):
        from exo_compat.backends.mlx_backend import MLXBackend
        b = MLXBackend()
        z = b.zeros((3, 4))
        o = b.ones((3, 4))
        assert b.to_numpy(z).shape == (3, 4)
        assert b.to_numpy(o).shape == (3, 4)

    def test_matmul(self):
        from exo_compat.backends.mlx_backend import MLXBackend
        b = MLXBackend()
        a = b.from_numpy(np.eye(3, dtype=np.float32))
        c = b.matmul(a, a)
        np.testing.assert_allclose(b.to_numpy(c), np.eye(3), atol=1e-5)

    def test_rms_norm(self):
        from exo_compat.backends.mlx_backend import MLXBackend
        b = MLXBackend()
        x = b.from_numpy(np.ones((2, 8), dtype=np.float32))
        w = b.from_numpy(np.ones(8, dtype=np.float32))
        out = b.rms_norm(x, w)
        result = b.to_numpy(out)
        assert result.shape == (2, 8)

    def test_silu(self):
        from exo_compat.backends.mlx_backend import MLXBackend
        b = MLXBackend()
        x = b.from_numpy(np.zeros(4, dtype=np.float32))
        out = b.to_numpy(b.silu(x))
        # silu(0) = 0 * sigmoid(0) = 0.5 * 0 = 0
        np.testing.assert_allclose(out, np.zeros(4), atol=1e-5)

    def test_capabilities(self):
        from exo_compat.backends.mlx_backend import MLXBackend
        b = MLXBackend()
        caps = b.capabilities()
        assert caps.backend_name == "mlx"
        assert caps.vram_bytes == 0   # unified memory


# ------------------------------------------------------------------ #
# Tensor bridge tests (framework-agnostic)                             #
# ------------------------------------------------------------------ #

class TestTensorBridge:
    def test_pack_unpack_roundtrip(self):
        from exo_compat.utils.tensor_bridge import pack_activation, unpack_activation
        original = np.random.randn(2, 10).astype(np.float16)
        packed = pack_activation(original, dtype="float16")
        recovered, dtype = unpack_activation(packed)
        assert dtype == "float16"
        np.testing.assert_allclose(recovered, original, atol=1e-3)

    def test_pack_unpack_float32(self):
        from exo_compat.utils.tensor_bridge import pack_activation, unpack_activation
        original = np.random.randn(4, 8).astype(np.float32)
        packed = pack_activation(original, dtype="float32")
        recovered, dtype = unpack_activation(packed)
        assert dtype == "float32"
        np.testing.assert_allclose(recovered, original, atol=1e-6)

    def test_bad_magic(self):
        from exo_compat.utils.tensor_bridge import unpack_activation
        with pytest.raises(ValueError, match="magic bytes"):
            unpack_activation(b"NOPE" + b"\x00" * 20)

    def test_to_numpy_numpy_passthrough(self):
        from exo_compat.utils.tensor_bridge import to_numpy
        arr = np.array([1.0, 2.0])
        assert to_numpy(arr) is arr


# ------------------------------------------------------------------ #
# Shard scheduler tests                                                #
# ------------------------------------------------------------------ #

class TestShardScheduler:
    def _make_nodes(self, specs: list[tuple[str, int]]):
        from exo_compat.distributed.node import NodeInfo, NodeRole
        nodes = []
        for i, (backend, vram) in enumerate(specs):
            nodes.append(NodeInfo(
                node_id=f"node-{i}",
                role=NodeRole.WORKER,
                host="127.0.0.1",
                port=8765 + i,
                backend_name=backend,
                device_name="test",
                vram_bytes=vram,
            ))
        return nodes

    def test_equal_split(self):
        from exo_compat.distributed.scheduler import ShardScheduler
        nodes = self._make_nodes([("mlx", 0), ("tinygrad_cuda", 0)])
        sched = ShardScheduler(32, nodes)
        total = sum(a.layer_end - a.layer_start for a in sched.assignments)
        assert total == 32

    def test_all_layers_covered(self):
        from exo_compat.distributed.scheduler import ShardScheduler
        nodes = self._make_nodes([("a", 0), ("b", 16 * 1024**3), ("c", 0)])
        sched = ShardScheduler(28, nodes)
        # Verify no gaps
        starts = [a.layer_start for a in sched.assignments]
        ends   = [a.layer_end   for a in sched.assignments]
        assert starts[0] == 0
        assert ends[-1] == 28
        for i in range(len(ends) - 1):
            assert ends[i] == starts[i + 1], "Gap in shard assignment"

    def test_single_node(self):
        from exo_compat.distributed.scheduler import ShardScheduler
        nodes = self._make_nodes([("mlx", 0)])
        sched = ShardScheduler(32, nodes)
        assert len(sched.assignments) == 1
        assert sched.assignments[0].layer_start == 0
        assert sched.assignments[0].layer_end == 32

    def test_no_nodes_raises(self):
        from exo_compat.distributed.scheduler import ShardScheduler
        with pytest.raises(ValueError):
            ShardScheduler(32, [])
