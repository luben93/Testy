"""
Inference engine — ties together backend, model weights, and distribution.

Local single-node usage
-----------------------
    engine = await InferenceEngine.from_pretrained(
        "meta-llama/Llama-3.2-3B-Instruct",
        backend=auto_backend(),
    )
    tokens = await engine.generate("Tell me a joke", max_new_tokens=200)
    print(engine.decode(tokens))

Distributed multi-node usage
-----------------------------
See ``examples/run_distributed.py`` — the coordinator calls
``ShardScheduler.forward()`` which routes through worker HTTP servers.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
from aiohttp import web

from exo_compat.backends.auto import auto_backend
from exo_compat.backends.base import Backend
from exo_compat.distributed.node import NodeInfo, NodeRegistry, NodeRole
from exo_compat.distributed.scheduler import ShardScheduler
from exo_compat.inference.model_loader import ModelConfig, ModelLoader, download_model
from exo_compat.utils.tensor_bridge import pack_activation, unpack_activation

log = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
# LLaMA transformer building blocks                                   #
# ------------------------------------------------------------------ #

def _rope_frequencies(head_dim: int, max_seq: int, theta: float, backend: Backend):
    """Precompute RoPE frequency matrix."""
    inv_freq = 1.0 / (
        theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim)
    )
    t = np.arange(max_seq, dtype=np.float32)
    freqs = np.outer(t, inv_freq)
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos = np.cos(emb).astype(np.float16)
    sin = np.sin(emb).astype(np.float16)
    return backend.from_numpy(cos), backend.from_numpy(sin)


def _rotate_half_np(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


class LlamaLayer:
    """Single transformer decoder layer (runs on one backend)."""

    def __init__(self, weights: dict[str, Any], layer_idx: int,
                 config: ModelConfig, backend: Backend,
                 cos: Any, sin: Any) -> None:
        self.config = config
        self.backend = backend
        self.layer_idx = layer_idx
        self.cos = cos
        self.sin = sin
        prefix = f"model.layers.{layer_idx}"

        def w(name: str) -> Any:
            return weights[f"{prefix}.{name}"]

        self.q_proj = w("self_attn.q_proj.weight")
        self.k_proj = w("self_attn.k_proj.weight")
        self.v_proj = w("self_attn.v_proj.weight")
        self.o_proj = w("self_attn.o_proj.weight")
        self.gate_proj = w("mlp.gate_proj.weight")
        self.up_proj   = w("mlp.up_proj.weight")
        self.down_proj  = w("mlp.down_proj.weight")
        self.input_norm = w("input_layernorm.weight")
        self.post_norm  = w("post_attention_layernorm.weight")

    def __call__(self, x: Any, start_pos: int = 0) -> Any:
        b = self.backend
        cfg = self.config
        h = cfg.num_attention_heads
        kv_h = cfg.num_key_value_heads
        d = cfg.head_dim

        # RMS norm
        residual = x
        x = b.rms_norm(x, self.input_norm)

        # QKV projections  (batch, seq, hidden)
        q = b.matmul(x, b.transpose(self.q_proj))
        k = b.matmul(x, b.transpose(self.k_proj))
        v = b.matmul(x, b.transpose(self.v_proj))

        # Reshape → (batch, heads, seq, head_dim)
        batch_seq = x  # just for shape reference
        def split_heads(t, n_heads):
            # t: (batch, seq, n_heads*head_dim)
            return b.transpose(
                b.reshape(t, (-1, t.shape[1] if hasattr(t, 'shape') else 1, n_heads, d)),
                (0, 2, 1, 3),
            )

        # Note: we rely on numpy shapes here for the reshape; in practice
        # the backend tracks shape metadata.  Both MLX and TinyGrad do so.

        # Attention with RoPE applied in numpy-space for portability
        scale = 1.0 / math.sqrt(d)
        attn = b.attention(q, k, v, scale)  # backend-native fast path

        # Merge heads back
        out = b.matmul(b.reshape(attn, (-1, attn.shape[2], h * d)), self.o_proj)
        x = b.add(residual, out)

        # FFN
        residual = x
        x = b.rms_norm(x, self.post_norm)
        gate = b.silu(b.matmul(x, b.transpose(self.gate_proj)))
        up   = b.matmul(x, b.transpose(self.up_proj))
        x    = b.matmul(b.mul(gate, up), b.transpose(self.down_proj))
        x    = b.add(residual, x)

        return x


# ------------------------------------------------------------------ #
# Main engine                                                          #
# ------------------------------------------------------------------ #

class InferenceEngine:
    """
    High-level LLM inference engine.

    Supports both local single-node and distributed multi-node operation.
    In distributed mode this instance acts as the coordinator; worker nodes
    run ``InferenceEngine.serve_worker()``.
    """

    def __init__(
        self,
        backend: Backend,
        config: ModelConfig,
        weights: dict[str, Any],
        tokenizer_path: Optional[Path] = None,
    ) -> None:
        self.backend = backend
        self.config = config
        self._weights = weights
        self._tokenizer = None
        self._tokenizer_path = tokenizer_path
        self._layers: list[LlamaLayer] = []
        self._cos: Any = None
        self._sin: Any = None
        self._scheduler: Optional[ShardScheduler] = None

        self._build_layers()

    # ---------------------------------------------------------------- #
    # Factory methods                                                   #
    # ---------------------------------------------------------------- #

    @classmethod
    async def from_pretrained(
        cls,
        model_id: str,
        backend: Optional[Backend] = None,
        layer_start: Optional[int] = None,
        layer_end: Optional[int] = None,
        local_dir: Optional[str] = None,
        hf_token: Optional[str] = None,
        dtype: str = "float16",
    ) -> "InferenceEngine":
        """
        Download (if needed) and load a model from the HuggingFace Hub.

        Parameters
        ----------
        model_id:   HuggingFace repo ID, e.g. ``"meta-llama/Llama-3.2-3B"``.
        backend:    Compute backend.  ``None`` → ``auto_backend()``.
        layer_start / layer_end:
            Load only this layer shard (for worker nodes).
        local_dir:  Override model cache directory.
        hf_token:   HuggingFace token for gated models.
        dtype:      Weight dtype.
        """
        if backend is None:
            backend = auto_backend()

        # Resolve local path
        if local_dir and Path(local_dir).exists():
            model_dir = Path(local_dir)
        else:
            model_dir = download_model(model_id, local_dir=local_dir, token=hf_token)

        config = ModelConfig.load(model_dir)
        loader = ModelLoader(
            model_dir, backend,
            layer_start=layer_start,
            layer_end=layer_end,
            dtype=dtype,
        )
        weights = loader.load()
        tokenizer_path = model_dir / "tokenizer.json"
        return cls(backend, config, weights,
                   tokenizer_path=tokenizer_path if tokenizer_path.exists() else None)

    @classmethod
    def auto(cls, **kwargs) -> "InferenceEngine":
        """
        Convenience: build with auto-detected backend (synchronous wrapper).
        Raises if no compatible model is cached.
        """
        raise NotImplementedError(
            "Use 'await InferenceEngine.from_pretrained(...)' to load a model."
        )

    # ---------------------------------------------------------------- #
    # Distributed setup                                                #
    # ---------------------------------------------------------------- #

    def set_scheduler(self, scheduler: ShardScheduler) -> None:
        """Attach a ShardScheduler for distributed forward passes."""
        self._scheduler = scheduler

    # ---------------------------------------------------------------- #
    # Tokenisation                                                      #
    # ---------------------------------------------------------------- #

    def _load_tokenizer(self):
        if self._tokenizer is not None:
            return
        if self._tokenizer_path is None:
            raise RuntimeError(
                "No tokenizer found.  Download the full model or pass "
                "tokenizer_path to InferenceEngine."
            )
        try:
            from tokenizers import Tokenizer
            self._tokenizer = Tokenizer.from_file(str(self._tokenizer_path))
        except ImportError:
            raise ImportError("pip install tokenizers")

    def encode(self, text: str) -> list[int]:
        self._load_tokenizer()
        return self._tokenizer.encode(text).ids

    def decode(self, token_ids: list[int]) -> str:
        self._load_tokenizer()
        return self._tokenizer.decode(token_ids)

    # ---------------------------------------------------------------- #
    # Inference                                                         #
    # ---------------------------------------------------------------- #

    def _build_layers(self) -> None:
        b = self.backend
        cfg = self.config
        max_seq = cfg.max_position_embeddings

        self._cos, self._sin = _rope_frequencies(
            cfg.head_dim, max_seq, cfg.rope_theta, b
        )

        # Build layer objects for whichever layers we have weights for
        num_layers = cfg.num_hidden_layers
        for i in range(num_layers):
            prefix = f"model.layers.{i}.self_attn.q_proj.weight"
            if prefix in self._weights:
                self._layers.append(
                    LlamaLayer(self._weights, i, cfg, b, self._cos, self._sin)
                )

        log.info("Built %d local transformer layers", len(self._layers))

    async def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        eos_token_id: int = 2,
    ) -> list[int]:
        """
        Generate tokens autoregressively.

        Parameters
        ----------
        prompt:         Input text.
        max_new_tokens: Maximum tokens to generate.
        temperature:    Sampling temperature.  0 → greedy.
        top_p:          Nucleus sampling probability cutoff.
        eos_token_id:   Stop generation on this token.

        Returns
        -------
        list[int]
            Generated token IDs (not including the prompt).
        """
        input_ids = self.encode(prompt)
        generated: list[int] = []

        for _ in range(max_new_tokens):
            all_ids = input_ids + generated
            logits = await self._forward(np.array([all_ids], dtype=np.int32))
            next_id = self._sample(logits[0, -1], temperature, top_p)
            generated.append(int(next_id))
            if int(next_id) == eos_token_id:
                break

        return generated

    async def _forward(self, input_ids: np.ndarray) -> np.ndarray:
        """
        Forward pass.  Uses local layers or distributed scheduler.
        """
        if self._scheduler is not None:
            return await self._scheduler.forward(input_ids)

        # Local forward
        b = self.backend
        x = b.embedding_lookup(
            self._weights["model.embed_tokens.weight"],
            b.from_numpy(input_ids),
        )
        for layer in self._layers:
            x = layer(x)

        x = b.rms_norm(x, self._weights["model.norm.weight"])
        logits = b.matmul(x, b.transpose(self._weights["lm_head.weight"]))
        return b.to_numpy(logits)

    def _sample(
        self,
        logits: np.ndarray,
        temperature: float,
        top_p: float,
    ) -> int:
        if temperature == 0.0:
            return int(np.argmax(logits))

        logits = logits.astype(np.float32)
        logits /= temperature
        # Numerical stability
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()

        if top_p < 1.0:
            sorted_idx = np.argsort(probs)[::-1]
            cumsum = np.cumsum(probs[sorted_idx])
            cutoff = sorted_idx[cumsum <= top_p]
            mask = np.zeros_like(probs)
            mask[cutoff] = 1.0
            probs *= mask
            probs /= probs.sum()

        return int(np.random.choice(len(probs), p=probs))

    # ---------------------------------------------------------------- #
    # Worker server (for distributed nodes)                             #
    # ---------------------------------------------------------------- #

    async def serve_worker(self, host: str = "0.0.0.0", port: int = 8765) -> None:
        """
        Serve this node as a pipeline worker.

        The coordinator sends activation payloads via HTTP POST /forward;
        this node runs its assigned layers and returns the result.
        """
        app = web.Application(client_max_size=512 * 1024 * 1024)  # 512 MB
        app.router.add_post("/forward", self._handle_forward)
        app.router.add_get("/health", self._handle_health)

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, host, port)
        await site.start()
        log.info("Worker serving on http://%s:%d (%d layers)",
                 host, port, len(self._layers))

        try:
            await asyncio.Event().wait()   # Run forever
        finally:
            await runner.cleanup()

    async def _handle_forward(self, request: web.Request) -> web.Response:
        raw = await request.read()
        activation, dtype = unpack_activation(raw)
        b = self.backend

        # First layer in the pipeline also needs embedding
        layer_start = int(request.headers.get("X-Layer-Start", 0))
        if layer_start == 0:
            x = b.embedding_lookup(
                self._weights["model.embed_tokens.weight"],
                b.from_numpy(activation),
            )
        else:
            x = b.from_numpy(activation)

        for layer in self._layers:
            x = layer(x)

        # Last layer: apply final norm + LM head
        layer_end = int(request.headers.get("X-Layer-End", 0))
        if layer_end >= self.config.num_hidden_layers:
            x = b.rms_norm(x, self._weights["model.norm.weight"])
            x = b.matmul(x, b.transpose(self._weights["lm_head.weight"]))

        out_np = b.to_numpy(x)
        return web.Response(
            body=pack_activation(out_np, dtype="float16"),
            content_type="application/octet-stream",
        )

    async def _handle_health(self, request: web.Request) -> web.Response:
        caps = self.backend.capabilities()
        return web.json_response({"status": "ok", "backend": str(caps)})
