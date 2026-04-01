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
# LLaMA transformer layer                                              #
# ------------------------------------------------------------------ #

class LlamaLayer:
    """
    Single LLaMA decoder layer.  Works with any Backend implementation.

    Shapes throughout
    -----------------
    x      : (batch, seq_len, hidden_size)
    q/k/v  : (batch, seq_len, n_heads * head_dim)  before reshape
           : (batch, n_heads, seq_len, head_dim)   after reshape + transpose
    """

    def __init__(
        self,
        weights: dict[str, Any],
        layer_idx: int,
        config: ModelConfig,
        backend: Backend,
    ) -> None:
        self.config = config
        self.backend = backend
        self.layer_idx = layer_idx
        p = f"model.layers.{layer_idx}"

        def w(name: str) -> Any:
            return weights[f"{p}.{name}"]

        self.q_proj   = w("self_attn.q_proj.weight")
        self.k_proj   = w("self_attn.k_proj.weight")
        self.v_proj   = w("self_attn.v_proj.weight")
        self.o_proj   = w("self_attn.o_proj.weight")
        self.gate_proj = w("mlp.gate_proj.weight")
        self.up_proj   = w("mlp.up_proj.weight")
        self.down_proj  = w("mlp.down_proj.weight")
        self.input_norm = w("input_layernorm.weight")
        self.post_norm  = w("post_attention_layernorm.weight")

    def __call__(self, x: Any, past_len: int = 0) -> Any:
        b = self.backend
        cfg = self.config
        n_heads    = cfg.num_attention_heads
        n_kv_heads = cfg.num_key_value_heads
        head_dim   = cfg.head_dim

        # ── Pre-attention RMS norm ─────────────────────────────────── #
        residual = x
        normed = b.rms_norm(x, self.input_norm)

        # ── QKV projections ───────────────────────────────────────── #
        # weights are (out_features, in_features) → transpose for matmul
        q = b.matmul(normed, b.transpose(self.q_proj))   # (B, S, n_heads*head_dim)
        k = b.matmul(normed, b.transpose(self.k_proj))   # (B, S, n_kv_heads*head_dim)
        v = b.matmul(normed, b.transpose(self.v_proj))   # (B, S, n_kv_heads*head_dim)

        # ── Reshape → (B, heads, S, head_dim) ───────────────────── #
        # We rely on the backend tracking shape; use -1 for batch dimension.
        q = b.transpose(b.reshape(q, (1, -1, n_heads, head_dim)),    (0, 2, 1, 3))
        k = b.transpose(b.reshape(k, (1, -1, n_kv_heads, head_dim)), (0, 2, 1, 3))
        v = b.transpose(b.reshape(v, (1, -1, n_kv_heads, head_dim)), (0, 2, 1, 3))

        # ── GQA: expand k/v heads to match q heads ───────────────── #
        if n_kv_heads < n_heads:
            repeats = n_heads // n_kv_heads
            k = b.repeat(k, repeats, axis=1)
            v = b.repeat(v, repeats, axis=1)

        # ── Scaled dot-product attention with causal mask ─────────── #
        # seq_len is axis 2 of q after reshape+transpose
        seq_len = b.to_numpy(b.reshape(q, (1, n_heads, -1, head_dim))).shape[2] \
            if hasattr(q, 'shape') else 1
        # Derive seq_len from numpy conversion for framework portability
        q_np = b.to_numpy(b.reshape(q, (1, n_heads, -1, head_dim)))
        seq_len = q_np.shape[2]
        q = b.from_numpy(q_np)  # re-wrap after numpy extraction

        scale = 1.0 / math.sqrt(head_dim)
        mask = b.causal_mask(seq_len, past_len)
        attn_out = b.attention(q, k, v, mask, scale)   # (B, n_heads, S, head_dim)

        # ── Merge heads → (B, S, hidden_size) ───────────────────── #
        attn_out = b.transpose(attn_out, (0, 2, 1, 3))
        attn_out = b.reshape(attn_out, (1, seq_len, n_heads * head_dim))
        attn_out = b.matmul(attn_out, b.transpose(self.o_proj))
        x = b.add(residual, attn_out)

        # ── FFN (SwiGLU) ─────────────────────────────────────────── #
        residual = x
        normed2 = b.rms_norm(x, self.post_norm)
        gate = b.silu(b.matmul(normed2, b.transpose(self.gate_proj)))
        up   = b.matmul(normed2, b.transpose(self.up_proj))
        ffn  = b.matmul(b.mul(gate, up), b.transpose(self.down_proj))
        x = b.add(residual, ffn)

        return x


# ------------------------------------------------------------------ #
# Inference engine                                                     #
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
        self._scheduler: Optional[ShardScheduler] = None

        self._build_layers()

    # ---------------------------------------------------------------- #
    # Factory                                                           #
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
        return cls(
            backend, config, weights,
            tokenizer_path=tokenizer_path if tokenizer_path.exists() else None,
        )

    # ---------------------------------------------------------------- #
    # Distributed                                                       #
    # ---------------------------------------------------------------- #

    def set_scheduler(self, scheduler: ShardScheduler) -> None:
        """Attach a ShardScheduler for distributed forward passes."""
        self._scheduler = scheduler

    # ---------------------------------------------------------------- #
    # Tokenisation                                                      #
    # ---------------------------------------------------------------- #

    def _load_tokenizer(self) -> None:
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

    def _eos_token_id(self) -> int:
        # Standard EOS for LLaMA-family; tokenizer may override this
        if self._tokenizer is not None:
            eos = self._tokenizer.token_to_id("</s>") or \
                  self._tokenizer.token_to_id("<|end_of_text|>")
            if eos is not None:
                return eos
        return 2   # LLaMA-2 default

    # ---------------------------------------------------------------- #
    # Inference                                                         #
    # ---------------------------------------------------------------- #

    def _build_layers(self) -> None:
        num_layers = self.config.num_hidden_layers
        for i in range(num_layers):
            key = f"model.layers.{i}.self_attn.q_proj.weight"
            if key in self._weights:
                self._layers.append(
                    LlamaLayer(self._weights, i, self.config, self.backend)
                )
        log.info("Built %d local transformer layers", len(self._layers))

    async def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> list[int]:
        """
        Generate tokens autoregressively.

        Returns
        -------
        list[int]
            Generated token IDs (not including the prompt).
        """
        input_ids = self.encode(prompt)
        generated: list[int] = []

        # Prefill: process the full prompt in one pass
        logits = await self._forward(np.array([input_ids], dtype=np.int32),
                                     past_len=0)
        next_id = self._sample(logits[0, -1], temperature, top_p)
        generated.append(int(next_id))

        # Decode: one token at a time
        past_len = len(input_ids)
        for _ in range(max_new_tokens - 1):
            if int(next_id) == self._eos_token_id():
                break
            logits = await self._forward(
                np.array([[next_id]], dtype=np.int32),
                past_len=past_len,
            )
            next_id = self._sample(logits[0, -1], temperature, top_p)
            generated.append(int(next_id))
            past_len += 1

        return generated

    async def _forward(
        self,
        input_ids: np.ndarray,
        past_len: int = 0,
    ) -> np.ndarray:
        """Run the forward pass; returns logits as numpy (batch, seq, vocab)."""
        if self._scheduler is not None:
            return await self._scheduler.forward(input_ids)

        b = self.backend
        embed_w = self._weights["model.embed_tokens.weight"]
        x = b.embedding_lookup(embed_w, b.from_numpy(input_ids))

        for layer in self._layers:
            x = layer(x, past_len=past_len)

        x = b.rms_norm(x, self._weights["model.norm.weight"])
        lm_head_w = self._weights.get(
            "lm_head.weight",
            self._weights.get("model.embed_tokens.weight"),  # tied weights fallback
        )
        logits = b.matmul(x, b.transpose(lm_head_w))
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
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()

        if top_p < 1.0:
            sorted_idx = np.argsort(probs)[::-1]
            cumsum = np.cumsum(probs[sorted_idx])
            # Keep tokens until cumulative prob exceeds top_p
            n_keep = int(np.searchsorted(cumsum, top_p) + 1)
            cutoff = sorted_idx[:n_keep]
            mask = np.zeros_like(probs)
            mask[cutoff] = 1.0
            probs *= mask
            probs /= probs.sum()

        return int(np.random.choice(len(probs), p=probs))

    # ---------------------------------------------------------------- #
    # Worker HTTP server (distributed mode)                             #
    # ---------------------------------------------------------------- #

    async def serve_worker(self, host: str = "0.0.0.0", port: int = 8765) -> None:
        """
        Serve this node as a pipeline worker.

        The coordinator sends activation payloads via HTTP POST /forward;
        this node runs its assigned layers and returns the result.
        """
        app = web.Application(client_max_size=512 * 1024 * 1024)
        app.router.add_post("/forward", self._handle_forward)
        app.router.add_get("/health", self._handle_health)

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, host, port)
        await site.start()
        log.info("Worker serving on http://%s:%d (%d layers)",
                 host, port, len(self._layers))

        try:
            await asyncio.Event().wait()
        finally:
            await runner.cleanup()

    async def _handle_forward(self, request: web.Request) -> web.Response:
        raw = await request.read()
        activation, _ = unpack_activation(raw)
        b = self.backend

        layer_start = int(request.headers.get("X-Layer-Start", 0))
        layer_end   = int(request.headers.get("X-Layer-End", 0))
        past_len    = int(request.headers.get("X-Past-Len", 0))

        # First node in pipeline: activation is raw token IDs → embed them
        if layer_start == 0:
            x = b.embedding_lookup(
                self._weights["model.embed_tokens.weight"],
                b.from_numpy(activation),
            )
        else:
            x = b.from_numpy(activation)

        for layer in self._layers:
            x = layer(x, past_len=past_len)

        # Last node: apply final RMS norm + LM head
        if layer_end >= self.config.num_hidden_layers:
            x = b.rms_norm(x, self._weights["model.norm.weight"])
            lm_head_w = self._weights.get(
                "lm_head.weight",
                self._weights["model.embed_tokens.weight"],
            )
            x = b.matmul(x, b.transpose(lm_head_w))

        out_np = b.to_numpy(x)
        return web.Response(
            body=pack_activation(out_np, dtype="float16"),
            content_type="application/octet-stream",
        )

    async def _handle_health(self, request: web.Request) -> web.Response:
        caps = self.backend.capabilities()
        return web.json_response({"status": "ok", "backend": str(caps)})
