"""
Model loader — download and shard LLaMA-family models from HuggingFace Hub.

Supported architectures
-----------------------
- LlamaForCausalLM  (LLaMA-2, LLaMA-3, Mistral, Mixtral base)
- Any model that uses safetensors weight files

Sharding strategy
-----------------
Each node receives only the layer weights it is responsible for, so a 70B
model can be distributed across 4+ machines without any single machine
needing 140 GB of RAM.

Weight layout expected (HuggingFace format)
-------------------------------------------
model.embed_tokens.weight
model.layers.{i}.self_attn.q_proj.weight
model.layers.{i}.self_attn.k_proj.weight
model.layers.{i}.self_attn.v_proj.weight
model.layers.{i}.self_attn.o_proj.weight
model.layers.{i}.mlp.gate_proj.weight
model.layers.{i}.mlp.up_proj.weight
model.layers.{i}.mlp.down_proj.weight
model.layers.{i}.input_layernorm.weight
model.layers.{i}.post_attention_layernorm.weight
model.norm.weight
lm_head.weight
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Parsed model configuration (subset of config.json)."""
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    num_hidden_layers: int
    vocab_size: int
    max_position_embeddings: int
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    head_dim: int = field(init=False)

    def __post_init__(self):
        self.head_dim = self.hidden_size // self.num_attention_heads

    @classmethod
    def from_hf(cls, config_dict: dict) -> "ModelConfig":
        return cls(
            hidden_size=config_dict["hidden_size"],
            intermediate_size=config_dict["intermediate_size"],
            num_attention_heads=config_dict["num_attention_heads"],
            num_key_value_heads=config_dict.get(
                "num_key_value_heads", config_dict["num_attention_heads"]
            ),
            num_hidden_layers=config_dict["num_hidden_layers"],
            vocab_size=config_dict["vocab_size"],
            max_position_embeddings=config_dict.get(
                "max_position_embeddings", 4096
            ),
            rms_norm_eps=config_dict.get("rms_norm_eps", 1e-6),
            rope_theta=config_dict.get("rope_theta", 10000.0),
        )

    @classmethod
    def load(cls, model_dir: Path) -> "ModelConfig":
        with open(model_dir / "config.json") as f:
            return cls.from_hf(json.load(f))


class ModelLoader:
    """
    Load model weights from disk and push them onto a backend device.

    Parameters
    ----------
    model_dir:
        Path to a locally-cached HuggingFace model directory (contains
        ``config.json`` and ``*.safetensors`` or ``*.bin`` files).
    backend:
        The compute backend that will hold the weights.
    layer_start / layer_end:
        If provided, only layers in ``[layer_start, layer_end)`` are loaded.
        Pass ``None`` for both to load the full model.
    dtype:
        Weight dtype to cast to after loading (``"float16"`` recommended).
    """

    def __init__(
        self,
        model_dir: str | Path,
        backend,
        layer_start: Optional[int] = None,
        layer_end: Optional[int] = None,
        dtype: str = "float16",
    ) -> None:
        self.model_dir = Path(model_dir)
        self.backend = backend
        self.layer_start = layer_start
        self.layer_end = layer_end
        self.dtype = dtype
        self.config = ModelConfig.load(self.model_dir)

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def load(self) -> dict[str, Any]:
        """
        Load weights and return a dict mapping parameter name → backend tensor.

        Only layers in the assigned shard are loaded (plus shared weights like
        the token embedding and LM head which every node receives a copy of).
        """
        log.info(
            "Loading weights from %s (layers %s–%s)",
            self.model_dir,
            self.layer_start,
            self.layer_end,
        )
        raw = self._load_raw_weights()
        return self._push_to_backend(raw)

    # ------------------------------------------------------------------ #
    # Internal                                                             #
    # ------------------------------------------------------------------ #

    def _load_raw_weights(self) -> dict[str, np.ndarray]:
        """Load all weight files; return only the tensors we need."""
        # Prefer safetensors
        st_files = sorted(self.model_dir.glob("*.safetensors"))
        if st_files:
            return self._load_safetensors(st_files)

        # Fallback: PyTorch bin files (requires torch)
        bin_files = sorted(self.model_dir.glob("*.bin"))
        if bin_files:
            return self._load_pytorch_bins(bin_files)

        raise FileNotFoundError(
            f"No weight files found in {self.model_dir}.  "
            "Expected *.safetensors or *.bin files."
        )

    def _should_include(self, name: str) -> bool:
        """Return True if this weight tensor belongs to our shard."""
        # Always include shared weights
        if not name.startswith("model.layers."):
            return True
        # Parse layer index
        parts = name.split(".")
        try:
            layer_idx = int(parts[2])
        except (IndexError, ValueError):
            return True

        if self.layer_start is not None and layer_idx < self.layer_start:
            return False
        if self.layer_end is not None and layer_idx >= self.layer_end:
            return False
        return True

    def _load_safetensors(
        self, files: list[Path]
    ) -> dict[str, np.ndarray]:
        try:
            from safetensors.numpy import load_file
        except ImportError:
            raise ImportError("pip install safetensors")

        weights = {}
        for path in files:
            log.debug("Reading %s", path.name)
            shard = load_file(str(path))
            for k, v in shard.items():
                if self._should_include(k):
                    weights[k] = v.astype(np.float16 if self.dtype == "float16"
                                          else np.float32)
        return weights

    def _load_pytorch_bins(
        self, files: list[Path]
    ) -> dict[str, np.ndarray]:
        try:
            import torch
        except ImportError:
            raise ImportError(
                "PyTorch is needed to load .bin weight files.  "
                "Install it or convert to safetensors first."
            )

        weights = {}
        for path in files:
            log.debug("Reading %s", path.name)
            state = torch.load(str(path), map_location="cpu")
            for k, v in state.items():
                if self._should_include(k):
                    weights[k] = v.numpy().astype(
                        np.float16 if self.dtype == "float16" else np.float32
                    )
        return weights

    def _push_to_backend(
        self, raw: dict[str, np.ndarray]
    ) -> dict[str, Any]:
        out = {}
        for name, arr in raw.items():
            out[name] = self.backend.from_numpy(arr)
            log.debug("Loaded %-60s  %s  %s", name, arr.shape, arr.dtype)
        log.info("Loaded %d weight tensors", len(out))
        return out


# ------------------------------------------------------------------ #
# HuggingFace Hub download helper                                     #
# ------------------------------------------------------------------ #

def download_model(
    repo_id: str,
    local_dir: Optional[str] = None,
    token: Optional[str] = None,
) -> Path:
    """
    Download a model from the HuggingFace Hub and return the local path.

    Parameters
    ----------
    repo_id:
        e.g. ``"meta-llama/Llama-3.2-3B-Instruct"``
    local_dir:
        Override the download directory.  Defaults to
        ``~/.cache/exo_compat/models/<repo_id>``.
    token:
        HuggingFace access token (needed for gated models).

    Returns
    -------
    Path
        Local directory containing the downloaded model files.
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise ImportError("pip install huggingface-hub")

    if local_dir is None:
        cache_root = Path.home() / ".cache" / "exo_compat" / "models"
        local_dir = str(cache_root / repo_id.replace("/", "--"))

    log.info("Downloading %s → %s", repo_id, local_dir)
    path = snapshot_download(
        repo_id=repo_id,
        local_dir=local_dir,
        token=token,
        ignore_patterns=["*.msgpack", "flax_model*", "tf_model*", "rust_model*"],
    )
    return Path(path)
