"""
Shard scheduler — decides which layers go to which node.

The scheduler splits a model's transformer layers evenly across the cluster,
weighting each node's allocation by available VRAM (or equally for unified-
memory nodes like Apple M1).

Layer-pipeline execution
------------------------
  Input token IDs
      │
  [Node 0: layers 0..N/k]  ──pack_activation──► HTTP POST /forward
      │
  [Node 1: layers N/k..2N/k]  ──pack_activation──► HTTP POST /forward
      │
      …
  [Node k-1: last layers + LM head]
      │
  Logits ── back to coordinator ── sample next token
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Optional

import aiohttp
import numpy as np

from exo_compat.distributed.node import NodeInfo
from exo_compat.utils.tensor_bridge import pack_activation, unpack_activation

log = logging.getLogger(__name__)


@dataclass
class ShardAssignment:
    node: NodeInfo
    layer_start: int
    layer_end: int     # exclusive


class ShardScheduler:
    """
    Assign model shards to cluster nodes and orchestrate the forward pass.

    Parameters
    ----------
    num_layers:
        Total number of transformer layers in the model.
    nodes:
        Ordered list of NodeInfo objects (order determines pipeline stage).
    """

    def __init__(self, num_layers: int, nodes: list[NodeInfo]) -> None:
        self.num_layers = num_layers
        self.assignments: list[ShardAssignment] = self._assign(nodes)

    # ------------------------------------------------------------------ #
    # Shard assignment                                                     #
    # ------------------------------------------------------------------ #

    def _assign(self, nodes: list[NodeInfo]) -> list[ShardAssignment]:
        """
        Split layers across nodes, weighted by VRAM.
        Nodes with vram_bytes==0 (unified memory) are treated as having
        a nominal 24 GB for weighting purposes.
        """
        if not nodes:
            raise ValueError("Cannot schedule — no nodes available")

        NOMINAL_UNIFIED = 24 * 1024 ** 3
        weights = np.array([
            n.vram_bytes if n.vram_bytes > 0 else NOMINAL_UNIFIED
            for n in nodes
        ], dtype=float)
        weights /= weights.sum()

        layer_counts = np.round(weights * self.num_layers).astype(int)
        # Correct rounding drift
        diff = self.num_layers - layer_counts.sum()
        layer_counts[np.argmax(weights)] += diff

        assignments = []
        start = 0
        for node, count in zip(nodes, layer_counts):
            end = start + int(count)
            assignments.append(ShardAssignment(node, start, end))
            start = end

        log.info(
            "Shard assignments: %s",
            [(a.node.backend_name, a.layer_start, a.layer_end)
             for a in assignments],
        )
        return assignments

    # ------------------------------------------------------------------ #
    # Forward pass orchestration                                           #
    # ------------------------------------------------------------------ #

    async def forward(
        self,
        input_ids: np.ndarray,
        past_len: int = 0,
        session: Optional[aiohttp.ClientSession] = None,
    ) -> np.ndarray:
        """
        Run the distributed forward pass end-to-end.

        Parameters
        ----------
        input_ids:
            Integer array of shape ``(batch, seq_len)``.
        session:
            Reuse an existing aiohttp session, or None to create a new one.

        Returns
        -------
        numpy.ndarray
            Logits of shape ``(batch, seq_len, vocab_size)``.
        """
        own_session = session is None
        if own_session:
            session = aiohttp.ClientSession()

        try:
            payload = pack_activation(input_ids, dtype="int32")

            for assignment in self.assignments:
                url = f"{assignment.node.address}/forward"
                try:
                    async with session.post(
                        url,
                        data=payload,
                        headers={
                            "Content-Type": "application/octet-stream",
                            "X-Layer-Start": str(assignment.layer_start),
                            "X-Layer-End": str(assignment.layer_end),
                            "X-Past-Len": str(past_len),
                        },
                        timeout=aiohttp.ClientTimeout(total=120),
                    ) as resp:
                        resp.raise_for_status()
                        payload = await resp.read()
                except aiohttp.ClientError as exc:
                    raise RuntimeError(
                        f"Forward pass failed at node "
                        f"{assignment.node.node_id[:8]} "
                        f"(layers {assignment.layer_start}–{assignment.layer_end}): "
                        f"{exc}"
                    ) from exc

            logits, _ = unpack_activation(payload)
            return logits

        finally:
            if own_session:
                await session.close()

    def describe(self) -> str:
        """Human-readable description of the shard plan."""
        lines = ["Shard plan:"]
        for a in self.assignments:
            lines.append(
                f"  layers {a.layer_start:3d}–{a.layer_end - 1:3d}  →  "
                f"{a.node.backend_name}  {a.node.device_name}  "
                f"({a.node.host}:{a.node.port})"
            )
        return "\n".join(lines)
