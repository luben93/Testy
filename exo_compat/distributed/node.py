"""
Node registry — tracks compute nodes in the cluster.

Each machine runs one ``NodeRegistry`` instance.  Nodes register themselves
via HTTP POST and heartbeat periodically.  The scheduler reads the registry
to assign model shards.

HTTP API (served by NodeRegistry.serve())
-----------------------------------------
POST /register    body: NodeInfo JSON   → 200 OK
POST /heartbeat   body: {"node_id": ...} → 200 OK
GET  /nodes       → JSON list of active NodeInfo
GET  /health      → 200 OK
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Optional

import aiohttp
from aiohttp import web

log = logging.getLogger(__name__)


class NodeRole(str, Enum):
    COORDINATOR = "coordinator"  # Accepts user requests, orchestrates
    WORKER = "worker"            # Executes model shards
    HYBRID = "hybrid"            # Acts as both (single-machine setups)


@dataclass
class NodeInfo:
    """Describes a single compute node."""
    node_id: str
    role: NodeRole
    host: str
    port: int
    backend_name: str        # "mlx", "tinygrad_cuda", …
    device_name: str
    vram_bytes: int
    layer_start: int = 0     # First transformer layer assigned to this node
    layer_end: int = 0       # Last transformer layer (exclusive)
    last_seen: float = field(default_factory=time.time)

    @property
    def address(self) -> str:
        return f"http://{self.host}:{self.port}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["role"] = self.role.value
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "NodeInfo":
        d = dict(d)
        d["role"] = NodeRole(d["role"])
        return cls(**d)

    @classmethod
    def local(
        cls,
        backend,
        host: str = "0.0.0.0",
        port: int = 8765,
        role: NodeRole = NodeRole.HYBRID,
    ) -> "NodeInfo":
        """Build a NodeInfo from the local backend's capabilities."""
        caps = backend.capabilities()
        return cls(
            node_id=str(uuid.uuid4()),
            role=role,
            host=host,
            port=port,
            backend_name=caps.backend_name,
            device_name=caps.device_name,
            vram_bytes=caps.vram_bytes,
        )


# ------------------------------------------------------------------ #
# In-process registry (coordinator side)                              #
# ------------------------------------------------------------------ #

class NodeRegistry:
    """
    Tracks all live nodes in the cluster.

    Run ``await registry.serve()`` on the coordinator to start the HTTP
    server that workers call to register themselves.
    """

    HEARTBEAT_TIMEOUT = 30.0  # seconds before a node is considered dead

    def __init__(self) -> None:
        self._nodes: dict[str, NodeInfo] = {}
        self._lock = asyncio.Lock()

    # ---------------------------------------------------------------- #
    # Mutation                                                          #
    # ---------------------------------------------------------------- #

    async def register(self, info: NodeInfo) -> None:
        async with self._lock:
            self._nodes[info.node_id] = info
            log.info("Node registered: %s (%s)", info.node_id[:8], info.backend_name)

    async def heartbeat(self, node_id: str) -> bool:
        async with self._lock:
            if node_id in self._nodes:
                self._nodes[node_id].last_seen = time.time()
                return True
            return False

    async def unregister(self, node_id: str) -> None:
        async with self._lock:
            self._nodes.pop(node_id, None)

    async def prune_dead(self) -> list[str]:
        """Remove nodes that have not sent a heartbeat recently."""
        cutoff = time.time() - self.HEARTBEAT_TIMEOUT
        async with self._lock:
            dead = [nid for nid, n in self._nodes.items() if n.last_seen < cutoff]
            for nid in dead:
                del self._nodes[nid]
                log.warning("Node timed out: %s", nid[:8])
        return dead

    # ---------------------------------------------------------------- #
    # Query                                                             #
    # ---------------------------------------------------------------- #

    async def active_nodes(self) -> list[NodeInfo]:
        await self.prune_dead()
        async with self._lock:
            return list(self._nodes.values())

    async def get_node(self, node_id: str) -> Optional[NodeInfo]:
        async with self._lock:
            return self._nodes.get(node_id)

    # ---------------------------------------------------------------- #
    # HTTP server                                                       #
    # ---------------------------------------------------------------- #

    async def serve(self, host: str = "0.0.0.0", port: int = 8764) -> None:
        """Start the HTTP registry server (blocks until cancelled)."""
        app = web.Application()
        app.router.add_post("/register", self._handle_register)
        app.router.add_post("/heartbeat", self._handle_heartbeat)
        app.router.add_get("/nodes", self._handle_list_nodes)
        app.router.add_get("/health", self._handle_health)

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, host, port)
        await site.start()
        log.info("NodeRegistry serving on http://%s:%d", host, port)

        try:
            while True:
                await asyncio.sleep(10)
                await self.prune_dead()
        finally:
            await runner.cleanup()

    async def _handle_register(self, request: web.Request) -> web.Response:
        data = await request.json()
        info = NodeInfo.from_dict(data)
        await self.register(info)
        return web.json_response({"status": "ok", "node_id": info.node_id})

    async def _handle_heartbeat(self, request: web.Request) -> web.Response:
        data = await request.json()
        ok = await self.heartbeat(data["node_id"])
        return web.json_response({"status": "ok" if ok else "unknown"})

    async def _handle_list_nodes(self, request: web.Request) -> web.Response:
        nodes = await self.active_nodes()
        return web.json_response([n.to_dict() for n in nodes])

    async def _handle_health(self, request: web.Request) -> web.Response:
        return web.json_response({"status": "ok"})


# ------------------------------------------------------------------ #
# Client (worker side)                                                #
# ------------------------------------------------------------------ #

async def register_with_coordinator(
    coordinator_url: str,
    node_info: NodeInfo,
    heartbeat_interval: float = 10.0,
) -> asyncio.Task:
    """
    Register this node with a remote coordinator and start heartbeating.

    Returns the background heartbeat Task so the caller can cancel it on
    shutdown.
    """
    async with aiohttp.ClientSession() as session:
        async with session.post(
            f"{coordinator_url}/register",
            json=node_info.to_dict(),
        ) as resp:
            resp.raise_for_status()
            log.info("Registered with coordinator %s", coordinator_url)

    async def _heartbeat_loop():
        async with aiohttp.ClientSession() as session:
            while True:
                await asyncio.sleep(heartbeat_interval)
                try:
                    async with session.post(
                        f"{coordinator_url}/heartbeat",
                        json={"node_id": node_info.node_id},
                    ) as r:
                        r.raise_for_status()
                except Exception as exc:
                    log.warning("Heartbeat failed: %s", exc)

    return asyncio.create_task(_heartbeat_loop(), name="heartbeat")
