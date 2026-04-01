"""
exo-compat CLI

Usage examples
--------------
# Detect backend and print info
exo-compat info

# Single-machine inference
exo-compat generate meta-llama/Llama-3.2-3B-Instruct "Tell me a joke"

# Start a coordinator (distributes across workers)
exo-compat coordinator --port 8764

# Start a worker node (registers with coordinator)
exo-compat worker meta-llama/Llama-3.2-3B-Instruct \
    --coordinator http://192.168.1.10:8764 \
    --port 8765

# Show shard plan without running
exo-compat plan meta-llama/Llama-3.2-3B-Instruct \
    --coordinator http://192.168.1.10:8764
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="exo-compat",
        description="MLX / TinyGrad compatibility layer for exo distributed inference",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # ── info ─────────────────────────────────────────────────────────── #
    sub.add_parser("info", help="Print detected backend and hardware info")

    # ── generate ─────────────────────────────────────────────────────── #
    gen = sub.add_parser("generate", help="Run local single-node inference")
    gen.add_argument("model", help="HuggingFace repo ID or local path")
    gen.add_argument("prompt", help="Input text")
    gen.add_argument("--max-tokens", type=int, default=256)
    gen.add_argument("--temperature", type=float, default=0.7)
    gen.add_argument("--top-p", type=float, default=0.9)
    gen.add_argument("--dtype", default="float16")
    gen.add_argument("--local-dir", default=None)
    gen.add_argument("--hf-token", default=None)

    # ── coordinator ──────────────────────────────────────────────────── #
    coord = sub.add_parser(
        "coordinator",
        help="Start the coordinator node (manages the cluster registry)",
    )
    coord.add_argument("--host", default="0.0.0.0")
    coord.add_argument("--port", type=int, default=8764)

    # ── worker ───────────────────────────────────────────────────────── #
    worker = sub.add_parser(
        "worker",
        help="Start a worker node and register with the coordinator",
    )
    worker.add_argument("model", help="HuggingFace repo ID or local path")
    worker.add_argument("--coordinator", required=True,
                        help="Coordinator URL, e.g. http://192.168.1.10:8764")
    worker.add_argument("--host", default="0.0.0.0")
    worker.add_argument("--port", type=int, default=8765)
    worker.add_argument("--layer-start", type=int, default=None)
    worker.add_argument("--layer-end",   type=int, default=None)
    worker.add_argument("--dtype", default="float16")
    worker.add_argument("--local-dir", default=None)
    worker.add_argument("--hf-token", default=None)

    # ── plan ─────────────────────────────────────────────────────────── #
    plan = sub.add_parser(
        "plan",
        help="Show the shard assignment plan for a cluster (dry run)",
    )
    plan.add_argument("model", help="HuggingFace repo ID or local path")
    plan.add_argument("--coordinator", required=True,
                      help="Coordinator URL")

    return p


# ------------------------------------------------------------------ #
# Command handlers                                                     #
# ------------------------------------------------------------------ #

def cmd_info(_args) -> None:
    from exo_compat.backends.auto import auto_backend, detect_backend_type
    btype = detect_backend_type()
    print(f"Detected backend type : {btype.value}")
    backend = auto_backend()
    caps = backend.capabilities()
    print(f"Backend name          : {caps.backend_name}")
    print(f"Device                : {caps.device_name}")
    vram = f"{caps.vram_bytes // (1024**3)} GB" if caps.vram_bytes else "unified memory"
    print(f"VRAM                  : {vram}")
    print(f"BF16 support          : {caps.supports_bf16}")
    print(f"FP16 support          : {caps.supports_fp16}")


async def cmd_generate(args) -> None:
    from exo_compat.inference.engine import InferenceEngine
    from exo_compat.backends.auto import auto_backend

    print(f"Loading model {args.model} ...")
    engine = await InferenceEngine.from_pretrained(
        args.model,
        backend=auto_backend(),
        local_dir=args.local_dir,
        hf_token=args.hf_token,
        dtype=args.dtype,
    )
    print("Generating...")
    token_ids = await engine.generate(
        args.prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    print("\n" + engine.decode(token_ids))


async def cmd_coordinator(args) -> None:
    from exo_compat.distributed.node import NodeRegistry
    registry = NodeRegistry()
    print(f"Starting coordinator on http://{args.host}:{args.port}")
    await registry.serve(host=args.host, port=args.port)


async def cmd_worker(args) -> None:
    from exo_compat.backends.auto import auto_backend
    from exo_compat.distributed.node import NodeInfo, NodeRole, register_with_coordinator
    from exo_compat.inference.engine import InferenceEngine

    backend = auto_backend()
    print(f"Loading model shard (layers {args.layer_start}–{args.layer_end}) ...")
    engine = await InferenceEngine.from_pretrained(
        args.model,
        backend=backend,
        layer_start=args.layer_start,
        layer_end=args.layer_end,
        local_dir=args.local_dir,
        hf_token=args.hf_token,
        dtype=args.dtype,
    )

    node_info = NodeInfo.local(backend, host=args.host, port=args.port,
                               role=NodeRole.WORKER)
    if args.layer_start is not None:
        node_info.layer_start = args.layer_start
    if args.layer_end is not None:
        node_info.layer_end = args.layer_end

    heartbeat_task = await register_with_coordinator(args.coordinator, node_info)
    print(f"Registered with {args.coordinator}.  Serving on :{args.port} ...")
    try:
        await engine.serve_worker(host=args.host, port=args.port)
    finally:
        heartbeat_task.cancel()


async def cmd_plan(args) -> None:
    import aiohttp
    from exo_compat.distributed.node import NodeInfo
    from exo_compat.distributed.scheduler import ShardScheduler
    from exo_compat.inference.model_loader import ModelConfig, download_model
    from pathlib import Path

    # Fetch cluster nodes
    async with aiohttp.ClientSession() as session:
        async with session.get(f"{args.coordinator}/nodes") as resp:
            resp.raise_for_status()
            nodes_data = await resp.json()

    nodes = [NodeInfo.from_dict(d) for d in nodes_data]
    if not nodes:
        print("No nodes registered with coordinator.")
        return

    # Load config (download if needed)
    model_dir = download_model(args.model)
    config = ModelConfig.load(model_dir)

    scheduler = ShardScheduler(config.num_hidden_layers, nodes)
    print(scheduler.describe())


# ------------------------------------------------------------------ #
# Entry point                                                          #
# ------------------------------------------------------------------ #

def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    handlers = {
        "info": lambda a: cmd_info(a),
        "generate": lambda a: asyncio.run(cmd_generate(a)),
        "coordinator": lambda a: asyncio.run(cmd_coordinator(a)),
        "worker": lambda a: asyncio.run(cmd_worker(a)),
        "plan": lambda a: asyncio.run(cmd_plan(a)),
    }

    try:
        handlers[args.command](args)
    except KeyboardInterrupt:
        print("\nShutdown.")
        sys.exit(0)
    except Exception as exc:
        logging.getLogger("exo-compat").exception("Fatal error: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
