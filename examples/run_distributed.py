"""
Distributed inference example — 2+ machines.

Setup
-----
1. On the COORDINATOR machine (e.g. your M1 Mac):

    # Terminal 1: Start the registry
    exo-compat coordinator --port 8764

    # Terminal 2: Start the coordinator's worker shard (layers 0..15)
    exo-compat worker meta-llama/Llama-3.2-3B-Instruct \
        --coordinator http://localhost:8764 \
        --layer-start 0 --layer-end 16 --port 8765

2. On each WORKER machine (e.g. your NVIDIA box, IP 192.168.1.20):

    exo-compat worker meta-llama/Llama-3.2-3B-Instruct \
        --coordinator http://192.168.1.10:8764 \
        --layer-start 16 --layer-end 28 --port 8765

3. Run this script on the coordinator:

    python examples/run_distributed.py \
        --coordinator http://localhost:8764 \
        --model meta-llama/Llama-3.2-3B-Instruct \
        --prompt "Explain quantum entanglement simply"

How it works
------------
- This script fetches the registered nodes from the coordinator registry
- Builds a ShardScheduler that maps layers to nodes
- Runs the tokenisation locally, then pipelines activations through the cluster
- The final logits come back to this machine for sampling
"""

import argparse
import asyncio
import sys
from pathlib import Path

import aiohttp

sys.path.insert(0, str(Path(__file__).parent.parent))

from exo_compat.backends.auto import auto_backend
from exo_compat.distributed.node import NodeInfo
from exo_compat.distributed.scheduler import ShardScheduler
from exo_compat.inference.engine import InferenceEngine
from exo_compat.inference.model_loader import ModelConfig, download_model


async def main(args: argparse.Namespace) -> None:
    # Fetch cluster topology
    print(f"Fetching nodes from {args.coordinator} ...")
    async with aiohttp.ClientSession() as session:
        async with session.get(f"{args.coordinator}/nodes") as resp:
            resp.raise_for_status()
            nodes_data = await resp.json()

    nodes = [NodeInfo.from_dict(d) for d in nodes_data]
    if not nodes:
        print("No workers registered.  Start workers first.")
        return

    print(f"Cluster: {len(nodes)} node(s)")
    for n in nodes:
        print(f"  {n.backend_name:20s}  {n.device_name}  {n.host}:{n.port}")

    # Load model config locally (for tokenisation + shard planning)
    model_dir = download_model(args.model, token=args.hf_token)
    config = ModelConfig.load(model_dir)

    scheduler = ShardScheduler(config.num_hidden_layers, nodes)
    print("\n" + scheduler.describe())

    # Build a local engine for tokenisation only (no weights needed locally)
    backend = auto_backend()
    engine = await InferenceEngine.from_pretrained(
        args.model,
        backend=backend,
        # Load only the shared embedding + LM head weights for local tokenisation;
        # all transformer layers live on workers.
        layer_start=0,
        layer_end=0,
        local_dir=str(model_dir),
    )
    engine.set_scheduler(scheduler)

    print(f"\nPrompt: {args.prompt}\n")
    token_ids = await engine.generate(
        args.prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    print("\n" + engine.decode(token_ids))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--coordinator", required=True,
                   help="e.g. http://localhost:8764")
    p.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
    p.add_argument("--prompt", default="What is distributed computing?")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--hf-token", default=None)
    asyncio.run(main(p.parse_args()))
