"""
Single-machine inference example.

Run:
    python examples/run_local.py --model meta-llama/Llama-3.2-3B-Instruct \
        --prompt "Explain transformers in one paragraph"

On Apple M1/M2/M3 this will automatically use MLX.
On an NVIDIA machine it will use TinyGrad + CUDA.
"""

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from exo_compat.backends.auto import auto_backend
from exo_compat.inference.engine import InferenceEngine


async def main(args: argparse.Namespace) -> None:
    backend = auto_backend()
    caps = backend.capabilities()
    print(f"Backend  : {caps.backend_name}")
    print(f"Device   : {caps.device_name}")
    print(f"Loading  : {args.model}")

    engine = await InferenceEngine.from_pretrained(
        args.model,
        backend=backend,
        local_dir=args.local_dir,
        hf_token=args.hf_token,
        dtype=args.dtype,
    )

    print(f"\nPrompt: {args.prompt}\n")
    print("Generating", end="", flush=True)

    token_ids = await engine.generate(
        args.prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    print("\n\n" + engine.decode(token_ids))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
    p.add_argument("--prompt", default="What is the meaning of life?")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--dtype", default="float16")
    p.add_argument("--local-dir", default=None)
    p.add_argument("--hf-token", default=None)
    asyncio.run(main(p.parse_args()))
