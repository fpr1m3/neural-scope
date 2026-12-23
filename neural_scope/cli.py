"""Command-line entrypoint for Neural Scope."""

from __future__ import annotations

import argparse
import os
import sys

import uvicorn

from neural_scope.art_engine import ART_SCENES
from neural_scope.manager import EngineSpec, build_engine
from neural_scope.proxy import create_proxy_app
from neural_scope.server import create_app


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="neural-scope",
        description="Real-time GPU-accelerated neuron activation, MoE routing & attention arc visualizer for local LLMs.",
    )
    p.add_argument(
        "--model",
        default="Qwen/Qwen3-4B-Instruct-2507",
        help="Hugging Face model ID or local path (e.g. Qwen/Qwen3-30B-A3B, ibm-granite/granite-3.1-1b-a400m-instruct)",
    )
    p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="PyTorch compute device (default: auto -> CUDA > MPS > CPU)",
    )
    p.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "bf16", "fp16", "fp32"],
        help="Model weight precision (default: auto -> bf16 on CUDA/MPS, fp32 on CPU)",
    )
    p.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Load model in 4-bit NF4 via bitsandbytes (CUDA only, e.g. Qwen/Qwen3-30B-A3B on RTX 4090)",
    )
    p.add_argument(
        "--demo",
        action="store_true",
        help="Run simulated dense Qwen3-4B (36L x 9,728N x 32H) stream with zero model download",
    )
    p.add_argument(
        "--demo-moe",
        action="store_true",
        help="Run simulated Qwen3-30B-A3B MoE (48L x 128E Top-8 x 32H) stream with zero model download",
    )
    p.add_argument(
        "--demo-loop",
        action="store_true",
        help="Run simulated Inkling-2-Mini Looped MoE (24L x 3P = 48V x 128E Top-8) stream with zero download",
    )
    p.add_argument(
        "--art",
        action="store_true",
        help="Launch the 3D Volumetric Hologram & 3D MoE Particle Constellation Art Studio (zero model download)",
    )
    p.add_argument(
        "--art-scene",
        default="torus_knot",
        choices=sorted(ART_SCENES.keys()),
        help="Default 3D scene for --art mode (default: torus_knot)",
    )
    p.add_argument(
        "--tiny-test",
        action="store_true",
        help="Run a tiny in-memory PyTorch Qwen3ForCausalLM for fast local verification",
    )
    p.add_argument(
        "--tiny-moe-test",
        action="store_true",
        help="Run a tiny in-memory PyTorch Qwen3MoeForCausalLM (6L x 16E Top-4) for fast MoE verification",
    )
    p.add_argument(
        "--tiny-loop-test",
        action="store_true",
        help="Run a tiny in-memory PyTorch Inkling2LoopForCausalLM (8L x 3P = 16V x 8E Top-2) for loop verification",
    )
    p.add_argument(
        "--proxy",
        default=None,
        metavar="URL",
        help=(
            "Serve local static UI while proxying /api/* and /ws to a remote Neural Scope backend "
            "(e.g. http://127.0.0.1:8766 via tailcat forward, or a Cloudflare tunnel URL)"
        ),
    )
    p.add_argument(
        "--token",
        default=None,
        help="Optional shared API token (defaults to $NEURAL_SCOPE_TOKEN). Protects backend or authenticates --proxy.",
    )
    p.add_argument(
        "--no-model-switch",
        action="store_true",
        help="Disable runtime model hot-swapping via /api/models/load and WebSocket load_model",
    )
    p.add_argument(
        "--sae",
        default=None,
        metavar="REPO_OR_PATH",
        help="Optional Sparse Autoencoder: HF repo ID (e.g. google/gemma-scope-2-1b-it), local path, or 'toy'",
    )
    p.add_argument(
        "--sae-file",
        default="",
        help="Filename or subpath inside --sae HF repo (e.g. resid_post/layer_13_width_16k_l0_medium/params.safetensors)",
    )
    p.add_argument(
        "--sae-layer",
        type=int,
        default=-1,
        help="Target transformer layer for --sae (-1 = auto-infer from config/filename or middle layer)",
    )
    p.add_argument(
        "--sae-np-model",
        default=None,
        help="Optional Neuronpedia model slug for live feature labels (e.g. gemma-3-1b-it)",
    )
    p.add_argument(
        "--sae-np-source",
        default=None,
        help="Optional Neuronpedia SAE source slug for live feature labels (e.g. 13-gemmascope-2-res-16k)",
    )
    p.add_argument("--host", default="127.0.0.1", help="Bind host (use 0.0.0.0 for LAN viewing)")
    p.add_argument("--port", type=int, default=8765, help="HTTP/WebSocket port (default: 8765)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    api_token = args.token if args.token is not None else os.environ.get("NEURAL_SCOPE_TOKEN")

    display_host = "localhost" if args.host in ("127.0.0.1", "0.0.0.0") else args.host

    if args.proxy:
        print(f"[neural-scope] Starting SPLIT DEV PROXY -> upstream {args.proxy}")
        app = create_proxy_app(args.proxy, api_token=api_token)
        print(f"\n  Neural Scope Local UI (Proxy) -> http://{display_host}:{args.port}")
        print(f"  Proxying /api/* & /ws         -> {app.state.proxy_upstream}\n")
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
        return 0

    if args.art:
        print(
            f"[neural-scope] Starting ART STUDIO mode "
            f"(32L x 128x64 3D Volumetric Hologram + 128E MoE Constellations, scene={args.art_scene})"
        )
        spec = EngineSpec(mode="art", art_scene=args.art_scene)
    elif args.demo_loop:
        print(
            "[neural-scope] Starting in DEMO LOOP MoE mode "
            "(simulated Inkling-2-Mini: 24L x 3P = 48V x 128E Top-8 x 24H)"
        )
        spec = EngineSpec(mode="demo_loop")
    elif args.demo_moe:
        print(
            "[neural-scope] Starting in DEMO MoE mode "
            "(simulated Qwen3-30B-A3B: 48L x 128E Top-8 x 32H)"
        )
        spec = EngineSpec(mode="demo_moe")
    elif args.demo:
        print("[neural-scope] Starting in DEMO mode (simulated Qwen3-4B: 36L x 9,728N x 32H)")
        spec = EngineSpec(mode="demo")
    elif args.tiny_loop_test:
        print("[neural-scope] Starting with in-memory tiny PyTorch Inkling2LoopForCausalLM (8L x 3P = 16V x 8E Top-2)")
        spec = EngineSpec(mode="tiny_loop_test", device=args.device, dtype="fp32")
    elif args.tiny_moe_test:
        print("[neural-scope] Starting with in-memory tiny PyTorch Qwen3MoeForCausalLM (6L x 16E Top-4)")
        spec = EngineSpec(mode="tiny_moe_test", device=args.device, dtype="fp32")
    elif args.tiny_test:
        print("[neural-scope] Starting with in-memory tiny PyTorch Qwen3ForCausalLM")
        spec = EngineSpec(mode="tiny_test", device=args.device, dtype="fp32")
    else:
        spec = EngineSpec(
            mode="hf",
            model_id=args.model,
            device=args.device,
            dtype=args.dtype,
            load_in_4bit=args.load_in_4bit,
        )

    engine = build_engine(spec)
    if args.sae:
        from pathlib import Path
        import torch
        from neural_scope.sae import SAESpec, load_sae_from_spec

        raw_sae = args.sae.strip()
        if raw_sae.lower() in ("toy", "demo"):
            sae_spec = SAESpec(source=raw_sae.lower(), layer=args.sae_layer)
        elif Path(raw_sae).expanduser().exists():
            sae_spec = SAESpec(
                source="local",
                filename=raw_sae,
                layer=args.sae_layer,
                neuronpedia_model=args.sae_np_model,
                neuronpedia_source=args.sae_np_source,
            )
        else:
            sae_spec = SAESpec(
                source="hf",
                repo_id=raw_sae,
                filename=args.sae_file,
                layer=args.sae_layer,
                neuronpedia_model=args.sae_np_model,
                neuronpedia_source=args.sae_np_source,
            )
        info = engine.info()
        attach_fn = getattr(engine, "attach_sae", None)
        if callable(attach_fn):
            sae_obj = load_sae_from_spec(
                sae_spec,
                expected_d_model=int(info.get("hidden_dim", 0)),
                n_layers=int(info.get("n_layers", 0)),
                device=getattr(engine, "device", "cpu"),
                dtype=getattr(engine, "dtype", torch.float32),
            )
            sae_meta = attach_fn(sae_obj)
            print(
                f"[neural-scope] Attached SAE: {sae_meta['sae_id']} "
                f"(L{sae_meta['layer']}, {sae_meta['d_sae']} features, {sae_meta['architecture']})"
            )

    app = create_app(
        engine,
        allow_model_switch=not args.no_model_switch,
        api_token=api_token,
    )
    del engine
    print(f"\n  Neural Scope UI -> http://{display_host}:{args.port}\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
