"""FastAPI + binary WebSocket server for Neural Scope."""

from __future__ import annotations

import asyncio
from collections import deque
import json
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from neural_scope import __version__
from neural_scope.engine import GenerationConfig, LiveControls
from neural_scope.protocol import ActivationFrame, pack_frame
from neural_scope.steering import SteeringManager
from neural_scope.topology import compute_coactivation_topology, serialize_topology_payload

STATIC_DIR = Path(__file__).parent / "static"
COACT_HISTORY_MAX = 64


def create_app(engine: Any) -> FastAPI:
    """Create the FastAPI app wired to a loaded inference engine."""
    app = FastAPI(title="Neural Scope", version=__version__)
    app.state.engine = engine

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/info")
    async def api_info() -> dict[str, Any]:
        return engine.info()

    @app.get("/api/topology")
    async def api_topology(source: str = "mlp") -> dict[str, Any]:
        eff_src = "mlp" if source == "mlp" else "residual"
        get_topo = getattr(engine, "get_topology", None)
        if callable(get_topo):
            topo = await asyncio.to_thread(get_topo, eff_src)
            return serialize_topology_payload(topo)
        info = engine.info()
        n_layers = int(info.get("n_layers", 0))
        n_dim = int(info.get("mlp_dim" if eff_src == "mlp" else "hidden_dim", 0))
        ident = np.broadcast_to(
            np.arange(n_dim, dtype=np.int32)[None, :], (n_layers, n_dim)
        ).copy()
        return serialize_topology_payload(
            {
                "source": eff_src,
                "mode": "weights",
                "n_layers": n_layers,
                "n_neurons": n_dim,
                "shared_across_layers": True,
                "method": "Identity fallback",
                "perm": ident,
            }
        )

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        await ws.send_text(json.dumps({"type": "model_info", "model": engine.info()}))

        steering = SteeringManager()
        controls = LiveControls(steering=steering)
        gen_task: asyncio.Task[None] | None = None
        coact_buf: dict[str, deque[np.ndarray]] = {
            "mlp": deque(maxlen=COACT_HISTORY_MAX),
            "residual": deque(maxlen=COACT_HISTORY_MAX),
        }

        async def _stop_active() -> None:
            nonlocal gen_task
            if gen_task is not None and not gen_task.done():
                controls.stop_requested = True
                controls.paused = False
                controls.wake()
                try:
                    await asyncio.wait_for(gen_task, timeout=3.0)
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    gen_task.cancel()
            gen_task = None

        async def _run_generation(cfg: GenerationConfig) -> None:
            try:
                async for item in engine.stream_generate(cfg, controls):
                    if isinstance(item, ActivationFrame):
                        src_key = (
                            "mlp"
                            if item.meta.get("neuron_source", item.meta.get("source")) == "mlp"
                            else "residual"
                        )
                        if item.neurons_u8.ndim == 2 and item.neurons_u8.size > 0:
                            buf = coact_buf[src_key]
                            if buf and buf[0].shape != item.neurons_u8.shape:
                                buf.clear()
                            buf.append(item.neurons_u8)
                        await ws.send_bytes(pack_frame(item))
                    else:
                        await ws.send_text(json.dumps(item))
            except WebSocketDisconnect:
                pass
            except asyncio.CancelledError:
                pass
            except Exception as exc:  # noqa: BLE001
                try:
                    await ws.send_text(json.dumps({"type": "error", "message": str(exc)}))
                except Exception:  # noqa: BLE001
                    pass

        try:
            while True:
                raw_msg = await ws.receive_text()
                msg = json.loads(raw_msg)
                cmd = msg.get("type")

                if cmd == "generate":
                    await _stop_active()
                    coact_buf["mlp"].clear()
                    coact_buf["residual"].clear()
                    raw_source = msg.get("source", "mlp")
                    valid_source = (
                        raw_source
                        if raw_source in ("mlp", "residual", "experts", "logit_lens")
                        else "mlp"
                    )
                    raw_norm = msg.get("norm_mode", "delta")
                    valid_norm = raw_norm if raw_norm in ("delta", "raw") else "delta"
                    controls = LiveControls(
                        source=valid_source,
                        norm_mode=valid_norm,
                        logit_lens=bool(msg.get("logit_lens", True)),
                        max_tps=max(0.0, float(msg.get("max_tps", 0.0))),
                        steering=steering,
                    )
                    cfg = GenerationConfig(
                        prompt=str(msg.get("prompt", "Explain how transformer attention works.")),
                        max_new_tokens=max(1, min(512, int(msg.get("max_new_tokens", 128)))),
                        temperature=float(msg.get("temperature", 0.7)),
                        top_p=float(msg.get("top_p", 0.9)),
                        top_k=int(msg.get("top_k", 40)),
                        repetition_penalty=float(msg.get("repetition_penalty", 1.08)),
                        use_chat_template=bool(msg.get("use_chat_template", True)),
                        enable_thinking=bool(msg.get("enable_thinking", False)),
                        source=controls.source,
                        norm_mode=controls.norm_mode,
                        logit_lens=controls.logit_lens,
                        max_tps=controls.max_tps,
                    )
                    gen_task = asyncio.create_task(_run_generation(cfg))

                elif cmd == "stop":
                    await _stop_active()
                    await ws.send_text(json.dumps({"type": "stopped"}))

                elif cmd == "pause":
                    controls.paused = True
                    await ws.send_text(json.dumps({"type": "paused", "paused": True}))

                elif cmd == "resume":
                    controls.paused = False
                    controls.wake()
                    await ws.send_text(json.dumps({"type": "paused", "paused": False}))

                elif cmd == "step":
                    controls.paused = True
                    controls.step_once = True
                    controls.wake()

                elif cmd == "config":
                    if "source" in msg and msg["source"] in ("mlp", "residual", "experts", "logit_lens"):
                        controls.source = msg["source"]
                    if "norm_mode" in msg and msg["norm_mode"] in ("delta", "raw"):
                        controls.norm_mode = msg["norm_mode"]
                    if "logit_lens" in msg:
                        controls.logit_lens = bool(msg["logit_lens"])
                    if "max_tps" in msg:
                        controls.max_tps = max(0.0, float(msg["max_tps"]))

                elif cmd == "steer":
                    op = str(msg.get("op", "paint")).lower()
                    target = str(msg.get("target", "mlp")).lower()
                    if op == "clear":
                        snap = steering.clear(target if target in ("mlp", "residual", "all") else "all")
                    elif op == "set":
                        entries = msg.get("entries") or []
                        snap = steering.set_entries(target, entries if isinstance(entries, list) else [])
                    else:
                        entries = msg.get("entries") or []
                        snap = steering.paint(target, entries if isinstance(entries, list) else [])
                    await ws.send_text(
                        json.dumps({"type": "steering_state", "summary": snap.summary()})
                    )

                elif cmd == "topology":
                    mode = str(msg.get("mode", "weights")).lower()
                    req_src = "mlp" if msg.get("source", "mlp") == "mlp" else "residual"
                    if mode == "coact":
                        frames_list = list(coact_buf[req_src])
                        if len(frames_list) < 2:
                            await ws.send_text(
                                json.dumps(
                                    {
                                        "type": "topology_status",
                                        "mode": "coact",
                                        "source": req_src,
                                        "ok": False,
                                        "message": "Stream at least 2 tokens to compute live co-activation map.",
                                    }
                                )
                            )
                        else:
                            stacked = np.stack(frames_list, axis=0)
                            topo = await asyncio.to_thread(compute_coactivation_topology, stacked)
                            topo["source"] = req_src
                            payload = serialize_topology_payload(topo)
                            payload["type"] = "topology"
                            await ws.send_text(json.dumps(payload))
                    else:
                        payload = await api_topology(req_src)
                        payload["type"] = "topology"
                        await ws.send_text(json.dumps(payload))
        except WebSocketDisconnect:
            await _stop_active()
        finally:
            await _stop_active()

    return app
