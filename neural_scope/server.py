"""FastAPI + binary WebSocket server for Neural Scope."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from neural_scope import __version__
from neural_scope.engine import GenerationConfig, LiveControls
from neural_scope.protocol import ActivationFrame, pack_frame

STATIC_DIR = Path(__file__).parent / "static"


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

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        await ws.send_text(json.dumps({"type": "model_info", "model": engine.info()}))

        controls = LiveControls()
        gen_task: asyncio.Task[None] | None = None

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
        except WebSocketDisconnect:
            await _stop_active()
        finally:
            await _stop_active()

    return app
