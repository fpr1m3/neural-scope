"""FastAPI + binary WebSocket server for Neural Scope."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable
import json
from pathlib import Path
import secrets
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from neural_scope import __version__
from neural_scope.engine import GenerationConfig, LiveControls
from neural_scope.manager import EngineManager, EngineSpec, build_engine
from neural_scope.protocol import ActivationFrame, pack_frame
from neural_scope.sae import NeuronpediaLabelCache, SAESpec, SAESteeringManager
from neural_scope.steering import SteeringManager
from neural_scope.topology import compute_coactivation_topology, serialize_topology_payload

STATIC_DIR = Path(__file__).parent / "static"
COACT_HISTORY_MAX = 64


def _extract_http_token(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    hdr = request.headers.get("x-neural-scope-token")
    if hdr:
        return hdr.strip()
    q = request.query_params.get("token")
    return q.strip() if q else None


def _extract_ws_token(ws: WebSocket) -> str | None:
    auth = ws.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    hdr = ws.headers.get("x-neural-scope-token")
    if hdr:
        return hdr.strip()
    q = ws.query_params.get("token")
    return q.strip() if q else None


def _token_matches(provided: str | None, expected: str | None) -> bool:
    if not expected:
        return True
    if not provided:
        return False
    return secrets.compare_digest(provided, expected)


def create_app(
    engine: Any,
    *,
    allow_model_switch: bool = True,
    api_token: str | None = None,
    engine_factory: Callable[[EngineSpec], Any] | None = None,
) -> FastAPI:
    """Create the FastAPI app wired to a loaded inference engine (or EngineManager)."""
    app = FastAPI(title="Neural Scope", version=__version__)
    token_secret = api_token.strip() if api_token and api_token.strip() else None

    if isinstance(engine, EngineManager):
        manager = engine
    else:
        manager = EngineManager(
            engine,
            factory=engine_factory or build_engine,
            allow_model_switch=allow_model_switch,
            on_engine_change=lambda eng: setattr(app.state, "engine", eng),
        )

    label_cache = NeuronpediaLabelCache()
    app.state.manager = manager
    app.state.engine = manager.engine
    app.state.api_token = token_secret
    app.state.sae_label_cache = label_cache

    def _require_http_auth(request: Request) -> None:
        if not _token_matches(_extract_http_token(request), token_secret):
            raise HTTPException(status_code=401, detail="Invalid or missing Neural Scope token.")

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def api_health() -> dict[str, Any]:
        info = manager.info()
        return {
            "status": "ok",
            "version": __version__,
            "loading": manager.is_loading,
            "model_id": info.get("model_id"),
            "has_sae": bool(info.get("has_sae")),
            "auth_required": bool(token_secret),
        }

    @app.get("/api/info")
    async def api_info(request: Request) -> dict[str, Any]:
        _require_http_auth(request)
        return manager.info()

    @app.get("/api/models")
    async def api_models(request: Request) -> dict[str, Any]:
        _require_http_auth(request)
        return manager.status_payload()

    @app.post("/api/models/load")
    async def api_models_load(request: Request) -> dict[str, Any]:
        _require_http_auth(request)
        try:
            body = await request.json()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object.")

        try:
            spec = EngineSpec.from_payload(body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            return await manager.switch_model(spec)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"Model load failed: {exc}") from exc

    @app.get("/api/sae")
    async def api_sae(request: Request) -> dict[str, Any]:
        _require_http_auth(request)
        return manager.sae_catalog_payload()

    @app.post("/api/sae/load")
    async def api_sae_load(request: Request) -> dict[str, Any]:
        _require_http_auth(request)
        try:
            body = await request.json()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object.")
        try:
            spec = SAESpec.from_payload(body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            return await manager.load_sae(spec)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"SAE load failed: {exc}") from exc

    @app.post("/api/sae/unload")
    async def api_sae_unload(request: Request) -> dict[str, Any]:
        _require_http_auth(request)
        try:
            return await manager.unload_sae()
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    async def _compute_topology_payload(source: str = "mlp") -> dict[str, Any]:
        eff_src = "mlp" if source == "mlp" else "residual"
        active_engine = manager.engine
        if active_engine is None:
            return serialize_topology_payload(
                {
                    "source": eff_src,
                    "mode": "weights",
                    "n_layers": 0,
                    "n_neurons": 0,
                    "shared_across_layers": True,
                    "method": "No model loaded",
                    "perm": np.zeros((0, 0), dtype=np.int32),
                }
            )
        get_topo = getattr(active_engine, "get_topology", None)
        if callable(get_topo):
            topo = await asyncio.to_thread(get_topo, eff_src)
            return serialize_topology_payload(topo)
        info = active_engine.info()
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

    @app.get("/api/topology")
    async def api_topology(request: Request, source: str = "mlp") -> dict[str, Any]:
        _require_http_auth(request)
        return await _compute_topology_payload(source)

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        if not _token_matches(_extract_ws_token(ws), token_secret):
            await ws.close(code=4401, reason="Unauthorized")
            return

        await ws.accept()
        await ws.send_text(json.dumps({"type": "model_info", "model": manager.info()}))

        steering = SteeringManager()
        sae_steering = SAESteeringManager()
        controls = LiveControls(steering=steering, sae_steering=sae_steering)
        gen_task: asyncio.Task[None] | None = None
        label_tasks: set[asyncio.Task[None]] = set()
        coact_buf: dict[str, deque[np.ndarray]] = {
            "mlp": deque(maxlen=COACT_HISTORY_MAX),
            "residual": deque(maxlen=COACT_HISTORY_MAX),
        }

        def _enrich_sae_labels(sae_meta: dict[str, Any]) -> None:
            np_model = sae_meta.get("neuronpedia_model")
            np_source = sae_meta.get("neuronpedia_source")
            if not np_model or not np_source:
                return
            missing_ids: list[int] = []
            for bucket in (sae_meta.get("top_features") or [], sae_meta.get("hot_features") or []):
                for feat in bucket:
                    fid = int(feat["id"])
                    cached = label_cache.get_cached(np_model, np_source, fid)
                    if cached is not None:
                        feat.setdefault("label", cached["label"])
                        feat["url"] = cached["url"]
                    elif "label" not in feat:
                        missing_ids.append(fid)

            if not missing_ids:
                return

            uniq = list(dict.fromkeys(missing_ids))[:16]

            async def _bg_fetch() -> None:
                try:
                    resolved = await label_cache.fetch_missing(np_model, np_source, uniq)
                    if resolved:
                        await ws.send_text(
                            json.dumps(
                                {
                                    "type": "sae_labels",
                                    "neuronpedia_model": np_model,
                                    "neuronpedia_source": np_source,
                                    "labels": {str(k): v for k, v in resolved.items()},
                                }
                            )
                        )
                except Exception:  # noqa: BLE001
                    pass

            t = asyncio.create_task(_bg_fetch())
            label_tasks.add(t)
            t.add_done_callback(label_tasks.discard)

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

        manager.register_client(ws, _stop_active)

        async def _run_generation(cfg: GenerationConfig) -> None:
            active_engine = manager.engine
            if active_engine is None:
                await ws.send_text(
                    json.dumps({"type": "error", "message": "No model is currently loaded."})
                )
                return
            try:
                async for item in active_engine.stream_generate(cfg, controls):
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
                        sae_meta = item.meta.get("sae")
                        if isinstance(sae_meta, dict):
                            _enrich_sae_labels(sae_meta)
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

                if cmd == "ping":
                    await ws.send_text(json.dumps({"type": "pong"}))

                elif cmd == "list_models":
                    payload = manager.status_payload()
                    payload["type"] = "models_catalog"
                    await ws.send_text(json.dumps(payload))

                elif cmd == "list_sae":
                    payload = manager.sae_catalog_payload()
                    payload["type"] = "sae_catalog"
                    await ws.send_text(json.dumps(payload))

                elif cmd == "load_model":
                    try:
                        spec = EngineSpec.from_payload(msg)
                    except ValueError as exc:
                        await ws.send_text(json.dumps({"type": "error", "message": str(exc)}))
                        continue
                    coact_buf["mlp"].clear()
                    coact_buf["residual"].clear()
                    steering.clear("all")
                    sae_steering.clear()

                    async def _run_model_switch(target_spec: EngineSpec) -> None:
                        try:
                            await manager.switch_model(target_spec)
                        except Exception as exc:  # noqa: BLE001
                            try:
                                await ws.send_text(
                                    json.dumps({"type": "error", "message": str(exc)})
                                )
                            except Exception:  # noqa: BLE001
                                pass

                    asyncio.create_task(_run_model_switch(spec))

                elif cmd == "load_sae":
                    try:
                        sae_spec = SAESpec.from_payload(msg)
                    except ValueError as exc:
                        await ws.send_text(
                            json.dumps({"type": "sae_loading", "status": "error", "message": str(exc)})
                        )
                        continue
                    sae_steering.clear()

                    async def _run_sae_load(target_sae: SAESpec) -> None:
                        try:
                            await manager.load_sae(target_sae)
                        except Exception as exc:  # noqa: BLE001
                            try:
                                await ws.send_text(
                                    json.dumps(
                                        {"type": "sae_loading", "status": "error", "message": str(exc)}
                                    )
                                )
                            except Exception:  # noqa: BLE001
                                pass

                    asyncio.create_task(_run_sae_load(sae_spec))

                elif cmd == "unload_sae":
                    sae_steering.clear()
                    try:
                        await manager.unload_sae()
                        await ws.send_text(
                            json.dumps({"type": "sae_steering_state", "summary": sae_steering.summary()})
                        )
                    except Exception as exc:  # noqa: BLE001
                        await ws.send_text(json.dumps({"type": "error", "message": str(exc)}))

                elif cmd == "steer_sae":
                    op = str(msg.get("op", "set")).lower()
                    try:
                        if op == "clear":
                            summary = sae_steering.clear()
                        elif op == "remove":
                            summary = sae_steering.remove_feature(int(msg.get("feature_id", -1)))
                        else:
                            summary = sae_steering.set_feature(
                                int(msg.get("feature_id", -1)),
                                mode=str(msg.get("mode", "boost")),
                                strength=float(msg.get("strength", 15.0)),
                                label=str(msg.get("label", "")),
                            )
                        await ws.send_text(
                            json.dumps({"type": "sae_steering_state", "summary": summary})
                        )
                    except ValueError as exc:
                        await ws.send_text(json.dumps({"type": "error", "message": str(exc)}))

                elif cmd == "generate":
                    if manager.is_loading or manager.engine is None:
                        await ws.send_text(
                            json.dumps(
                                {
                                    "type": "error",
                                    "message": "Model is currently loading; please wait.",
                                }
                            )
                        )
                        continue
                    await _stop_active()
                    coact_buf["mlp"].clear()
                    coact_buf["residual"].clear()
                    raw_source = msg.get("source", "mlp")
                    valid_source = (
                        raw_source
                        if raw_source in ("mlp", "residual", "experts", "logit_lens", "sae")
                        else "mlp"
                    )
                    raw_norm = msg.get("norm_mode", "delta")
                    valid_norm = raw_norm if raw_norm in ("delta", "raw") else "delta"
                    raw_coda = msg.get("coda_lens_mode", "block_final")
                    valid_coda = (
                        raw_coda
                        if raw_coda in ("block_final", "full_coda", "raw")
                        else "block_final"
                    )
                    raw_loop_passes = msg.get("loop_passes")
                    loop_passes: int | None = None
                    if raw_loop_passes is not None:
                        try:
                            loop_passes = max(1, min(8, int(raw_loop_passes)))
                        except (TypeError, ValueError):
                            loop_passes = None
                    controls = LiveControls(
                        source=valid_source,
                        norm_mode=valid_norm,
                        logit_lens=bool(msg.get("logit_lens", True)),
                        coda_lens_mode=valid_coda,
                        max_tps=max(0.0, float(msg.get("max_tps", 0.0))),
                        steering=steering,
                        sae_steering=sae_steering,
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
                        coda_lens_mode=controls.coda_lens_mode,
                        loop_passes=loop_passes,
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
                    if "source" in msg and msg["source"] in ("mlp", "residual", "experts", "logit_lens", "sae"):
                        controls.source = msg["source"]
                    if "norm_mode" in msg and msg["norm_mode"] in ("delta", "raw"):
                        controls.norm_mode = msg["norm_mode"]
                    if "logit_lens" in msg:
                        controls.logit_lens = bool(msg["logit_lens"])
                    if "coda_lens_mode" in msg and msg["coda_lens_mode"] in ("block_final", "full_coda", "raw"):
                        controls.coda_lens_mode = msg["coda_lens_mode"]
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
                        payload = await _compute_topology_payload(req_src)
                        payload["type"] = "topology"
                        await ws.send_text(json.dumps(payload))
        except WebSocketDisconnect:
            await _stop_active()
        finally:
            manager.unregister_client(ws)
            await _stop_active()

    return app
