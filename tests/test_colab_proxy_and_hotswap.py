"""Tests for runtime model hot-swapping, token auth, split dev proxy, and Colab notebook."""

from __future__ import annotations

import json
from pathlib import Path
import socket
import threading
import time

from fastapi.testclient import TestClient
import httpx
import pytest
import uvicorn

from neural_scope.engine import DemoInferenceEngine, DemoMoEInferenceEngine
from neural_scope.manager import EngineSpec
from neural_scope.protocol import unpack_frame
from neural_scope.proxy import create_proxy_app, normalize_upstream_urls
from neural_scope.server import create_app


REPO_ROOT = Path(__file__).resolve().parent.parent


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_engine_spec_validation():
    spec = EngineSpec.from_payload({"mode": "demo-moe"})
    assert spec.mode == "demo_moe"

    hf_spec = EngineSpec.from_payload(
        {"mode": "hf", "model_id": "Qwen/Qwen3-4B-Instruct-2507", "load_in_4bit": True, "dtype": "bf16"}
    )
    assert hf_spec.model_id == "Qwen/Qwen3-4B-Instruct-2507"
    assert hf_spec.load_in_4bit is True
    assert hf_spec.dtype == "bf16"

    with pytest.raises(ValueError):
        EngineSpec.from_payload({"mode": "invalid"})
    with pytest.raises(ValueError):
        EngineSpec.from_payload({"mode": "hf", "model_id": "   "})
    with pytest.raises(ValueError):
        EngineSpec.from_payload({"mode": "demo", "dtype": "int8"})


def test_runtime_model_hotswap_rest_and_ws():
    engine = DemoMoEInferenceEngine(n_layers=12, n_experts=32, top_k=4, hidden_dim=128, n_heads=4)
    app = create_app(engine)
    client = TestClient(app)

    # Health & models catalog
    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["loading"] is False

    models_resp = client.get("/api/models")
    assert models_resp.status_code == 200
    catalog = models_resp.json()
    assert catalog["allow_model_switch"] is True
    assert catalog["model"]["is_moe"] is True
    assert len(catalog["presets"]) >= 8

    # Connect WebSocket, verify ping/pong and live model hot-swap via WS + REST
    with client.websocket_connect("/ws") as ws:
        hello = json.loads(ws.receive_text())
        assert hello["type"] == "model_info"
        assert hello["model"]["is_moe"] is True

        ws.send_text(json.dumps({"type": "ping"}))
        assert json.loads(ws.receive_text()) == {"type": "pong"}

        # Hot-swap to Dense Demo via WebSocket command
        ws.send_text(json.dumps({"type": "load_model", "mode": "demo"}))
        loading_msg = json.loads(ws.receive_text())
        assert loading_msg["type"] == "model_loading"
        assert loading_msg["status"] == "loading"

        new_info_msg = json.loads(ws.receive_text())
        assert new_info_msg["type"] == "model_info"
        assert new_info_msg["model"]["is_moe"] is False
        assert new_info_msg["model"]["n_layers"] == 36

        ready_msg = json.loads(ws.receive_text())
        assert ready_msg["type"] == "model_loading"
        assert ready_msg["status"] == "ready"

        # Verify generation runs on the newly hot-swapped Dense model
        ws.send_text(
            json.dumps(
                {
                    "type": "generate",
                    "prompt": "Test post-swap dense stream",
                    "max_new_tokens": 2,
                    "source": "mlp",
                    "max_tps": 1000,
                }
            )
        )
        start = json.loads(ws.receive_text())
        assert start["type"] == "session_start"
        frames = []
        while True:
            msg = ws.receive()
            if msg.get("bytes") is not None:
                frames.append(unpack_frame(msg["bytes"]))
            elif msg.get("text") is not None:
                payload = json.loads(msg["text"])
                if payload["type"] == "session_end":
                    break
        assert len(frames) == 3
        assert frames[-1].router_u8 is None

    # Hot-swap via REST POST /api/models/load -> tiny real PyTorch MoE
    swap_resp = client.post("/api/models/load", json={"mode": "tiny_moe_test"})
    assert swap_resp.status_code == 200
    body = swap_resp.json()
    assert body["ok"] is True
    assert body["model"]["is_moe"] is True
    assert body["model"]["model_id"] == "Qwen3-MoE-Tiny-InMemory"
    assert client.get("/api/info").json()["model_id"] == "Qwen3-MoE-Tiny-InMemory"


def test_model_switch_disabled_and_token_auth():
    engine = DemoInferenceEngine(n_layers=6, mlp_dim=128, hidden_dim=64, n_heads=4)
    app = create_app(engine, allow_model_switch=False, api_token="secret-test-tok")
    client = TestClient(app)

    # /api/health stays accessible for liveness checks
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["auth_required"] is True

    # Unauthenticated API & WS are rejected
    assert client.get("/api/info").status_code == 401
    assert client.get("/api/models").status_code == 401
    with pytest.raises(Exception):
        with client.websocket_connect("/ws"):
            pass

    # Authenticated API succeeds, but model switch returns 403 when disabled
    hdrs = {"X-Neural-Scope-Token": "secret-test-tok"}
    assert client.get("/api/info", headers=hdrs).status_code == 200
    resp = client.post("/api/models/load", headers=hdrs, json={"mode": "demo_moe"})
    assert resp.status_code == 403

    # Authenticated WS via query token succeeds
    with client.websocket_connect("/ws?token=secret-test-tok") as ws:
        hello = json.loads(ws.receive_text())
        assert hello["type"] == "model_info"


def test_normalize_upstream_urls():
    assert normalize_upstream_urls("127.0.0.1:8766") == (
        "http://127.0.0.1:8766",
        "ws://127.0.0.1:8766/ws",
    )
    assert normalize_upstream_urls("https://demo.trycloudflare.com/", api_token="abc") == (
        "https://demo.trycloudflare.com",
        "wss://demo.trycloudflare.com/ws?token=abc",
    )
    with pytest.raises(ValueError):
        normalize_upstream_urls("")


def test_split_dev_proxy_end_to_end():
    """Spin up a real upstream FastAPI backend and verify --proxy forwards HTTP + binary WS."""
    upstream_port = _free_port()
    token = "proxy-tok-123"
    upstream_engine = DemoMoEInferenceEngine(
        n_layers=8, n_experts=16, top_k=4, hidden_dim=128, n_heads=4
    )
    upstream_app = create_app(upstream_engine, api_token=token)

    config = uvicorn.Config(
        upstream_app, host="127.0.0.1", port=upstream_port, log_level="error"
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        deadline = time.time() + 10.0
        while time.time() < deadline:
            try:
                r = httpx.get(f"http://127.0.0.1:{upstream_port}/api/health", timeout=0.5)
                if r.status_code == 200:
                    break
            except Exception:
                time.sleep(0.1)
        else:
            pytest.fail("Upstream test server did not start in time")

        proxy_app = create_proxy_app(f"http://127.0.0.1:{upstream_port}", api_token=token)
        with TestClient(proxy_app) as client:
            # Static index served locally with no-store Cache-Control
            r_idx = client.get("/")
            assert r_idx.status_code == 200
            assert "NEURAL SCOPE" in r_idx.text
            assert "no-store" in r_idx.headers.get("cache-control", "")

            r_js = client.get("/static/app.js")
            assert r_js.status_code == 200
            assert "no-store" in r_js.headers.get("cache-control", "")

            # Proxy status reports healthy upstream
            p_status = client.get("/api/proxy-status").json()
            assert p_status["mode"] == "proxy"
            assert p_status["ok"] is True

            # Proxied /api/info and /api/models transparently inject token
            r_info = client.get("/api/info")
            assert r_info.status_code == 200
            assert r_info.json()["is_moe"] is True
            assert r_info.json()["n_layers"] == 8

            # Proxied /ws carries text JSON + binary NSCP activation frames end-to-end
            with client.websocket_connect("/ws") as ws:
                hello = json.loads(ws.receive_text())
                assert hello["type"] == "model_info"
                assert hello["model"]["is_moe"] is True

                ws.send_text(json.dumps({"type": "list_models"}))
                catalog = json.loads(ws.receive_text())
                assert catalog["type"] == "models_catalog"
                assert catalog["proxy"]["mode"] == "proxy"
                assert catalog["proxy"]["upstream"] == f"http://127.0.0.1:{upstream_port}"
                assert len(catalog["presets"]) >= 8

                ws.send_text(
                    json.dumps(
                        {
                            "type": "generate",
                            "prompt": "Verify proxy binary streaming",
                            "max_new_tokens": 3,
                            "source": "experts",
                            "max_tps": 1000,
                        }
                    )
                )
                start = json.loads(ws.receive_text())
                assert start["type"] == "session_start"

                frames = []
                while True:
                    msg = ws.receive()
                    if msg.get("bytes") is not None:
                        frames.append(unpack_frame(msg["bytes"]))
                    elif msg.get("text") is not None:
                        payload = json.loads(msg["text"])
                        if payload["type"] == "session_end":
                            break

                assert len(frames) == 4  # 1 prefill + 3 generated tokens
                assert frames[-1].router_u8 is not None
                assert frames[-1].router_u8.shape == (8, 16)

            # Proxied POST /api/models/load hot-swaps upstream model cleanly
            swap = client.post("/api/models/load", json={"mode": "demo"})
            assert swap.status_code == 200
            assert swap.json()["model"]["is_moe"] is False
            assert client.get("/api/info").json()["is_moe"] is False
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def test_colab_notebook_structure():
    nb_path = REPO_ROOT / "notebooks" / "colab_backend.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["metadata"].get("accelerator") == "GPU"
    assert len(nb["cells"]) >= 4
    all_source = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "tailcat serve" in all_source
    assert "neural-scope --proxy" in all_source
    assert "/api/models/load" in all_source
    assert "cloudflared" in all_source


def test_release_engine_memory_drops_pytorch_model_and_hooks():
    """Verify release_engine_memory breaks all reference cycles so PyTorch models & hooks are GC'd."""
    import gc
    import weakref

    from neural_scope.manager import EngineSpec, build_engine, release_engine_memory

    engine = build_engine(EngineSpec(mode="tiny_moe_test", device="cpu", dtype="fp32"))
    model_ref = weakref.ref(engine.model)
    hooks_ref = weakref.ref(engine.hooks)

    release_engine_memory(engine)
    del engine
    gc.collect()

    assert model_ref() is None, "PyTorch model was still referenced after release_engine_memory()"
    assert hooks_ref() is None, "TransformerHookBank was still referenced after release_engine_memory()"

