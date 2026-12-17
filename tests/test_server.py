"""FastAPI HTTP + binary WebSocket streaming tests."""

import json

from fastapi.testclient import TestClient

from neural_scope.engine import DemoInferenceEngine, DemoMoEInferenceEngine
from neural_scope.protocol import unpack_frame
from neural_scope.server import create_app


def test_http_and_ws_demo_stream():
    engine = DemoInferenceEngine(n_layers=12, mlp_dim=256, hidden_dim=128, n_heads=8)
    app = create_app(engine)
    client = TestClient(app)

    # Verify static index and API info
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "NEURAL SCOPE" in r_index.text

    r_info = client.get("/api/info")
    assert r_info.status_code == 200
    assert r_info.json()["n_layers"] == 12
    assert r_info.json()["is_moe"] is False

    # Verify binary WebSocket streaming
    with client.websocket_connect("/ws") as ws:
        hello = json.loads(ws.receive_text())
        assert hello["type"] == "model_info"
        assert hello["model"]["n_layers"] == 12

        ws.send_text(
            json.dumps(
                {
                    "type": "generate",
                    "prompt": "Explain Python ring buffers",
                    "max_new_tokens": 5,
                    "source": "mlp",
                    "norm_mode": "delta",
                    "max_tps": 1000,
                }
            )
        )

        start = json.loads(ws.receive_text())
        assert start["type"] == "session_start"
        assert start["prompt_len"] > 0

        frames = []
        while True:
            msg = ws.receive()
            if "bytes" in msg and msg["bytes"] is not None:
                frames.append(unpack_frame(msg["bytes"]))
            elif "text" in msg and msg["text"] is not None:
                payload = json.loads(msg["text"])
                if payload["type"] == "session_end":
                    break

        assert len(frames) == 6  # 1 prefill + 5 generated tokens
        assert frames[-1].neurons_u8.shape == (12, 256)
        assert frames[-1].attention_u8.shape[:2] == (12, 8)
        assert frames[-1].router_u8 is None
        lens = frames[-1].meta["logit_lens"]
        assert len(lens["topk_tokens"]) == 12
        assert len(lens["target_probs"]) == 12
        assert lens["target_ranks"][-1] == 1
        assert lens["kl_to_final"][-1] == 0.0
        assert 0 <= lens["crystallize_layer"] < 12


def test_http_and_ws_demo_moe_stream():
    engine = DemoMoEInferenceEngine(
        n_layers=48, n_experts=128, top_k=8, hidden_dim=256, n_heads=8
    )
    app = create_app(engine)
    client = TestClient(app)

    r_info = client.get("/api/info")
    assert r_info.status_code == 200
    info = r_info.json()
    assert info["is_moe"] is True
    assert info["has_logit_lens"] is True
    assert info["n_layers"] == 48
    assert info["n_experts"] == 128
    assert info["moe_top_k"] == 8

    with client.websocket_connect("/ws") as ws:
        hello = json.loads(ws.receive_text())
        assert hello["type"] == "model_info"
        assert hello["model"]["is_moe"] is True
        assert hello["model"]["has_logit_lens"] is True

        ws.send_text(
            json.dumps(
                {
                    "type": "generate",
                    "prompt": "Explain Top-8 MoE routing in Python",
                    "max_new_tokens": 6,
                    "source": "logit_lens",
                    "norm_mode": "delta",
                    "logit_lens": True,
                    "max_tps": 1000,
                }
            )
        )

        start = json.loads(ws.receive_text())
        assert start["type"] == "session_start"

        frames = []
        while True:
            msg = ws.receive()
            if "bytes" in msg and msg["bytes"] is not None:
                frames.append(unpack_frame(msg["bytes"]))
            elif "text" in msg and msg["text"] is not None:
                payload = json.loads(msg["text"])
                if payload["type"] == "session_end":
                    break

        assert len(frames) == 7  # 1 prefill + 6 generated tokens
        last = frames[-1]
        assert last.router_u8 is not None
        assert last.router_u8.shape == (48, 128)
        assert last.meta["moe"]["top_k"] == 8
        assert len(last.meta["moe"]["topk_indices"]) == 48
        assert len(last.meta["moe"]["hot_experts"]) > 0
        lens = last.meta["logit_lens"]
        assert len(lens["topk_tokens"]) == 48
        assert len(lens["target_probs"]) == 48
        assert lens["target_ranks"][-1] == 1
        assert lens["kl_to_final"][-1] == 0.0
        assert 0 <= lens["crystallize_layer"] < 48
