"""FastAPI HTTP + binary WebSocket streaming tests."""

import json

from fastapi.testclient import TestClient

from neural_scope.engine import DemoInferenceEngine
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
