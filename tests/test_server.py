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
        assert start["token0_is_special"] is True
        assert start["token0_is_bos"] is False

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
        for idx, f in enumerate(frames):
            assert f.meta["source"] == "mlp"
            assert f.meta["neuron_source"] == "mlp"
            assert "sampled_token" in f.meta
            top_ids = [item["id"] for item in f.meta["top_logits"]]
            assert len(set(top_ids)) == len(top_ids)  # No runner-up ID collisions
            if idx + 1 < len(frames):
                assert f.meta["sampled_token"]["id"] == frames[idx + 1].meta["token_id"]
                assert f.meta["sampled_token"]["text"] == frames[idx + 1].meta["token_text"]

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
    assert info["has_final_norm"] is True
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
        assert start["token0_is_special"] is True
        assert start["token0_is_bos"] is False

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
        for idx, f in enumerate(frames):
            # Requested source was "logit_lens", so actual captured neuron source must be "residual"
            assert f.meta["source"] == "residual"
            assert f.meta["neuron_source"] == "residual"
            assert "sampled_token" in f.meta
            top_ids = [item["id"] for item in f.meta["top_logits"]]
            assert len(set(top_ids)) == len(top_ids)  # No runner-up ID collisions
            if idx + 1 < len(frames):
                assert f.meta["sampled_token"]["id"] == frames[idx + 1].meta["token_id"]
                assert f.meta["sampled_token"]["text"] == frames[idx + 1].meta["token_text"]

        last = frames[-1]
        assert last.router_u8 is not None
        assert last.router_u8.shape == (48, 128)
        assert last.meta["moe"]["top_k"] == 8
        assert last.meta["moe"]["scoring_func"] == "softmax"
        assert last.meta["moe"]["routed_scaling_factor"] == 1.0
        assert len(last.meta["moe"]["topk_indices"]) == 48
        assert len(last.meta["moe"]["hot_experts"]) > 0
        lens = last.meta["logit_lens"]
        assert len(lens["topk_tokens"]) == 48
        assert len(lens["target_probs"]) == 48
        assert lens["target_ranks"][-1] == 1
        assert lens["kl_to_final"][-1] == 0.0
        assert 0 <= lens["crystallize_layer"] < 48


def test_ws_generate_forwards_repetition_penalty_and_validates_controls():
    """Verify server forwards repetition_penalty and validates source/norm_mode in generate."""
    captured = []

    class _SpyEngine:
        def info(self):
            return {"mode": "spy", "n_layers": 2, "is_moe": False, "has_logit_lens": False}

        async def stream_generate(self, cfg, controls):
            captured.append((cfg, controls))
            yield {"type": "session_start", "prompt": cfg.prompt, "prompt_tokens": ["hi"], "prompt_len": 1}
            yield {"type": "session_end", "total_tokens": 1}

    app = create_app(_SpyEngine())
    client = TestClient(app)

    with client.websocket_connect("/ws") as ws:
        _ = json.loads(ws.receive_text())  # model_info
        ws.send_text(
            json.dumps(
                {
                    "type": "generate",
                    "prompt": "test",
                    "repetition_penalty": 1.25,
                    "source": "invalid_source",
                    "norm_mode": "invalid_norm",
                }
            )
        )
        start = json.loads(ws.receive_text())
        assert start["type"] == "session_start"
        end = json.loads(ws.receive_text())
        assert end["type"] == "session_end"

    assert len(captured) == 1
    cfg, controls = captured[0]
    assert cfg.repetition_penalty == 1.25
    assert cfg.source == "mlp"
    assert controls.source == "mlp"
    assert cfg.norm_mode == "delta"
    assert controls.norm_mode == "delta"


def test_http_and_ws_demo_loop_stream_and_pass_switch():
    """Verify DemoLoopMoEInferenceEngine WS streaming, Coda Lens modes, dynamic pass switching, and presets."""
    from neural_scope.engine import DemoLoopMoEInferenceEngine
    from neural_scope.manager import MODEL_PRESETS

    preset_ids = {p["id"] for p in MODEL_PRESETS}
    assert "demo-loop" in preset_ids
    assert "inkling2-mini-4bit" in preset_ids
    assert "inkling2-varloop-4bit" in preset_ids

    engine = DemoLoopMoEInferenceEngine(
        n_physical_layers=24,
        loop_start=6,
        loop_end=18,
        loop_num_passes=3,
        n_experts=128,
        top_k=8,
        hidden_dim=128,
        n_heads=8,
    )
    app = create_app(engine)
    client = TestClient(app)

    info = client.get("/api/info").json()
    assert info["is_looped"] is True
    assert info["n_physical_layers"] == 24
    assert info["n_layers"] == 48
    assert info["loop"]["loop_num_passes"] == 3
    assert info["loop"]["pass_boundaries"] == [6, 18, 30, 42]
    assert info["loop"]["can_change_passes"] is True

    with client.websocket_connect("/ws") as ws:
        hello = json.loads(ws.receive_text())
        assert hello["type"] == "model_info"
        assert hello["model"]["is_looped"] is True

        # Request 2 passes with full_coda mode dynamically over WS
        ws.send_text(
            json.dumps(
                {
                    "type": "generate",
                    "prompt": "Trace looped message gates in Python",
                    "max_new_tokens": 4,
                    "source": "experts",
                    "norm_mode": "delta",
                    "logit_lens": True,
                    "coda_lens_mode": "full_coda",
                    "loop_passes": 2,
                    "max_tps": 1000,
                }
            )
        )
        start = json.loads(ws.receive_text())
        assert start["type"] == "session_start"
        assert start["model"]["n_layers"] == 36
        assert start["model"]["loop"]["loop_num_passes"] == 2

        frames = []
        while True:
            msg = ws.receive()
            if "bytes" in msg and msg["bytes"] is not None:
                frames.append(unpack_frame(msg["bytes"]))
            elif "text" in msg and msg["text"] is not None:
                payload = json.loads(msg["text"])
                if payload["type"] == "session_end":
                    break

        assert len(frames) == 5  # 1 prefill + 4 generated tokens
        last = frames[-1]
        assert last.neurons_u8.shape == (36, 128)
        assert last.router_u8 is not None and last.router_u8.shape == (36, 128)
        assert last.attention_u8.shape[:2] == (36, 8)
        assert last.meta["moe"]["scoring_func"] == "sigmoid"
        assert last.meta["moe"]["routed_scaling_factor"] == 8.0
        loop_meta = last.meta["loop"]
        assert loop_meta["num_passes"] == 2
        assert loop_meta["coda_lens_mode"] == "full_coda"
        assert len(loop_meta["coda_lens"]) == 2
        assert loop_meta["pass_gate_open"][0] == 0.0
        assert loop_meta["pass_gate_open"][1] > 0.0

