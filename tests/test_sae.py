"""Comprehensive unit & integration tests for Sparse Autoencoder (SAE) Features."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from neural_scope.engine import (
    DemoInferenceEngine,
    DemoMoEInferenceEngine,
    GenerationConfig,
    LiveControls,
    PyTorchInferenceEngine,
    build_tiny_qwen_model,
)
from neural_scope.manager import EngineManager
from neural_scope.protocol import unpack_frame
from neural_scope.sae import (
    DemoSAEAnalyzer,
    SAESpec,
    SAESteeringManager,
    SparseAutoencoder,
    build_toy_sae,
    load_sae_from_spec,
)
from neural_scope.server import create_app


def test_sparse_autoencoder_architectures_and_steering_math():
    d_model, d_sae = 16, 32
    torch.manual_seed(0)
    w_enc = torch.randn(d_model, d_sae)
    b_enc = torch.zeros(d_sae)
    w_dec = torch.nn.functional.normalize(torch.randn(d_sae, d_model), dim=-1)
    b_dec = torch.zeros(d_model)
    threshold = torch.full((d_sae,), 0.25)

    # 1) JumpReLU
    sae_jr = SparseAutoencoder(
        w_enc=w_enc,
        b_enc=b_enc,
        w_dec=w_dec,
        b_dec=b_dec,
        threshold=threshold,
        architecture="jump_relu",
        layer=2,
        sae_id="test-jumprelu",
    )
    h = torch.randn(d_model)
    acts = sae_jr.encode(h)
    pre = h @ w_enc + b_enc
    expected = torch.where(pre > 0.25, pre, torch.zeros_like(pre))
    assert torch.allclose(acts, expected, atol=1e-5)

    # 2) TopK
    sae_tk = SparseAutoencoder(
        w_enc=w_enc,
        b_enc=b_enc,
        w_dec=w_dec,
        b_dec=b_dec,
        architecture="topk",
        top_k=5,
        layer=2,
        sae_id="test-topk",
    )
    acts_tk = sae_tk.encode(h)
    assert int((acts_tk > 0).sum().item()) <= 5

    # 3) Steering delta: boost, suppress, and exact ablation
    steer_mgr = SAESteeringManager()
    active_ids = torch.nonzero(acts > 0, as_tuple=False).flatten().tolist()
    assert active_ids, "Expected at least one active feature"
    fid = active_ids[0]

    # Boost adds +strength * W_dec[fid]
    steer_mgr.set_feature(fid, mode="boost", strength=4.0, label="test concept")
    delta_boost = sae_jr.compute_steering_delta(steer_mgr.snapshot(), h)
    assert delta_boost is not None
    assert torch.allclose(delta_boost, 4.0 * w_dec[fid], atol=1e-5)

    # Suppress subtracts strength * W_dec[fid]
    steer_mgr.set_feature(fid, mode="suppress", strength=3.0)
    delta_sup = sae_jr.compute_steering_delta(steer_mgr.snapshot(), h)
    assert delta_sup is not None
    assert torch.allclose(delta_sup, -3.0 * w_dec[fid], atol=1e-5)

    # Ablate subtracts act[fid] * W_dec[fid]
    steer_mgr.set_feature(fid, mode="ablate", strength=0.0)
    delta_abl = sae_jr.compute_steering_delta(steer_mgr.snapshot(), h)
    assert delta_abl is not None
    assert torch.allclose(delta_abl, -acts[fid] * w_dec[fid], atol=1e-5)

    # Analyze token emits bounded metrics and top_features
    meta = sae_jr.analyze_token(h, top_k=8)
    assert meta["layer"] == 2
    assert meta["d_sae"] == d_sae
    assert meta["architecture"] == "jumprelu"
    assert meta["l0"] == len(active_ids)
    assert -1.0 <= meta["fve"] <= 1.0
    assert len(meta["top_features"]) == min(8, len(active_ids))


def test_load_sae_from_safetensors_and_npz_roundtrip(tmp_path: Path):
    from safetensors.torch import save_file

    d_model, d_sae = 32, 64
    torch.manual_seed(7)
    w_enc = torch.randn(d_model, d_sae)
    b_enc = torch.zeros(d_sae)
    w_dec = torch.randn(d_sae, d_model)
    b_dec = torch.zeros(d_model)
    threshold = torch.full((d_sae,), 0.1)

    # 1) Gemma Scope 2 style .safetensors + config.json (with layer auto-inference)
    st_dir = tmp_path / "resid_post" / "layer_3_width_64_l0_medium"
    st_dir.mkdir(parents=True)
    st_file = st_dir / "params.safetensors"
    save_file(
        {
            "w_enc": w_enc,
            "b_enc": b_enc,
            "w_dec": w_dec,
            "b_dec": b_dec,
            "threshold": threshold,
        },
        str(st_file),
    )
    (st_dir / "config.json").write_text(
        json.dumps({"architecture": "jump_relu", "hf_hook_point_in": "model.layers.3.output"}),
        encoding="utf-8",
    )

    spec_st = SAESpec(source="local", filename=str(st_file), layer=-1)
    sae_st = load_sae_from_spec(spec_st, expected_d_model=d_model, n_layers=6, device="cpu")
    assert sae_st.layer == 3
    assert sae_st.d_model == d_model
    assert sae_st.d_sae == d_sae
    assert sae_st.architecture == "jumprelu"

    # 2) Gemma Scope 1 style .npz with transposed encoder.weight (d_sae, d_model)
    npz_file = tmp_path / "layer_4_params.npz"
    np.savez(
        npz_file,
        **{
            "encoder.weight": w_enc.T.numpy(),
            "encoder.bias": b_enc.numpy(),
            "decoder.weight": w_dec.T.numpy(),
            "decoder.bias": b_dec.numpy(),
            "threshold": threshold.numpy(),
        },
    )
    spec_npz = SAESpec(source="local", filename=str(npz_file), layer=-1)
    sae_npz = load_sae_from_spec(spec_npz, expected_d_model=d_model, n_layers=6, device="cpu")
    assert sae_npz.layer == 4
    assert sae_npz.w_enc.shape == (d_model, d_sae)
    assert sae_npz.w_dec.shape == (d_sae, d_model)
    assert sae_npz.architecture == "jumprelu"

    # Dimension mismatch should raise a clear ValueError
    with pytest.raises(ValueError, match="input dimension"):
        load_sae_from_spec(spec_st, expected_d_model=999, n_layers=6, device="cpu")


def test_tiny_pytorch_engine_sae_telemetry_and_causal_steering():
    model, tok = build_tiny_qwen_model()
    engine = PyTorchInferenceEngine(
        model_id="tiny-sae-test",
        device="cpu",
        dtype="fp32",
        model=model,
        tokenizer=tok,
    )
    toy_sae = build_toy_sae(d_model=engine.hidden_dim, d_sae=256, layer=3, device="cpu", dtype=torch.float32)
    info = engine.attach_sae(toy_sae)
    assert info["layer"] == 3
    assert info["d_sae"] == 256
    assert engine.info()["has_sae"] is True

    async def _run(steer_mgr: SAESteeringManager | None = None):
        controls = LiveControls(source="sae", sae_steering=steer_mgr or SAESteeringManager())
        cfg = GenerationConfig(
            prompt="hello world",
            max_new_tokens=3,
            temperature=0.0,
            use_chat_template=False,
            source="sae",
        )
        frames = []
        async for item in engine.stream_generate(cfg, controls):
            if hasattr(item, "meta"):
                frames.append(item)
        return frames

    baseline_frames = asyncio.run(_run())
    assert len(baseline_frames) >= 2
    sae_meta = baseline_frames[0].meta.get("sae")
    assert sae_meta is not None
    assert sae_meta["layer"] == 3
    assert sae_meta["d_sae"] == 256
    assert len(sae_meta["top_features"]) > 0
    base_top_logit = baseline_frames[0].meta["top_logits"][0]

    # Now apply strong concept-level causal steering on feature 0 and confirm logits shift!
    steer = SAESteeringManager()
    steer.set_feature(0, mode="boost", strength=80.0, label="strong test concept")
    steered_frames = asyncio.run(_run(steer))
    steered_top_logit = steered_frames[0].meta["top_logits"][0]
    assert (
        steered_top_logit["id"] != base_top_logit["id"]
        or abs(steered_top_logit["prob"] - base_top_logit["prob"]) > 1e-3
    ), "Expected SAE concept steering to causally perturb downstream logits"

    # Detach SAE cleanly
    engine.detach_sae()
    assert engine.info()["has_sae"] is False
    detached_frames = asyncio.run(_run())
    assert "sae" not in detached_frames[0].meta


def test_demo_engine_and_ws_sae_hotplug_and_steering():
    model, tok = build_tiny_qwen_model()
    engine = PyTorchInferenceEngine(
        model_id="tiny-ws-sae",
        device="cpu",
        dtype="fp32",
        model=model,
        tokenizer=tok,
    )
    manager = EngineManager(engine)
    app = create_app(manager)
    client = TestClient(app)

    # Initially no SAE attached
    r0 = client.get("/api/sae")
    assert r0.status_code == 200
    body0 = r0.json()
    assert body0["active_sae"] is None
    assert any(p["source"] == "toy" for p in body0["presets"])

    # Attach Toy SAE via REST without reloading LLM
    r_load = client.post("/api/sae/load", json={"source": "toy", "layer": 2, "d_sae": 128})
    assert r_load.status_code == 200
    assert r_load.json()["sae"]["layer"] == 2
    assert r_load.json()["sae"]["d_sae"] == 128
    assert client.get("/api/health").json()["has_sae"] is True

    # Test WebSocket list_sae, steer_sae, generate with source='sae', and unload_sae
    with client.websocket_connect("/ws") as ws:
        hello = json.loads(ws.receive_text())
        assert hello["type"] == "model_info"
        assert hello["model"]["has_sae"] is True

        ws.send_text(json.dumps({"type": "list_sae"}))
        cat = json.loads(ws.receive_text())
        assert cat["type"] == "sae_catalog"
        assert cat["active_sae"]["layer"] == 2

        ws.send_text(
            json.dumps(
                {
                    "type": "steer_sae",
                    "op": "set",
                    "feature_id": 7,
                    "mode": "boost",
                    "strength": 15.0,
                    "label": "Test Feature",
                }
            )
        )
        st = json.loads(ws.receive_text())
        assert st["type"] == "sae_steering_state"
        assert st["summary"]["active_count"] == 1
        assert st["summary"]["entries"][0]["feature_id"] == 7

        ws.send_text(
            json.dumps(
                {
                    "type": "generate",
                    "prompt": "test",
                    "max_new_tokens": 2,
                    "source": "sae",
                    "max_tps": 0,
                }
            )
        )
        got_sae_frame = False
        for _ in range(12):
            msg = ws.receive()
            if msg.get("bytes") is not None:
                frame = unpack_frame(msg["bytes"])
                assert "sae" in frame.meta
                assert frame.meta["sae"]["layer"] == 2
                got_sae_frame = True
            elif msg.get("text") is not None:
                data = json.loads(msg["text"])
                if data.get("type") == "session_end":
                    break
        assert got_sae_frame

        ws.send_text(json.dumps({"type": "unload_sae"}))
        seen_unloaded = False
        for _ in range(5):
            data = json.loads(ws.receive_text())
            if data.get("type") == "model_info" and data["model"]["has_sae"] is False:
                seen_unloaded = True
                break
        assert seen_unloaded


def test_demo_engines_ship_builtin_sae_concepts():
    for eng in (DemoInferenceEngine(), DemoMoEInferenceEngine()):
        info = eng.info()
        assert info["has_sae"] is True
        assert info["sae"]["architecture"] == "jumprelu"

        async def _gen_one(e):
            controls = LiveControls(source="sae")
            cfg = GenerationConfig(prompt="Write a Python function", max_new_tokens=3, source="sae", max_tps=0)
            frames = []
            async for item in e.stream_generate(cfg, controls):
                if hasattr(item, "meta"):
                    frames.append(item)
            return frames

        frames = asyncio.run(_gen_one(eng))
        assert frames
        sae = frames[0].meta["sae"]
        assert sae["l0"] > 0
        assert len(sae["top_features"]) > 0
        assert all(isinstance(f.get("label"), str) and len(f["label"]) > 3 for f in sae["top_features"])
