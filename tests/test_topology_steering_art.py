"""Tests for cortical/topographic sorting, causal PyTorch activation steering, and 3D Art Studio."""

from __future__ import annotations

import asyncio
import base64
import json

import numpy as np
from fastapi.testclient import TestClient

from neural_scope.art_engine import ART_SCENES, ArtStudioEngine
from neural_scope.cli import build_parser
from neural_scope.engine import (
    DemoInferenceEngine,
    GenerationConfig,
    LiveControls,
    PyTorchInferenceEngine,
    build_tiny_qwen3_moe_model,
    build_tiny_qwen_model,
)
from neural_scope.protocol import ActivationFrame, unpack_frame
from neural_scope.server import create_app
from neural_scope.steering import SteeringManager
from neural_scope.topology import (
    SLAB_COLS,
    compute_2d_cortical_order,
    compute_coactivation_topology,
    serialize_topology_payload,
)


def _decode_perm(payload: dict) -> np.ndarray:
    raw = base64.b64decode(payload["perm_i32_b64"])
    arr = np.frombuffer(raw, dtype="<i4")
    if payload["shared_across_layers"]:
        return arr.reshape((payload["n_neurons"],))
    return arr.reshape((payload["n_layers"], payload["n_neurons"]))


def test_2d_cortical_order_bijection_and_axes():
    rng = np.random.default_rng(7)
    # Larger than SLAB_COLS (3 rows of 128)
    coords = rng.normal(size=(384, 2)).astype(np.float32)
    perm = compute_2d_cortical_order(coords, cols=SLAB_COLS)
    assert perm.shape == (384,)
    assert perm.dtype == np.int32
    assert set(perm.tolist()) == set(range(384))

    # Row-0 max PC1 <= Row-1 min PC1 <= Row-2 min PC1
    assert coords[perm[:128], 0].max() <= coords[perm[128:256], 0].min() + 1e-6
    assert coords[perm[128:256], 0].max() <= coords[perm[256:], 0].min() + 1e-6
    # Within each 128-wide row, PC2 is monotonically non-decreasing
    for r in range(3):
        band = perm[r * 128 : (r + 1) * 128]
        pc2 = coords[band, 1]
        assert np.all(pc2[:-1] <= pc2[1:] + 1e-6)

    # Edge case: N <= SLAB_COLS sorts cleanly by PC1
    small = rng.normal(size=(64, 2)).astype(np.float32)
    p_small = compute_2d_cortical_order(small, cols=SLAB_COLS)
    assert set(p_small.tolist()) == set(range(64))
    assert np.all(small[p_small, 0][:-1] <= small[p_small, 0][1:] + 1e-6)


def test_real_model_weight_topology_and_coactivation_clustering():
    model, tok = build_tiny_qwen_model()
    engine = PyTorchInferenceEngine(
        model_id="Qwen3-Topo-Test",
        device="cpu",
        dtype="fp32",
        model=model,
        tokenizer=tok,
    )

    mlp_topo = engine.get_topology("mlp")
    assert mlp_topo["n_layers"] == 6
    assert mlp_topo["n_neurons"] == 384
    assert mlp_topo["shared_across_layers"] is False
    for l in range(6):
        assert set(mlp_topo["perm"][l].tolist()) == set(range(384))
    # Deterministic & cached
    assert engine.get_topology("mlp") is mlp_topo

    res_topo = engine.get_topology("residual")
    assert res_topo["n_layers"] == 6
    assert res_topo["n_neurons"] == 128
    assert res_topo["shared_across_layers"] is True
    assert set(res_topo["perm"][0].tolist()) == set(range(128))
    # Vertically aligned across all layers
    for l in range(1, 6):
        assert np.array_equal(res_topo["perm"][l], res_topo["perm"][0])

    # Serialization roundtrip
    ser_mlp = serialize_topology_payload(mlp_topo)
    assert np.array_equal(_decode_perm(ser_mlp), mlp_topo["perm"])
    ser_res = serialize_topology_payload(res_topo)
    assert np.array_equal(_decode_perm(ser_res), res_topo["perm"][0])

    # Live co-activation topology pulls scattered co-firing clusters together
    rng = np.random.default_rng(123)
    T, L, N = 24, 2, 256
    frames = np.full((T, L, N), 128, dtype=np.uint8)
    cluster_a = np.arange(0, 256, 4)  # 64 scattered neurons
    cluster_b = np.arange(2, 256, 4)  # 64 scattered neurons
    wave_a = np.sin(np.linspace(0, 4 * np.pi, T))
    wave_b = np.cos(np.linspace(0, 4 * np.pi, T))
    for l in range(L):
        for t in range(T):
            row = rng.normal(0.0, 0.05, size=N)
            row[cluster_a] += 0.85 * wave_a[t]
            row[cluster_b] += 0.85 * wave_b[t]
            frames[t, l] = np.clip(np.round(row * 127.0 + 128.0), 0, 255).astype(np.uint8)

    coact = compute_coactivation_topology(frames, cols=SLAB_COLS)
    assert coact["perm"].shape == (L, N)
    assert set(coact["perm"][0].tolist()) == set(range(N))
    # Check cluster A slots have much tighter spatial spread in cortical order than raw index order
    inv = np.empty(N, dtype=np.int32)
    inv[coact["perm"][0]] = np.arange(N, dtype=np.int32)
    raw_std = float(np.std(cluster_a))
    sorted_std = float(np.std(inv[cluster_a]))
    assert sorted_std < raw_std * 0.75, f"Expected co-act sort to cluster neurons ({sorted_std} vs {raw_std})"


def test_causal_pytorch_steering_excite_suppress_ablate_and_ema_freeze():
    """Verify real PyTorch hooks causally alter activations, logits, and freeze steered EMA baselines."""
    model, tok = build_tiny_qwen_model()
    engine = PyTorchInferenceEngine(
        model_id="Qwen3-Steer-Test",
        device="cpu",
        dtype="fp32",
        model=model,
        tokenizer=tok,
    )

    async def _run(source: str, steering: SteeringManager, norm_mode: str = "raw"):
        cfg = GenerationConfig(
            prompt="Causal steering test",
            max_new_tokens=3,
            temperature=0.0,
            repetition_penalty=1.0,
            source=source,
            norm_mode=norm_mode,
        )
        controls = LiveControls(source=source, norm_mode=norm_mode, steering=steering)
        return [ev for ev in [item async for item in engine.stream_generate(cfg, controls)] if isinstance(ev, ActivationFrame)]

    # 1. Baseline deterministic run
    base_frames = asyncio.run(_run("mlp", SteeringManager(), norm_mode="raw"))
    assert "steering" not in base_frames[0].meta

    # 2. Zero-ablate half of layer 1's MLP neurons -> exact 128 (0.0) in raw u8 & downstream shift!
    ablate_mgr = SteeringManager()
    ablate_mgr.paint(
        "mlp",
        [{"layer": 1, "neuron": n, "mode": "ablate", "strength": 0.0} for n in range(0, 192)],
    )
    ablate_frames = asyncio.run(_run("mlp", ablate_mgr, norm_mode="raw"))
    assert ablate_frames[0].meta["steering"]["active_count"] == 192
    assert ablate_frames[0].meta["steering"]["mlp_count"] == 192
    # Every ablated neuron in layer 1 must be strictly 0.0 -> uint8 value 128!
    assert np.all(ablate_frames[0].neurons_u8[1, :192] == 128)
    # Layer 0 (upstream) is unaffected; Layer 2+ (downstream) MUST differ causally!
    assert np.array_equal(ablate_frames[0].neurons_u8[0], base_frames[0].neurons_u8[0])
    assert not np.array_equal(ablate_frames[0].neurons_u8[2:], base_frames[0].neurons_u8[2:])

    # 3. Strong Excite (+) vs Suppress (-) on residual layer 2 -> flips polarity & shifts final logits
    base_res = asyncio.run(_run("residual", SteeringManager(), norm_mode="delta"))
    excite_mgr = SteeringManager()
    excite_mgr.paint(
        "residual",
        [{"layer": 2, "neuron": n, "mode": "excite", "strength": 8.0} for n in range(0, 32)],
    )
    excite_res = asyncio.run(_run("residual", excite_mgr, norm_mode="delta"))
    # Positive steering drives steered neurons strongly above 128 (amber) across ALL steps (EMA frozen!)
    assert float(np.mean(excite_res[0].neurons_u8[2, :32])) > 210.0
    assert float(np.mean(excite_res[-1].neurons_u8[2, :32])) > 210.0
    # Downstream layers & final top logits change causally
    assert not np.array_equal(excite_res[0].neurons_u8[3:], base_res[0].neurons_u8[3:])
    assert excite_res[0].meta["top_logits"] != base_res[0].meta["top_logits"]

    suppress_mgr = SteeringManager()
    suppress_mgr.paint(
        "residual",
        [{"layer": 2, "neuron": n, "mode": "suppress", "strength": 8.0} for n in range(0, 32)],
    )
    suppress_res = asyncio.run(_run("residual", suppress_mgr, norm_mode="delta"))
    assert float(np.mean(suppress_res[-1].neurons_u8[2, :32])) < 50.0

    # 4. Clearing steering restores bit-exact baseline output
    clear_frames = asyncio.run(_run("mlp", SteeringManager(), norm_mode="raw"))
    assert np.array_equal(clear_frames[0].neurons_u8, base_frames[0].neurons_u8)
    assert clear_frames[0].meta["top_logits"] == base_frames[0].meta["top_logits"]

    # 5. MoE model causal steering (MoE FFN post-hook)
    moe_model, moe_tok = build_tiny_qwen3_moe_model(n_layers=4, n_experts=8, top_k=2)
    moe_engine = PyTorchInferenceEngine(
        model_id="Qwen3-MoE-Steer",
        device="cpu",
        dtype="fp32",
        model=moe_model,
        tokenizer=moe_tok,
    )

    async def _run_moe(mgr: SteeringManager):
        cfg = GenerationConfig(prompt="MoE steer", max_new_tokens=2, temperature=0.0, source="mlp", norm_mode="raw")
        controls = LiveControls(source="mlp", norm_mode="raw", steering=mgr)
        return [ev for ev in [item async for item in moe_engine.stream_generate(cfg, controls)] if isinstance(ev, ActivationFrame)]

    moe_base = asyncio.run(_run_moe(SteeringManager()))
    moe_mgr = SteeringManager()
    moe_mgr.paint("mlp", [{"layer": 1, "neuron": n, "mode": "ablate"} for n in range(64)])
    moe_steered = asyncio.run(_run_moe(moe_mgr))
    assert np.all(moe_steered[0].neurons_u8[1, :64] == 128)
    assert not np.array_equal(moe_steered[0].neurons_u8[2:], moe_base[0].neurons_u8[2:])


def test_server_topology_api_and_ws_steering_and_coact():
    engine = DemoInferenceEngine(n_layers=8, mlp_dim=256, hidden_dim=128, n_heads=4)
    app = create_app(engine)
    client = TestClient(app)

    # REST /api/topology for mlp and residual
    r_mlp = client.get("/api/topology?source=mlp")
    assert r_mlp.status_code == 200
    d_mlp = r_mlp.json()
    assert d_mlp["n_layers"] == 8
    assert d_mlp["n_neurons"] == 256
    perm_mlp = _decode_perm(d_mlp)
    assert perm_mlp.shape == (8, 256)
    assert set(perm_mlp[0].tolist()) == set(range(256))

    r_res = client.get("/api/topology?source=residual")
    assert r_res.status_code == 200
    d_res = r_res.json()
    assert d_res["shared_across_layers"] is True
    assert set(_decode_perm(d_res).tolist()) == set(range(128))

    with client.websocket_connect("/ws") as ws:
        _ = json.loads(ws.receive_text())  # model_info

        # Co-act before streaming frames returns helpful status message
        ws.send_text(json.dumps({"type": "topology", "mode": "coact", "source": "mlp"}))
        st = json.loads(ws.receive_text())
        assert st["type"] == "topology_status"
        assert st["ok"] is False

        # Paint steering via WS
        ws.send_text(
            json.dumps(
                {
                    "type": "steer",
                    "op": "paint",
                    "target": "mlp",
                    "entries": [
                        {"layer": 2, "neuron": 10, "mode": "excite", "strength": 5.0},
                        {"layer": 2, "neuron": 11, "mode": "ablate", "strength": 0.0},
                    ],
                }
            )
        )
        ack = json.loads(ws.receive_text())
        assert ack["type"] == "steering_state"
        assert ack["summary"]["active_count"] == 2
        assert ack["summary"]["layers"] == [2]

        # Generate 4 tokens -> frames reflect steering metadata & ablated neuron = 128
        ws.send_text(
            json.dumps(
                {
                    "type": "generate",
                    "prompt": "Test steering and coact",
                    "max_new_tokens": 4,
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
            if "bytes" in msg and msg["bytes"] is not None:
                frames.append(unpack_frame(msg["bytes"]))
            elif "text" in msg and msg["text"] is not None:
                if json.loads(msg["text"])["type"] == "session_end":
                    break
        assert len(frames) == 5
        assert frames[-1].meta["steering"]["active_count"] == 2
        assert frames[-1].neurons_u8[2, 11] == 128
        assert frames[-1].neurons_u8[2, 10] > 180

        # Now Co-Act topology succeeds using the 5 buffered frames!
        ws.send_text(json.dumps({"type": "topology", "mode": "coact", "source": "mlp"}))
        coact_msg = json.loads(ws.receive_text())
        assert coact_msg["type"] == "topology"
        assert coact_msg["mode"] == "coact"
        assert _decode_perm(coact_msg).shape == (8, 256)

        # Clear steering
        ws.send_text(json.dumps({"type": "steer", "op": "clear", "target": "all"}))
        clr = json.loads(ws.receive_text())
        assert clr["type"] == "steering_state"
        assert clr["summary"]["active_count"] == 0


def test_art_studio_all_scenes_constellations_and_cli_flags():
    # CLI flag parsing
    args = build_parser().parse_args(["--art", "--art-scene", "double_helix"])
    assert args.art is True
    assert args.art_scene == "double_helix"

    engine = ArtStudioEngine()
    info = engine.info()
    assert info["mode"] == "art"
    assert info["is_moe"] is True
    assert info["n_layers"] == 32
    assert info["mlp_dim"] == 8192
    assert info["n_experts"] == 128
    assert info["moe_top_k"] == 8
    assert info["has_topology"] is True
    assert info["has_steering"] is True

    # Polar topology works cleanly
    topo = engine.get_topology("mlp")
    assert topo["perm"].shape == (32, 8192)
    assert set(topo["perm"][0].tolist()) == set(range(8192))

    # Stream every built-in scene + a custom prompt-seeded sculpture
    prompts = [
        ("torus_knot", "Torus knot"),
        ("double_helix", "DNA double helix"),
        ("spiral_galaxy", "Spiral galaxy"),
        ("quantum_ripples", "Quantum wave ripples"),
        ("turing_coral", "Turing coral gyroid"),
        ("supernova", "Supernova fireworks"),
        ("custom", "Bioluminescent cathedral of glass prisms"),
    ]

    app = create_app(engine)
    client = TestClient(app)

    with client.websocket_connect("/ws") as ws:
        hello = json.loads(ws.receive_text())
        assert hello["model"]["mode"] == "art"

        for _key, prompt_text in prompts:
            ws.send_text(
                json.dumps(
                    {
                        "type": "generate",
                        "prompt": prompt_text,
                        "max_new_tokens": 3,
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
                if "bytes" in msg and msg["bytes"] is not None:
                    frames.append(unpack_frame(msg["bytes"]))
                elif "text" in msg and msg["text"] is not None:
                    payload = json.loads(msg["text"])
                    assert payload["type"] != "error", f"Server error on {prompt_text}: {payload}"
                    if payload["type"] == "session_end":
                        break

            assert len(frames) == 4
            f = frames[-1]
            assert f.neurons_u8.shape == (32, 8192)
            assert f.router_u8 is not None and f.router_u8.shape == (32, 128)
            assert f.meta["moe"]["top_k"] == 8
            assert "art_scene" in f.meta
            # Ensure non-trivial bright sculptural voxels (not blank neutral 128!)
            assert int(f.neurons_u8.max()) > 170
            assert int(f.neurons_u8.min()) < 120 or _key == "supernova"
            # Temporal evolution: frame 3 differs from frame 0
            assert not np.array_equal(frames[0].neurons_u8, frames[-1].neurons_u8)
            assert len(ART_SCENES) == 6
