"""Round-trip tests for the binary telemetry protocol."""

import numpy as np
import pytest

from neural_scope.protocol import ActivationFrame, pack_frame, unpack_frame


def test_pack_unpack_roundtrip():
    rng = np.random.default_rng(0)
    neurons = rng.integers(0, 256, size=(36, 128), dtype=np.uint8)
    attention = rng.integers(0, 256, size=(36, 8, 24), dtype=np.uint8)
    meta = {
        "type": "frame",
        "step": 5,
        "token_index": 23,
        "token_text": " attention",
        "tok_per_sec": 42.5,
    }

    blob = pack_frame(ActivationFrame(meta=meta, neurons_u8=neurons, attention_u8=attention))
    decoded = unpack_frame(blob)

    assert decoded.meta["step"] == 5
    assert decoded.meta["token_text"] == " attention"
    assert decoded.meta["n_layers"] == 36
    assert decoded.meta["n_neurons"] == 128
    assert decoded.meta["n_heads"] == 8
    assert decoded.meta["attn_len"] == 24
    assert decoded.meta["router_bytes"] == 0
    assert decoded.router_u8 is None
    np.testing.assert_array_equal(decoded.neurons_u8, neurons)
    np.testing.assert_array_equal(decoded.attention_u8, attention)


def test_pack_unpack_moe_router_roundtrip():
    rng = np.random.default_rng(7)
    neurons = rng.integers(0, 256, size=(48, 256), dtype=np.uint8)
    attention = rng.integers(0, 256, size=(48, 4, 16), dtype=np.uint8)
    router = rng.integers(0, 256, size=(48, 128), dtype=np.uint8)
    meta = {
        "type": "frame",
        "step": 3,
        "token_index": 15,
        "token_text": " routing",
        "moe": {
            "n_experts": 128,
            "top_k": 8,
            "mean_entropy": 0.64,
            "mean_turnover": 0.42,
        },
    }

    blob = pack_frame(
        ActivationFrame(
            meta=meta,
            neurons_u8=neurons,
            attention_u8=attention,
            router_u8=router,
        )
    )
    decoded = unpack_frame(blob)

    assert decoded.meta["n_layers"] == 48
    assert decoded.meta["n_experts"] == 128
    assert decoded.meta["router_bytes"] == 48 * 128
    assert decoded.meta["moe"]["top_k"] == 8
    assert decoded.router_u8 is not None
    assert decoded.router_u8.shape == (48, 128)
    np.testing.assert_array_equal(decoded.neurons_u8, neurons)
    np.testing.assert_array_equal(decoded.attention_u8, attention)
    np.testing.assert_array_equal(decoded.router_u8, router)


def test_invalid_magic_raises():
    with pytest.raises(ValueError, match="Invalid frame magic"):
        unpack_frame(b"XXXX\x00\x00\x00\x00")
