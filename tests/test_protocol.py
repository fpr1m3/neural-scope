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
    np.testing.assert_array_equal(decoded.neurons_u8, neurons)
    np.testing.assert_array_equal(decoded.attention_u8, attention)


def test_invalid_magic_raises():
    with pytest.raises(ValueError, match="Invalid frame magic"):
        unpack_frame(b"XXXX\x00\x00\x00\x00")
