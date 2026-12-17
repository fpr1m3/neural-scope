"""End-to-end tests verifying PyTorch hooks & attention extraction on a real Qwen3 model."""

import asyncio

import numpy as np
import pytest

from neural_scope.engine import (
    GenerationConfig,
    LiveControls,
    PyTorchInferenceEngine,
    build_tiny_qwen_model,
)
from neural_scope.protocol import ActivationFrame


def test_tiny_qwen3_hooks_and_attention_streaming():
    model, tok = build_tiny_qwen_model()
    engine = PyTorchInferenceEngine(
        model_id="Qwen3-Tiny-Test",
        device="cpu",
        dtype="fp32",
        model=model,
        tokenizer=tok,
    )

    info = engine.info()
    assert info["n_layers"] == 6
    assert info["mlp_dim"] == 384
    assert info["hidden_dim"] == 128
    assert info["n_heads"] == 8

    async def _collect_frames(source: str, norm_mode: str):
        cfg = GenerationConfig(
            prompt="Hello Qwen",
            max_new_tokens=4,
            temperature=0.7,
            source=source,
            norm_mode=norm_mode,
        )
        controls = LiveControls(source=source, norm_mode=norm_mode)
        events = []
        async for item in engine.stream_generate(cfg, controls):
            events.append(item)
        return events

    # Test MLP SwiGLU neuron hooks + Delta Z-score normalization
    events_mlp = asyncio.run(_collect_frames("mlp", "delta"))
    assert events_mlp[0]["type"] == "session_start"
    assert events_mlp[-1]["type"] == "session_end"

    frames_mlp = [e for e in events_mlp if isinstance(e, ActivationFrame)]
    assert len(frames_mlp) >= 2  # prefill + decode steps

    last_f = frames_mlp[-1]
    assert last_f.neurons_u8.shape == (6, 384)
    assert last_f.neurons_u8.dtype == np.uint8
    assert last_f.attention_u8.shape[0] == 6
    assert last_f.attention_u8.shape[1] == 8
    assert last_f.attention_u8.shape[2] == last_f.meta["seq_len"]
    # Attention probabilities across sequence should sum close to ~255 per head
    row_sums = last_f.attention_u8.astype(np.float32).sum(axis=-1)
    assert np.all(row_sums > 200.0) and np.all(row_sums < 270.0)
    assert len(last_f.meta["layer_stats"]) == 6
    assert len(last_f.meta["top_neurons"]) == 12
    assert len(last_f.meta["top_logits"]) == 5

    # Test Residual stream hooks + Raw normalization
    events_res = asyncio.run(_collect_frames("residual", "raw"))
    frames_res = [e for e in events_res if isinstance(e, ActivationFrame)]
    assert frames_res[-1].neurons_u8.shape == (6, 128)
