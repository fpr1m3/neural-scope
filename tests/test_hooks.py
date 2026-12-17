"""End-to-end tests verifying PyTorch hooks & attention extraction on a real Qwen3 model."""

import asyncio

import numpy as np
import pytest

from neural_scope.engine import (
    GenerationConfig,
    LiveControls,
    PyTorchInferenceEngine,
    build_tiny_qwen3_moe_model,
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
    assert info["is_moe"] is False
    assert info["n_experts"] == 0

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
    assert last_f.router_u8 is None
    assert "moe" not in last_f.meta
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


def test_tiny_qwen3_moe_hooks_routing_and_attention_streaming():
    """Verify real Hugging Face Qwen3MoeForCausalLM (6L x 16E Top-4) end-to-end."""
    model, tok = build_tiny_qwen3_moe_model(n_layers=6, n_experts=16, top_k=4)
    engine = PyTorchInferenceEngine(
        model_id="Qwen3-MoE-Tiny-Test",
        device="cpu",
        dtype="fp32",
        model=model,
        tokenizer=tok,
    )

    info = engine.info()
    assert info["is_moe"] is True
    assert info["n_layers"] == 6
    assert info["n_experts"] == 16
    assert info["moe_top_k"] == 4
    assert info["hidden_dim"] == 128
    assert info["n_heads"] == 8
    assert info["moe_layers"] == [0, 1, 2, 3, 4, 5]

    async def _collect(source: str):
        cfg = GenerationConfig(
            prompt="Route experts",
            max_new_tokens=4,
            temperature=0.7,
            source=source,
            norm_mode="delta",
        )
        controls = LiveControls(source=source, norm_mode="delta")
        return [item async for item in engine.stream_generate(cfg, controls)]

    events = asyncio.run(_collect("experts"))
    assert events[0]["type"] == "session_start"
    assert events[-1]["type"] == "session_end"
    frames = [e for e in events if isinstance(e, ActivationFrame)]
    assert len(frames) >= 2

    first_f, last_f = frames[0], frames[-1]
    assert last_f.router_u8 is not None
    assert last_f.router_u8.shape == (6, 16)
    assert last_f.router_u8.dtype == np.uint8
    # Router probability rows should sum close to ~255 per layer
    router_sums = last_f.router_u8.astype(np.float32).sum(axis=-1)
    assert np.all(router_sums > 230.0) and np.all(router_sums < 270.0)

    moe = last_f.meta["moe"]
    assert moe["n_experts"] == 16
    assert moe["top_k"] == 4
    assert len(moe["topk_indices"]) == 6
    assert len(moe["topk_weights"]) == 6
    for l_idx in range(6):
        assert len(moe["topk_indices"][l_idx]) == 4
        assert len(set(moe["topk_indices"][l_idx])) == 4
        assert all(0 <= e < 16 for e in moe["topk_indices"][l_idx])
        # norm_topk_prob=True -> Top-4 weights sum to ~1.0 and are sorted descending
        ws = moe["topk_weights"][l_idx]
        assert abs(sum(ws) - 1.0) < 0.02
        assert ws == sorted(ws, reverse=True)

    assert len(moe["layer_entropy"]) == 6
    assert all(0.0 <= h <= 1.0 for h in moe["layer_entropy"])
    assert len(moe["layer_turnover"]) == 6
    assert all(0.0 <= t <= 1.0 for t in moe["layer_turnover"])
    # Step 0 has 0 turnover; subsequent steps accumulate session expert counts
    assert first_f.meta["moe"]["mean_turnover"] == 0.0
    assert moe["session_tokens"] == len(frames)
    assert len(moe["hot_experts"]) > 0

    # Residual stream & eager attention must also remain intact
    assert last_f.neurons_u8.shape == (6, 128)
    assert last_f.attention_u8.shape == (6, 8, last_f.meta["seq_len"])
    attn_sums = last_f.attention_u8.astype(np.float32).sum(axis=-1)
    assert np.all(attn_sums > 200.0) and np.all(attn_sums < 270.0)

    # Also verify MoE active-MLP block source works cleanly
    events_mlp = asyncio.run(_collect("mlp"))
    frames_mlp = [e for e in events_mlp if isinstance(e, ActivationFrame)]
    assert frames_mlp[-1].neurons_u8.shape == (6, 128)
    assert frames_mlp[-1].router_u8 is not None


def test_hybrid_dense_and_moe_qwen3_layers():
    """Verify hybrid models (decoder_sparse_step=2: alternating dense & MoE layers) work cleanly."""
    model, tok = build_tiny_qwen3_moe_model(
        n_layers=4, n_experts=8, top_k=2, decoder_sparse_step=2
    )
    engine = PyTorchInferenceEngine(
        model_id="Qwen3-Hybrid-MoE",
        device="cpu",
        dtype="fp32",
        model=model,
        tokenizer=tok,
    )
    info = engine.info()
    assert info["is_moe"] is True
    assert info["moe_layers"] == [1, 3]

    async def _run():
        cfg = GenerationConfig(prompt="Hybrid", max_new_tokens=2, source="experts")
        controls = LiveControls(source="experts")
        return [item async for item in engine.stream_generate(cfg, controls)]

    events = asyncio.run(_run())
    frames = [e for e in events if isinstance(e, ActivationFrame)]
    assert len(frames) >= 2
    assert frames[-1].router_u8 is not None
    assert frames[-1].router_u8.shape == (4, 8)
    # Dense layers (0, 2) have zeroed router probs; MoE layers (1, 3) sum to ~255
    sums = frames[-1].router_u8.astype(np.float32).sum(axis=-1)
    assert sums[0] == 0.0 and sums[2] == 0.0
    assert sums[1] > 230.0 and sums[3] > 230.0


def test_logit_lens_matches_final_lm_head_and_respects_toggle():
    """Verify Logit Lens final layer matches exact model logits on dense & MoE models."""
    import torch

    model, tok = build_tiny_qwen_model()
    engine = PyTorchInferenceEngine(
        model_id="Qwen3-Tiny-Lens",
        device="cpu",
        dtype="fp32",
        model=model,
        tokenizer=tok,
    )
    assert engine.info()["has_logit_lens"] is True

    # Run a direct forward pass on the same prompt to get ground-truth final logits
    prompt = "Logit lens"
    prompt_ids = tok.encode(prompt, add_special_tokens=True)
    with torch.inference_mode():
        ref_out = model(
            input_ids=torch.tensor([prompt_ids], dtype=torch.long),
            return_dict=True,
        )
        ref_probs = torch.softmax(ref_out.logits[0, -1, :].float(), dim=-1)
        ref_top_prob, ref_top_id = torch.topk(ref_probs, k=5)

    async def _run(source: str, logit_lens: bool):
        cfg = GenerationConfig(
            prompt=prompt,
            max_new_tokens=2,
            temperature=0.0,
            repetition_penalty=1.0,
            source=source,
            logit_lens=logit_lens,
        )
        controls = LiveControls(source=source, logit_lens=logit_lens)
        return [item async for item in engine.stream_generate(cfg, controls)]

    events = asyncio.run(_run("logit_lens", True))
    frames = [e for e in events if isinstance(e, ActivationFrame)]
    assert len(frames) >= 2

    # Prefill frame corresponds to the exact prompt_ids passed above
    prefill = frames[0]
    assert prefill.neurons_u8.shape == (6, 128)  # residual stream kept alive under logit_lens source
    lens = prefill.meta["logit_lens"]
    assert lens["target_id"] == int(ref_top_id[0].item())
    assert lens["target_text"] == tok.decode([int(ref_top_id[0].item())])
    assert 0 <= lens["crystallize_layer"] < 6
    assert len(lens["topk_ids"]) == 6
    assert len(lens["topk_tokens"]) == 6
    assert len(lens["topk_probs"]) == 6
    assert len(lens["target_probs"]) == 6
    assert len(lens["target_ranks"]) == 6
    assert len(lens["entropy"]) == 6
    assert len(lens["kl_to_final"]) == 6

    # Layer L-1 Logit Lens projection must match direct lm_head(norm(h_{L-1}))
    assert lens["topk_ids"][-1] == ref_top_id.tolist()
    assert abs(lens["topk_probs"][-1][0] - float(ref_top_prob[0].item())) < 1e-3
    assert lens["target_ranks"][-1] == 1
    assert lens["kl_to_final"][-1] == 0.0
    assert all(0.0 <= h <= 1.0 for h in lens["entropy"])
    assert all(k >= 0.0 for k in lens["kl_to_final"])

    # When disabled, logit_lens must be omitted cleanly
    events_off = asyncio.run(_run("mlp", False))
    frames_off = [e for e in events_off if isinstance(e, ActivationFrame)]
    assert all("logit_lens" not in f.meta for f in frames_off)

    # Also verify Logit Lens works alongside MoE routing on Qwen3MoeForCausalLM
    moe_model, moe_tok = build_tiny_qwen3_moe_model(n_layers=4, n_experts=8, top_k=2)
    moe_engine = PyTorchInferenceEngine(
        model_id="Qwen3-MoE-Tiny-Lens",
        device="cpu",
        dtype="fp32",
        model=moe_model,
        tokenizer=moe_tok,
    )
    assert moe_engine.info()["has_logit_lens"] is True

    async def _run_moe():
        cfg = GenerationConfig(prompt="MoE lens", max_new_tokens=2, source="experts", logit_lens=True)
        controls = LiveControls(source="experts", logit_lens=True)
        return [item async for item in moe_engine.stream_generate(cfg, controls)]

    moe_frames = [e for e in asyncio.run(_run_moe()) if isinstance(e, ActivationFrame)]
    assert len(moe_frames) >= 2
    moe_lens = moe_frames[-1].meta["logit_lens"]
    assert len(moe_lens["topk_tokens"]) == 4
    assert moe_lens["target_ranks"][-1] == 1
    assert moe_lens["kl_to_final"][-1] == 0.0
    assert moe_frames[-1].router_u8 is not None
