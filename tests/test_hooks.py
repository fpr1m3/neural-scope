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
        cfg = GenerationConfig(prompt="Hybrid", max_new_tokens=3, source="experts")
        controls = LiveControls(source="experts")
        return [item async for item in engine.stream_generate(cfg, controls)]

    events = asyncio.run(_run())
    frames = [e for e in events if isinstance(e, ActivationFrame)]
    assert len(frames) >= 2
    last = frames[-1]
    assert last.router_u8 is not None
    assert last.router_u8.shape == (4, 8)
    # Dense layers (0, 2) have zeroed router probs; MoE layers (1, 3) sum to ~255
    sums = last.router_u8.astype(np.float32).sum(axis=-1)
    assert sums[0] == 0.0 and sums[2] == 0.0
    assert sums[1] > 230.0 and sums[3] > 230.0

    moe = last.meta["moe"]
    # Dense layers emit empty top-k rows and zero entropy/turnover
    for dense_l in (0, 2):
        assert moe["topk_indices"][dense_l] == []
        assert moe["topk_weights"][dense_l] == []
        assert moe["layer_entropy"][dense_l] == 0.0
        assert moe["layer_turnover"][dense_l] == 0.0

    # MoE layers emit sorted descending Top-K rows
    for moe_l in (1, 3):
        assert len(moe["topk_indices"][moe_l]) == 2
        assert len(moe["topk_weights"][moe_l]) == 2
        ws = moe["topk_weights"][moe_l]
        assert ws == sorted(ws, reverse=True)
        assert abs(sum(ws) - 1.0) < 0.02

    # Mean entropy and turnover average strictly over MoE layers [1, 3]
    expected_mean_ent = (moe["layer_entropy"][1] + moe["layer_entropy"][3]) / 2.0
    expected_mean_turn = (moe["layer_turnover"][1] + moe["layer_turnover"][3]) / 2.0
    assert abs(moe["mean_entropy"] - expected_mean_ent) < 1e-3
    assert abs(moe["mean_turnover"] - expected_mean_turn) < 1e-3

    # hot_experts strictly excludes dense layers
    assert len(moe["hot_experts"]) > 0
    assert all(item["layer"] in (1, 3) for item in moe["hot_experts"])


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
    assert engine.info()["has_final_norm"] is True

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
    assert prefill.meta["source"] == "residual"
    assert prefill.meta["neuron_source"] == "residual"
    lens = prefill.meta["logit_lens"]
    assert lens["has_final_norm"] is True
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
    assert all(f.meta["source"] == "mlp" and f.meta["neuron_source"] == "mlp" for f in frames_off)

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
    assert moe_frames[-1].meta["source"] == "residual"
    assert moe_frames[-1].meta["neuron_source"] == "residual"


def test_token0_special_and_bos_detection():
    """Verify session_start emits accurate token0_is_special / token0_is_bos flags."""
    model, byte_tok = build_tiny_qwen_model()

    # 1. _ByteTokenizer prepends bos_token_id=1 -> special=True, bos=True
    eng_bos = PyTorchInferenceEngine(
        model_id="bos-test", device="cpu", dtype="fp32", model=model, tokenizer=byte_tok
    )

    async def _get_start(eng):
        cfg = GenerationConfig(prompt="Hello", max_new_tokens=1, temperature=0.0)
        controls = LiveControls()
        async for ev in eng.stream_generate(cfg, controls):
            if isinstance(ev, dict) and ev.get("type") == "session_start":
                return ev
        raise AssertionError("session_start missing")

    start_bos = asyncio.run(_get_start(eng_bos))
    assert start_bos["token0_is_special"] is True
    assert start_bos["token0_is_bos"] is True

    # 2. Content-word tokenizer (no BOS, no special prefix) -> special=False, bos=False
    class _NoBosTokenizer:
        bos_token_id = None
        eos_token_id = 2
        all_special_ids = [2]
        chat_template = None

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return [max(3, min(255, b)) for b in text.encode("utf-8")]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(chr(t) if 32 <= t < 127 else "?" for t in ids)

    eng_nobos = PyTorchInferenceEngine(
        model_id="nobos-test", device="cpu", dtype="fp32", model=model, tokenizer=_NoBosTokenizer()
    )
    start_nobos = asyncio.run(_get_start(eng_nobos))
    assert start_nobos["token0_is_special"] is False
    assert start_nobos["token0_is_bos"] is False

    # 3. Instruct tokenizer with bos_token_id=None but <|im_start|> in all_special_ids -> special=True, bos=False
    class _InstructSpecialTokenizer(_NoBosTokenizer):
        bos_token_id = None
        all_special_ids = [2, 250]

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return [250] + [max(3, min(249, b)) for b in text.encode("utf-8")]

    eng_inst = PyTorchInferenceEngine(
        model_id="instruct-test",
        device="cpu",
        dtype="fp32",
        model=model,
        tokenizer=_InstructSpecialTokenizer(),
    )
    start_inst = asyncio.run(_get_start(eng_inst))
    assert start_inst["token0_is_special"] is True
    assert start_inst["token0_is_bos"] is False


def test_logit_alignment_and_sampled_token_under_sampling_and_rep_penalty():
    """Verify top_logits aligns with final Logit Lens and sampled_token matches next frame token_id."""
    import torch

    torch.manual_seed(123)
    model, tok = build_tiny_qwen_model()
    engine = PyTorchInferenceEngine(
        model_id="Qwen3-Align-Test",
        device="cpu",
        dtype="fp32",
        model=model,
        tokenizer=tok,
    )

    async def _run():
        cfg = GenerationConfig(
            prompt="Align logits and sampled token",
            max_new_tokens=5,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            repetition_penalty=1.08,
            source="mlp",
            logit_lens=True,
        )
        controls = LiveControls(source="mlp", logit_lens=True)
        return [item async for item in engine.stream_generate(cfg, controls)]

    events = asyncio.run(_run())
    frames = [e for e in events if isinstance(e, ActivationFrame)]
    assert len(frames) >= 3

    for idx, f in enumerate(frames):
        top_logits = f.meta["top_logits"]
        lens = f.meta["logit_lens"]
        sampled = f.meta["sampled_token"]

        # Raw top_logits must exactly match final-layer Logit Lens regardless of temperature / repetition_penalty
        assert [item["id"] for item in top_logits] == lens["topk_ids"][-1]
        assert [item["prob"] for item in top_logits] == lens["topk_probs"][-1]
        assert top_logits[0]["id"] == lens["target_id"]
        assert top_logits[0]["prob"] == lens["target_probs"][-1]
        assert lens["target_ranks"][-1] == 1

        # sampled_token metadata must be complete and link causally to the next frame's input token_id
        assert isinstance(sampled["id"], int)
        assert isinstance(sampled["text"], str)
        assert 0.0 <= sampled["prob"] <= 1.0
        assert 0.0 <= sampled["sample_prob"] <= 1.0
        assert sampled["rank"] >= 1
        if idx + 1 < len(frames):
            assert sampled["id"] == frames[idx + 1].meta["token_id"]
            assert sampled["text"] == frames[idx + 1].meta["token_text"]

    # Also test chunk boundary where end - start == 1 (chunk_size=5 with 6 layers -> chunks (0,5), (5,6))
    prompt_ids = tok.encode("Boundary", add_special_tokens=True)
    engine.hooks.clear_step()
    with torch.inference_mode():
        out = model(input_ids=torch.tensor([prompt_ids], dtype=torch.long), return_dict=True)
        fl = out.logits[0, -1, :]
        lens_boundary = engine.hooks._collect_logit_lens_gpu(top_k=5, chunk_size=5, final_logits=fl)
    engine.hooks.clear_step()
    assert lens_boundary is not None
    ref_p = torch.softmax(fl.float(), dim=-1)
    ref_tp, ref_ti = torch.topk(ref_p, k=5)
    assert lens_boundary["topk_ids"][-1] == ref_ti.tolist()
    assert lens_boundary["topk_probs"][-1] == [round(float(x), 4) for x in ref_tp.tolist()]
    assert lens_boundary["target_ranks"][-1] == 1
    assert lens_boundary["kl_to_final"][-1] == 0.0


def test_phi_final_layernorm_and_missing_final_norm_warning(caplog):
    """Verify find_final_norm detects Phi-style model.final_layernorm and warns when absent."""
    import logging
    from types import SimpleNamespace
    import torch
    import torch.nn as nn

    from neural_scope.hooks import TransformerHookBank, find_final_norm

    class _SimpleLayer(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(d, d, bias=False)

        def forward(self, x):
            return x + self.mlp.down_proj(x)

    class _PhiStyleModel(nn.Module):
        def __init__(self, include_norm: bool = True):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=16, intermediate_size=16)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_SimpleLayer(16), _SimpleLayer(16)])
            if include_norm:
                self.model.final_layernorm = nn.LayerNorm(16)
            self.lm_head = nn.Linear(16, 32, bias=False)

        def forward(self, x):
            h = x
            for layer in self.model.layers:
                h = layer(h)
            if hasattr(self.model, "final_layernorm"):
                h = self.model.final_layernorm(h)
            return self.lm_head(h)

    torch.manual_seed(7)
    phi_model = _PhiStyleModel(include_norm=True)
    assert find_final_norm(phi_model) is phi_model.model.final_layernorm

    hooks = TransformerHookBank(phi_model)
    assert hooks.has_final_norm is True
    x = torch.randn(1, 3, 16)
    with torch.inference_mode():
        logits = phi_model(x)
        # Verify Logit Lens projection matches lm_head(final_layernorm(h)) WITHOUT passing final_logits
        collected = hooks.collect(source="residual", norm_mode="delta", logit_lens=True)
    lens = collected.logit_lens
    assert lens is not None
    assert lens["has_final_norm"] is True
    ref_probs = torch.softmax(logits[0, -1, :].float(), dim=-1)
    ref_tp, ref_ti = torch.topk(ref_probs, k=5)
    assert lens["topk_ids"][-1] == ref_ti.tolist()
    assert abs(lens["topk_probs"][-1][0] - float(ref_tp[0].item())) < 1e-3
    hooks.remove()

    # Missing final norm logs a warning and reports has_final_norm=False
    no_norm_model = _PhiStyleModel(include_norm=False)
    assert find_final_norm(no_norm_model) is None
    with caplog.at_level(logging.WARNING, logger="neural_scope.hooks"):
        hooks_missing = TransformerHookBank(no_norm_model)
    assert hooks_missing.has_final_norm is False
    assert any("Final normalization module not found" in rec.message for rec in caplog.records)
    hooks_missing.remove()


def test_moe_router_variants_sigmoid_grouped_and_unflagged_renorm():
    """Verify sigmoid+bias+grouped+scaled routers, Mixtral/GraniteMoE renorm fallback, and explicit False."""
    from types import SimpleNamespace
    import torch
    import torch.nn as nn

    from neural_scope.hooks import TransformerHookBank

    # 1. DeepSeek-V3 style sigmoid + e_score_correction_bias + n_group/topk_group + routed_scaling_factor
    class _SigmoidRouter(nn.Module):
        def __init__(self, d: int, n_exp: int):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(n_exp, d))
            self.scoring_func = "sigmoid"
            self.e_score_correction_bias = nn.Parameter(torch.zeros(n_exp))

        def forward(self, x):
            return x @ self.weight.T  # raw logits [T, E]

    class _SigmoidMoELayer(nn.Module):
        def __init__(self, d: int, n_exp: int):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.gate = _SigmoidRouter(d, n_exp)
            self.mlp.experts = nn.ModuleList()

            def _mlp_fwd(x):
                _ = self.mlp.gate(x.reshape(-1, x.shape[-1]))
                return x

            self.mlp.forward = _mlp_fwd

        def forward(self, x):
            return self.mlp(x)

    class _DeepSeekV3Stub(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                model_type="deepseek_v3",
                hidden_size=8,
                num_experts=8,
                num_experts_per_tok=2,
                norm_topk_prob=True,
                scoring_func="sigmoid",
                routed_scaling_factor=2.5,
                n_group=4,
                topk_group=2,
            )
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_SigmoidMoELayer(8, 8), _SigmoidMoELayer(8, 8)])
            self.model.norm = nn.LayerNorm(8)
            self.lm_head = nn.Linear(8, 16, bias=False)

        def forward(self, x):
            h = x
            for layer in self.model.layers:
                h = layer(h)
            return self.lm_head(self.model.norm(h))

    ds_model = _DeepSeekV3Stub()
    # Set deterministic logits via input x=[1,0,...] and column 0 of router.weight
    # Groups (size 2): G0=(0,1), G1=(2,3), G2=(4,5), G3=(6,7)
    # Raw logits: G0=[-2,-2], G1=[2,2], G2=[1,1], G3=[-1, 3]
    # Add large bias on G0=(0,1) so G0 wins group selection along with G1,
    # even though expert 7 in G3 has high raw logit (G3 group score is lower than G0+bias & G1).
    with torch.no_grad():
        for layer in ds_model.model.layers:
            layer.mlp.gate.weight.zero_()
            layer.mlp.gate.weight[:, 0] = torch.tensor([-2.0, -2.0, 2.0, 2.0, 0.5, 0.5, -3.0, 1.5])
            layer.mlp.gate.e_score_correction_bias.copy_(
                torch.tensor([5.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            )

    ds_hooks = TransformerHookBank(ds_model)
    assert ds_hooks.scoring_func == "sigmoid"
    assert ds_hooks.routed_scaling_factor == 2.5
    assert ds_hooks.n_group == 4 and ds_hooks.topk_group == 2

    x = torch.zeros(1, 2, 8)
    x[0, -1, 0] = 1.0
    with torch.inference_mode():
        ds_model(x)
        collected = ds_hooks.collect(source="experts", norm_mode="delta", logit_lens=False)

    assert collected.router_u8 is not None
    # Normalized sigmoid probs should sum close to ~255 (valid distribution, no saturation)
    row_sums = collected.router_u8.astype(np.float32).sum(axis=-1)
    assert np.all(row_sums > 245.0) and np.all(row_sums < 265.0)

    moe = collected.moe
    assert moe is not None
    assert moe["scoring_func"] == "sigmoid"
    assert moe["routed_scaling_factor"] == 2.5
    assert all(0.0 <= h <= 1.0 for h in moe["layer_entropy"])

    # Because bias pushed G0=(0,1) to top-1 & top-2 in scores_for_choice, experts 0 and 1 are selected!
    assert set(moe["topk_indices"][0]) == {0, 1}
    # Weights must be gathered from UNBIASED sigmoid([-2, -2]) -> equal -> renormalized [0.5, 0.5] * 2.5 = [1.25, 1.25]
    assert abs(moe["topk_weights"][0][0] - 1.25) < 1e-3
    assert abs(moe["topk_weights"][0][1] - 1.25) < 1e-3
    assert abs(sum(moe["topk_weights"][0]) - 2.5) < 1e-2
    ds_hooks.remove()

    # 2. Mixtral / GraniteMoE unflagged norm_topk_prob fallback + GraniteMoE 1D tuple safety
    class _GraniteRouterStub(nn.Module):
        def __init__(self, d: int, n_exp: int, k: int):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(n_exp, d))
            self.k = k

        def forward(self, x):
            logits = x @ self.weight.T  # [T, E] (2D float)
            t = logits.shape[0]
            # Simulate GraniteMoeTopKGating returning 1D sort indices (len T*k == k on decode!) + 2D router logits
            sort_idx_1d = torch.arange(t * self.k, dtype=torch.long)
            batch_idx_1d = torch.zeros(t * self.k, dtype=torch.long)
            gates_1d = torch.full((t * self.k,), 0.99, dtype=torch.float32)
            return sort_idx_1d, batch_idx_1d, gates_1d, logits

    class _MixtralOrGraniteLayer(nn.Module):
        def __init__(self, d: int, n_exp: int, k: int, use_granite_tuple: bool = False):
            super().__init__()
            self.block_sparse_moe = nn.Module()
            if use_granite_tuple:
                self.block_sparse_moe.router = _GraniteRouterStub(d, n_exp, k)
            else:
                self.block_sparse_moe.gate = nn.Linear(d, n_exp, bias=False)
            self.block_sparse_moe.experts = nn.ModuleList()

            def _fwd(x):
                flat = x.reshape(-1, x.shape[-1])
                if use_granite_tuple:
                    self.block_sparse_moe.router(flat)
                else:
                    self.block_sparse_moe.gate(flat)
                return x

            self.block_sparse_moe.forward = _fwd

        def forward(self, x):
            return self.block_sparse_moe(x)

    class _ArchStub(nn.Module):
        def __init__(self, model_type: str, norm_flag=..., use_granite_tuple: bool = False):
            super().__init__()
            cfg_dict = dict(
                model_type=model_type,
                hidden_size=8,
                num_local_experts=8,
                num_experts_per_tok=2,
            )
            if norm_flag is not ...:
                cfg_dict["norm_topk_prob"] = norm_flag
            self.config = SimpleNamespace(**cfg_dict)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList(
                [_MixtralOrGraniteLayer(8, 8, 2, use_granite_tuple=use_granite_tuple)]
            )
            self.model.norm = nn.LayerNorm(8)
            self.lm_head = nn.Linear(8, 16, bias=False)

        def forward(self, x):
            return self.lm_head(self.model.norm(self.model.layers[0](x)))

    # Mixtral without norm_topk_prob attribute defaults to True -> Top-2 sum to 1.0
    mixtral = _ArchStub("mixtral")
    mx_hooks = TransformerHookBank(mixtral)
    assert mx_hooks.norm_topk_prob is True
    with torch.inference_mode():
        mixtral(torch.randn(1, 1, 8))
        mx_col = mx_hooks.collect(source="experts")
    assert abs(sum(mx_col.moe["topk_weights"][0]) - 1.0) < 1e-2
    mx_hooks.remove()

    # GraniteMoE single-token decode (T=1) must ignore 1D sort_idx_1d/gates_1d and renormalize Top-2 from logits
    granite = _ArchStub("granitemoe", use_granite_tuple=True)
    gr_hooks = TransformerHookBank(granite)
    assert gr_hooks.norm_topk_prob is True
    with torch.inference_mode():
        granite(torch.randn(1, 1, 8))
        gr_col = gr_hooks.collect(source="experts")
    # If 1D gates_1d ([0.99, 0.99]) had been captured, sum would be 1.98; proper fallback sums to 1.0
    assert abs(sum(gr_col.moe["topk_weights"][0]) - 1.0) < 1e-2
    gr_hooks.remove()

    # Explicit norm_topk_prob=False (e.g., OLMoE / Qwen2-MoE) must be respected
    olmoe = _ArchStub("mixtral", norm_flag=False)
    ol_hooks = TransformerHookBank(olmoe)
    assert ol_hooks.norm_topk_prob is False
    with torch.inference_mode():
        olmoe(torch.randn(1, 1, 8))
        ol_col = ol_hooks.collect(source="experts")
    assert sum(ol_col.moe["topk_weights"][0]) < 0.99
    ol_hooks.remove()

    # Unknown / Jamba without norm_topk_prob stays False
    jamba = _ArchStub("jamba")
    jb_hooks = TransformerHookBank(jamba)
    assert jb_hooks.norm_topk_prob is False
    jb_hooks.remove()


def test_inkling2_loop_hooks_coda_lens_cache_isolation_and_pass_steering():
    """Verify real Inkling2LoopForCausalLM visit unrolling, message gates, Block-Final/Full Coda Lens
    cache isolation & numerical exactness, dynamic loop_passes, and pass-specific causal steering."""
    import asyncio
    import torch

    from neural_scope.engine import (
        GenerationConfig,
        LiveControls,
        PyTorchInferenceEngine,
        SteeringManager,
        build_tiny_loop_moe_model,
    )
    from neural_scope.protocol import ActivationFrame

    model, tok = build_tiny_loop_moe_model(
        n_physical_layers=8,
        block_size=2,
        loop_start=2,
        loop_end=6,
        loop_num_passes=3,
        n_experts=8,
        top_k=2,
        hidden_size=64,
    )
    engine = PyTorchInferenceEngine(
        model_id="tiny-inkling2-loop-test",
        device="cpu",
        dtype="fp32",
        model=model,
        tokenizer=tok,
    )

    info = engine.info()
    assert info["is_looped"] is True
    assert info["n_physical_layers"] == 8
    assert info["n_layers"] == 16
    assert info["is_moe"] is True
    assert info["n_experts"] == 8
    assert info["moe_top_k"] == 2
    assert info["has_block_attn_res"] is True
    assert info["has_message_gates"] is True
    assert info["loop"]["pass_boundaries"] == [2, 6, 10, 14]
    assert info["loop"]["pass_end_visits"] == [5, 9, 13]
    assert info["loop"]["can_change_passes"] is True
    assert info["loop"]["physical_to_visits"] == [
        [0],
        [1],
        [2, 6, 10],
        [3, 7, 11],
        [4, 8, 12],
        [5, 9, 13],
        [14],
        [15],
    ]

    # 1. Verify Full Coda Lens replay matches final logits AND leaves DynamicCache bit-for-bit untouched
    input_ids = torch.tensor([[1, 65, 66, 67, 68]], dtype=torch.long)
    next_tok = torch.tensor([[69]], dtype=torch.long)
    hooks = engine.hooks

    # Baseline run without Full Coda replay
    with torch.inference_mode():
        hooks.clear_step()
        hooks.set_coda_capture(False)
        out_base_pre = model(input_ids=input_ids, use_cache=True, return_dict=True)
        cache_base = getattr(out_base_pre, "cache", None) or out_base_pre.past_key_values
        _ = hooks.collect(
            source="residual",
            norm_mode="delta",
            logit_lens=True,
            final_logits=out_base_pre.logits[0, -1, :],
            coda_lens_mode="block_final",
        )
        hooks.clear_step()
        out_base_dec = model(input_ids=next_tok, cache=cache_base, use_cache=True, return_dict=True)
        base_dec_logits = out_base_dec.logits[0, -1, :].clone()
        base_col = hooks.collect(
            source="residual",
            norm_mode="delta",
            logit_lens=True,
            final_logits=base_dec_logits,
            coda_lens_mode="block_final",
        )

    # Full Coda replay run on the exact same inputs
    with torch.inference_mode():
        hooks.clear_step()
        hooks.set_coda_capture(True)
        out_coda_pre = model(input_ids=input_ids, use_cache=True, return_dict=True)
        cache_coda = getattr(out_coda_pre, "cache", None) or out_coda_pre.past_key_values
        pre_coda_col = hooks.collect(
            source="residual",
            norm_mode="delta",
            logit_lens=True,
            final_logits=out_coda_pre.logits[0, -1, :],
            coda_lens_mode="full_coda",
        )
        hooks.clear_step()
        out_coda_dec = model(input_ids=next_tok, cache=cache_coda, use_cache=True, return_dict=True)
        coda_dec_logits = out_coda_dec.logits[0, -1, :].clone()
        dec_coda_col = hooks.collect(
            source="residual",
            norm_mode="delta",
            logit_lens=True,
            final_logits=coda_dec_logits,
            coda_lens_mode="full_coda",
        )
        hooks.set_coda_capture(False)

    # Live decode logits after Full Coda replay on prefill must be bit-for-bit identical (zero cache mutation!)
    assert torch.allclose(base_dec_logits, coda_dec_logits, atol=1e-6), (
        f"Full Coda replay mutated live cache! max diff={(base_dec_logits - coda_dec_logits).abs().max().item()}"
    )
    # Inspect loop telemetry
    loop_meta = dec_coda_col.loop
    assert loop_meta is not None
    assert loop_meta["num_passes"] == 3
    assert loop_meta["coda_lens_mode"] == "full_coda"
    assert loop_meta["pass_gate_open"][0] == 0.0
    assert loop_meta["pass_gate_open"][1] > 0.0
    assert loop_meta["pass_gate_open"][2] > 0.0
    assert len(loop_meta["coda_lens"]) == 3
    assert pre_coda_col.loop is not None and pre_coda_col.loop["coda_lens_mode"] == "full_coda"
    # Pass 3 (final pass) Full Coda replay must match final model logits!
    ref_probs = torch.softmax(coda_dec_logits.float(), dim=-1)
    ref_tp, ref_ti = torch.topk(ref_probs, k=5)
    p3_coda = loop_meta["coda_lens"][2]
    assert p3_coda["mode"] == "full_coda"
    assert p3_coda["top_ids"][0] == int(ref_ti[0].item())
    assert abs(p3_coda["top_probs"][0] - float(ref_tp[0].item())) < 1e-3
    assert base_col.loop is not None and base_col.loop["coda_lens_mode"] == "block_final"

    # 2. Pass-specific causal steering: steer ONLY visit v=7 (L03·P2, Pass 2) -> Pass 1 stays untouched!
    hooks.clear_step()
    hooks.set_steering(None)
    with torch.inference_mode():
        _ = model(input_ids=input_ids, use_cache=False, return_dict=True)
        unsteered_res = [t.clone() for t in hooks._res_buf]

    steer_mgr = SteeringManager()
    steer_mgr.paint(
        "residual",
        [{"layer": 7, "neuron": n, "mode": "excite", "strength": 6.0} for n in range(16)],
    )
    hooks.clear_step()
    hooks.set_steering(steer_mgr.snapshot())
    with torch.inference_mode():
        _ = model(input_ids=input_ids, use_cache=False, return_dict=True)
        steered_res = [t.clone() for t in hooks._res_buf]
    hooks.set_steering(None)

    # Visits 0..6 (including Pass 1 sibling v=3 for physical layer 3!) must be bit-for-bit identical
    for v in range(7):
        assert torch.equal(unsteered_res[v], steered_res[v]), f"Visit {v} should be unaffected by steering v=7"
    # Visit 7 (L03·P2) and downstream Pass 3 sibling v=11 (L03·P3) must change!
    assert not torch.allclose(unsteered_res[7], steered_res[7]), "Visit 7 must be altered by steering"
    assert not torch.allclose(unsteered_res[11], steered_res[11]), "Causal ripple should propagate into Pass 3"

    # 3. End-to-end streaming + dynamic loop_passes switching (3P -> 2P -> 1P)
    async def _stream(passes: int | None, coda_mode: str):
        cfg = GenerationConfig(
            prompt="Loop test",
            max_new_tokens=2,
            source="experts",
            logit_lens=True,
            coda_lens_mode=coda_mode,
            loop_passes=passes,
        )
        controls = LiveControls(source="experts", logit_lens=True, coda_lens_mode=coda_mode)
        return [ev async for ev in engine.stream_generate(cfg, controls)]

    ev3 = asyncio.run(_stream(3, "block_final"))
    frames3 = [e for e in ev3 if isinstance(e, ActivationFrame)]
    assert len(frames3) >= 2
    assert frames3[-1].neurons_u8.shape == (16, 64)
    assert frames3[-1].router_u8 is not None and frames3[-1].router_u8.shape == (16, 8)
    assert frames3[-1].attention_u8.shape[:2] == (16, 4)
    assert len(frames3[-1].meta["logit_lens"]["topk_tokens"]) == 16

    ev2 = asyncio.run(_stream(2, "full_coda"))
    start2 = next(e for e in ev2 if isinstance(e, dict) and e.get("type") == "session_start")
    frames2 = [e for e in ev2 if isinstance(e, ActivationFrame)]
    assert start2["model"]["n_layers"] == 12
    assert start2["model"]["loop"]["loop_num_passes"] == 2
    assert frames2[-1].neurons_u8.shape == (12, 64)
    assert frames2[-1].router_u8 is not None and frames2[-1].router_u8.shape == (12, 8)
    assert len(frames2[-1].meta["loop"]["coda_lens"]) == 2

    info1 = engine.set_loop_passes(1)
    assert info1["is_looped"] is True
    assert info1["n_layers"] == 8
    assert info1["loop"]["loop_num_passes"] == 1


def test_inkling2_loop_multimodal_wrapper_detection():
    """Verify multimodal Inkling2LoopForConditionalGeneration (model.model.language_model.layers)
    unwraps text_config, final_norm, final_input, and streams visit-aligned activations cleanly."""
    import asyncio
    import torch
    from transformers.models.inkling2_loop import (
        Inkling2LoopConfig,
        Inkling2LoopForConditionalGeneration,
        Inkling2LoopTextConfig,
    )

    from neural_scope.engine import (
        GenerationConfig,
        LiveControls,
        PyTorchInferenceEngine,
        _ByteTokenizer,
    )
    from neural_scope.hooks import find_final_input, find_final_norm, find_transformer_layers
    from neural_scope.protocol import ActivationFrame

    text_cfg = Inkling2LoopTextConfig(
        vocab_size=256,
        unpadded_vocab_size=256,
        hidden_size=48,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=12,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=12,
        sliding_window_size=32,
        d_rel=4,
        rel_extent=32,
        layer_types=["hybrid_sliding", "hybrid"] * 3,
        max_position_embeddings=256,
        moe_intermediate_size=24,
        n_routed_experts=6,
        num_experts_per_tok=2,
        route_scale=8.0,
        n_layers_per_attn_res_block=2,
        loop_layer_index_start=2,
        loop_layer_index_end=4,
        loop_num_passes=2,
        loop_gate_rank=8,
    )
    vision_cfg = {
        "model_type": "inkling2_vision",
        "hidden_size": 32,
        "intermediate_size": 64,
        "projection_hidden_dim": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "text_hidden_size": 48,
    }
    cfg = Inkling2LoopConfig(text_config=text_cfg, vision_config=vision_cfg, image_token_id=255)
    cfg.text_config._attn_implementation = "eager"
    cfg._attn_implementation = "eager"
    torch.manual_seed(9)
    mm_model = Inkling2LoopForConditionalGeneration(cfg).eval()

    layers = find_transformer_layers(mm_model)
    assert len(layers) == 6
    assert find_final_norm(mm_model) is mm_model.model.language_model.norm
    assert find_final_input(mm_model) is mm_model.model.language_model.final_input

    engine = PyTorchInferenceEngine(
        model_id="tiny-inkling2-mm-test",
        device="cpu",
        dtype="fp32",
        model=mm_model,
        tokenizer=_ByteTokenizer(),
    )
    info = engine.info()
    assert info["is_looped"] is True
    assert info["n_physical_layers"] == 6
    assert info["n_layers"] == 8  # 2 pre + 2*2 loop + 2 post
    assert info["is_moe"] is True
    assert info["n_experts"] == 6

    async def _run():
        cfg_gen = GenerationConfig(prompt="MM loop", max_new_tokens=2, source="experts")
        controls = LiveControls(source="experts", logit_lens=True, coda_lens_mode="block_final")
        return [ev async for ev in engine.stream_generate(cfg_gen, controls)]

    events = asyncio.run(_run())
    frames = [e for e in events if isinstance(e, ActivationFrame)]
    assert len(frames) >= 2
    assert frames[-1].neurons_u8.shape == (8, 48)
    assert frames[-1].router_u8 is not None and frames[-1].router_u8.shape == (8, 6)
    assert frames[-1].meta["loop"]["num_passes"] == 2

