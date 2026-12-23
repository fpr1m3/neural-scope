"""End-to-end tests for 4-bit NF4 quantization of fused 3D MoE experts on transformers v5+."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, Qwen3MoeConfig, Qwen3MoeForCausalLM

from neural_scope.engine import (
    GenerationConfig,
    LiveControls,
    PyTorchInferenceEngine,
    _ByteTokenizer,
)
from neural_scope.protocol import ActivationFrame
from neural_scope.quant_moe import NF4Experts3D, enable_bnb_4bit_fused_moe


def _make_tiny_qwen3_moe_bf16() -> Qwen3MoeForCausalLM:
    cfg = Qwen3MoeConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=16,
        num_experts=8,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        norm_topk_prob=True,
        max_position_embeddings=256,
    )
    cfg._attn_implementation = "eager"
    torch.manual_seed(123)
    model = Qwen3MoeForCausalLM(cfg).to(torch.bfloat16).eval()
    # Initialize expert & router weights with realistic variance so quantization accuracy is testable
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "gate_up_proj" in name or "down_proj" in name:
                p.normal_(mean=0.0, std=0.05)
            elif "gate.weight" in name:
                p.normal_(mean=0.0, std=0.25)
    return model


def _bnb_4bit_cfg() -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )


def test_param_element_size_reports_half_byte_for_device_map():
    """Verify accelerate/transformers computes 0.5 bytes/param for NF4Experts3D during device_map='auto'."""
    from transformers.quantizers.auto import AutoHfQuantizer

    cfg = Qwen3MoeConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=16,
        num_experts=8,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        norm_topk_prob=True,
    )
    hf_q = AutoHfQuantizer.from_config(_bnb_4bit_cfg(), pre_quantized=False)
    with torch.device("meta"):
        model = Qwen3MoeForCausalLM(cfg)

    with enable_bnb_4bit_fused_moe():
        hf_q.preprocess_model(model=model, device_map={"": 0})
        checked = 0
        for name, param in model.named_parameters():
            if name.endswith((".experts.gate_up_proj", ".experts.down_proj")):
                assert hf_q.param_needs_quantization(model, name) is True
                assert hf_q.param_element_size(model, name, param) == 0.5
                checked += 1
        assert checked == 4


def test_nf4_experts_3d_standalone_fidelity():
    """Verify NF4Experts3D matches unquantized BF16 experts with >0.96 cosine similarity."""
    ref_model = _make_tiny_qwen3_moe_bf16()
    orig_exp = ref_model.model.layers[0].mlp.experts
    nf4_exp = NF4Experts3D.from_fused_experts(orig_exp, _bnb_4bit_cfg())
    nf4_exp.gate_up_proj = nf4_exp.quantize_expert_param("gate_up_proj", orig_exp.gate_up_proj)
    nf4_exp.down_proj = nf4_exp.quantize_expert_param("down_proj", orig_exp.down_proj)

    torch.manual_seed(7)
    x = torch.randn(6, 128, dtype=torch.bfloat16)
    idx = torch.tensor([[0, 3], [1, 2], [4, 7], [2, 5], [0, 6], [3, 7]])
    w = torch.tensor([[0.65, 0.35]] * 6, dtype=torch.bfloat16)
    with torch.inference_mode():
        y_ref = orig_exp(x, idx, w).float()
        y_nf4 = nf4_exp(x, idx, w).float()
    cos_sim = F.cosine_similarity(y_ref.reshape(-1), y_nf4.reshape(-1), dim=0).item()
    assert cos_sim > 0.96, f"NF4Experts3D standalone fidelity too low: cos={cos_sim:.4f}"


def test_nf4_fused_moe_from_pretrained_and_hooks(tmp_path):
    """Verify fused 3D Qwen3MoeExperts quantizes to NF4 on load, shrinks ~4x, and streams hooks."""
    ref_model = _make_tiny_qwen3_moe_bf16()
    ref_bytes = sum(
        layer.mlp.experts.gate_up_proj.nbytes + layer.mlp.experts.down_proj.nbytes
        for layer in ref_model.model.layers
    )

    ckpt_dir = tmp_path / "qwen3_moe_fused"
    ref_model.save_pretrained(ckpt_dir)

    inp = torch.tensor([[1, 72, 101, 108, 108, 111]], dtype=torch.long)
    with torch.inference_mode():
        ref_logits = ref_model(input_ids=inp).logits.float()

    with enable_bnb_4bit_fused_moe():
        q_model = AutoModelForCausalLM.from_pretrained(
            ckpt_dir,
            quantization_config=_bnb_4bit_cfg(),
            device_map={"": "cpu"},
            attn_implementation="eager",
            low_cpu_mem_usage=True,
        )
    q_model.eval()

    # 1. Verify all 4 layers' experts were converted to NF4Experts3D with uint8 packed weights (~4x smaller)
    q_bytes = 0
    for layer in q_model.model.layers:
        exp = layer.mlp.experts
        assert isinstance(exp, NF4Experts3D)
        assert exp.gate_up_proj.dtype == torch.uint8
        assert exp.down_proj.dtype == torch.uint8
        assert "gate_up_proj" in exp._qstates and len(exp._qstates["gate_up_proj"]) == 8
        assert "down_proj" in exp._qstates and len(exp._qstates["down_proj"]) == 8
        q_bytes += exp.gate_up_proj.nbytes + exp.down_proj.nbytes

    assert q_bytes == ref_bytes // 4, f"Expected exact 4x packed byte reduction: {q_bytes} vs {ref_bytes}"

    # 2. Verify end-to-end forward logits closely track BF16 reference (attention + experts both 4-bit)
    with torch.inference_mode():
        q_logits = q_model(input_ids=inp).logits.float()
    assert torch.isfinite(q_logits).all()
    cos_sim = F.cosine_similarity(ref_logits.reshape(-1), q_logits.reshape(-1), dim=0).item()
    assert cos_sim > 0.78, f"NF4 MoE logits drifted unexpectedly: cos={cos_sim:.4f}"

    # 3. Verify PyTorchInferenceEngine + TransformerHookBank end-to-end streaming on the 4-bit model
    engine = PyTorchInferenceEngine(
        model_id="Qwen3-MoE-NF4-Test",
        device="cpu",
        dtype="bf16",
        model=q_model,
        tokenizer=_ByteTokenizer(),
    )
    info = engine.info()
    assert info["is_moe"] is True
    assert info["n_layers"] == 4
    assert info["n_experts"] == 8
    assert info["moe_top_k"] == 2

    async def _run():
        cfg = GenerationConfig(prompt="NF4 MoE", max_new_tokens=3, source="experts")
        controls = LiveControls(source="experts")
        return [ev async for ev in engine.stream_generate(cfg, controls)]

    events = asyncio.run(_run())
    frames = [e for e in events if isinstance(e, ActivationFrame)]
    assert len(frames) >= 2
    last = frames[-1]
    assert last.router_u8 is not None and last.router_u8.shape == (4, 8)
    assert last.attention_u8.shape[:2] == (4, 8)
    assert last.neurons_u8.shape == (4, 128)


def test_nf4_fused_moe_legacy_per_expert_safetensors_checkpoint(tmp_path):
    """Verify Qwen/Qwen3-30B-A3B HF checkpoint format (separate experts.{e}.gate/up/down_proj)
    produces bit-identical NF4 weights and logits to the fused 3D checkpoint format."""
    ref_model = _make_tiny_qwen3_moe_bf16()
    fused_dir = tmp_path / "qwen3_moe_fused"
    ref_model.save_pretrained(fused_dir)

    ckpt_dir = tmp_path / "qwen3_moe_legacy"
    ckpt_dir.mkdir()
    ref_model.config.save_pretrained(ckpt_dir)

    # Export state_dict in Hugging Face Qwen/Qwen3-30B-A3B separate-expert key layout
    legacy_sd: dict[str, torch.Tensor] = {}
    for k, v in ref_model.state_dict().items():
        if k.endswith(".experts.gate_up_proj"):
            prefix = k[: -len(".gate_up_proj")]
            for e in range(v.shape[0]):
                gate_w, up_w = v[e].chunk(2, dim=0)
                legacy_sd[f"{prefix}.{e}.gate_proj.weight"] = gate_w.contiguous()
                legacy_sd[f"{prefix}.{e}.up_proj.weight"] = up_w.contiguous()
        elif k.endswith(".experts.down_proj"):
            prefix = k[: -len(".down_proj")]
            for e in range(v.shape[0]):
                legacy_sd[f"{prefix}.{e}.down_proj.weight"] = v[e].contiguous()
        else:
            legacy_sd[k] = v.contiguous()

    save_file(legacy_sd, str(ckpt_dir / "model.safetensors"))

    with enable_bnb_4bit_fused_moe():
        q_fused = AutoModelForCausalLM.from_pretrained(
            fused_dir,
            quantization_config=_bnb_4bit_cfg(),
            device_map={"": "cpu"},
            attn_implementation="eager",
            low_cpu_mem_usage=True,
        ).eval()
        q_legacy = AutoModelForCausalLM.from_pretrained(
            ckpt_dir,
            quantization_config=_bnb_4bit_cfg(),
            device_map={"": "cpu"},
            attn_implementation="eager",
            low_cpu_mem_usage=True,
        ).eval()

    for l_fused, l_legacy in zip(q_fused.model.layers, q_legacy.model.layers):
        assert isinstance(l_legacy.mlp.experts, NF4Experts3D)
        assert l_legacy.mlp.experts.gate_up_proj.dtype == torch.uint8
        assert l_legacy.mlp.experts.down_proj.dtype == torch.uint8
        assert torch.equal(l_fused.mlp.experts.gate_up_proj, l_legacy.mlp.experts.gate_up_proj)
        assert torch.equal(l_fused.mlp.experts.down_proj, l_legacy.mlp.experts.down_proj)

    inp = torch.tensor([[1, 81, 119, 101, 110]], dtype=torch.long)
    with torch.inference_mode():
        logits_fused = q_fused(input_ids=inp).logits
        logits_legacy = q_legacy(input_ids=inp).logits
    assert torch.isfinite(logits_legacy).all()
    assert torch.equal(logits_fused, logits_legacy)


def test_nf4_experts_3d_inkling2_softcapped_swiglu_fidelity():
    """Verify NF4Experts3D supports 2-arg Inkling2LoopSoftcappedSwiGLU(gate, up) with high fidelity."""
    from neural_scope.engine import build_tiny_loop_moe_model

    loop_model, _ = build_tiny_loop_moe_model(
        n_physical_layers=6,
        block_size=2,
        loop_start=2,
        loop_end=4,
        loop_num_passes=2,
        n_experts=8,
        top_k=2,
        hidden_size=128,
    )
    loop_model = loop_model.to(torch.bfloat16).eval()
    orig_exp = loop_model.model.layers[0].mlp.experts
    with torch.no_grad():
        orig_exp.gate_up_proj.normal_(mean=0.0, std=0.08)
        orig_exp.down_proj.normal_(mean=0.0, std=0.08)

    nf4_exp = NF4Experts3D.from_fused_experts(orig_exp, _bnb_4bit_cfg())
    assert nf4_exp._two_arg_act is True
    assert nf4_exp._accumulate_fp32 is True
    nf4_exp.gate_up_proj = nf4_exp.quantize_expert_param("gate_up_proj", orig_exp.gate_up_proj)
    nf4_exp.down_proj = nf4_exp.quantize_expert_param("down_proj", orig_exp.down_proj)

    torch.manual_seed(11)
    x = torch.randn(6, 128, dtype=torch.bfloat16)
    idx = torch.tensor([[0, 3], [1, 2], [4, 7], [2, 5], [0, 6], [3, 7]])
    w = torch.tensor([[4.8, 3.2]] * 6, dtype=torch.bfloat16)  # scaled route_scale=8.0
    with torch.inference_mode():
        y_ref = orig_exp(x, idx, w).float()
        y_nf4 = nf4_exp(x, idx, w).float()
    cos_sim = F.cosine_similarity(y_ref.reshape(-1), y_nf4.reshape(-1), dim=0).item()
    assert cos_sim > 0.96, f"NF4Experts3D Inkling2Loop fidelity too low: cos={cos_sim:.4f}"

