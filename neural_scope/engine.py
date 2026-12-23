"""Inference engines that yield real-time ActivationFrames per generated token.

Includes:
- `PyTorchInferenceEngine`: Real Hugging Face causal LM runner (CUDA / MPS / CPU)
  with eager attention weights + SwiGLU MLP & residual hooks.
- `DemoInferenceEngine`: Full Qwen3-4B-scale (36L x 9,728N x 32H) realistic
  neural + attention simulator for zero-download UI testing and demos.
- `build_tiny_qwen_model()`: Creates a tiny real PyTorch Qwen3ForCausalLM in memory
  for fast CI / end-to-end hook verification without multi-GB weights.
"""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import numpy as np

from neural_scope.protocol import ActivationFrame
from neural_scope.sae import DemoSAEAnalyzer, SAESteeringManager
from neural_scope.steering import SteeringManager, SteeringSnapshot, apply_steering_numpy
from neural_scope.topology import SLAB_COLS, compute_model_weight_topology


@dataclass
class GenerationConfig:
    prompt: str
    max_new_tokens: int = 128
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    repetition_penalty: float = 1.08
    use_chat_template: bool = True
    enable_thinking: bool = False
    source: str = "mlp"        # "mlp" | "residual" | "experts" | "logit_lens" | "sae"
    norm_mode: str = "delta"   # "delta" | "raw"
    logit_lens: bool = True    # Project residual stream through norm + lm_head per layer
    coda_lens_mode: str = "block_final"  # "block_final" | "full_coda" | "raw"
    loop_passes: int | None = None       # Optional pass override for variable-loop models
    max_tps: float = 0.0       # 0 = unlimited; >0 = throttle to target tokens/sec
    max_attn_tokens: int = 512


@dataclass
class LiveControls:
    """Mutable live controls updated asynchronously from WebSocket client commands."""

    source: str = "mlp"
    norm_mode: str = "delta"
    logit_lens: bool = True
    coda_lens_mode: str = "block_final"
    max_tps: float = 0.0
    paused: bool = False
    step_once: bool = False
    stop_requested: bool = False
    steering: SteeringManager = field(default_factory=SteeringManager)
    sae_steering: SAESteeringManager = field(default_factory=SAESteeringManager)
    _wake_event: asyncio.Event = field(default_factory=asyncio.Event)

    def wake(self) -> None:
        self._wake_event.set()
        self._wake_event.clear()


def select_device(requested: str = "auto") -> str:
    """Auto-detect best PyTorch accelerator: CUDA (4090) -> MPS (M5 Mac) -> CPU."""
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def select_dtype(device: str, requested: str = "auto"):
    """Choose optimal precision per accelerator."""
    import torch

    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if requested != "auto":
        return mapping[requested.lower()]

    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device == "mps":
        # Apple Silicon (M3/M4/M5 + PyTorch >= 2.4) supports bfloat16 natively
        return torch.bfloat16
    return torch.float32


def _sample_next_token(
    logits: Any,
    generated_ids: list[int],
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
) -> tuple[int, list[dict[str, Any]], dict[str, Any]]:
    """Sample a token id and return (next_id, raw_top5, sampled_info)."""
    import torch

    raw_logits = logits.detach().float()
    raw_probs = torch.softmax(raw_logits, dim=-1)
    top5_p, top5_i = torch.topk(raw_probs, k=min(5, raw_logits.numel()))
    top5 = [
        {"id": int(idx), "prob": round(float(prob), 4)}
        for idx, prob in zip(top5_i.cpu().tolist(), top5_p.cpu().tolist())
    ]

    scores = raw_logits.clone()

    # Apply light repetition penalty to previously seen tokens
    if repetition_penalty != 1.0 and generated_ids:
        seen = torch.tensor(list(set(generated_ids)), device=scores.device, dtype=torch.long)
        seen_scores = scores[seen]
        scores[seen] = torch.where(
            seen_scores < 0, seen_scores * repetition_penalty, seen_scores / repetition_penalty
        )

    if temperature <= 1e-4:
        next_id = int(torch.argmax(scores).item())
        sample_prob = 1.0
    else:
        scores = scores / temperature

        if top_k > 0 and top_k < scores.numel():
            kth = torch.topk(scores, k=top_k).values[-1]
            scores = torch.where(scores < kth, torch.full_like(scores, float("-inf")), scores)

        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(scores, descending=True)
            cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
            remove_mask = cumulative_probs > top_p
            remove_mask[0] = False
            sorted_logits = torch.where(remove_mask, torch.full_like(sorted_logits, float("-inf")), sorted_logits)
            scores = torch.full_like(scores, float("-inf"))
            scores.scatter_(0, sorted_indices, sorted_logits)

        sample_probs = torch.softmax(scores, dim=-1)
        next_id = int(torch.multinomial(sample_probs, num_samples=1).item())
        sample_prob = float(sample_probs[next_id].item())

    raw_prob = float(raw_probs[next_id].item())
    raw_rank = int((raw_logits > raw_logits[next_id]).sum().item()) + 1
    sampled_info: dict[str, Any] = {
        "id": next_id,
        "prob": round(raw_prob, 4),
        "sample_prob": round(sample_prob, 4),
        "rank": raw_rank,
    }
    return next_id, top5, sampled_info


def _pack_attentions(attentions: tuple[Any, ...], max_attn_tokens: int) -> tuple[np.ndarray, int]:
    """Stack last-token attention weights from all layers/visits on GPU -> uint8 [L, H, attn_len].

    Handles mixed sliding-window + full-attention architectures (e.g. Inkling 2 Mini)
    where sliding layers may have shorter KV lengths than full-attention layers.
    """
    import torch
    import torch.nn.functional as F

    # Each element: [batch=1, n_heads, q_len, kv_len]
    per_layer = [a[0, :, -1, :].float() for a in attentions]
    max_kv_len = max(int(p.shape[-1]) for p in per_layer)
    if max_kv_len > max_attn_tokens:
        attn_offset = max_kv_len - max_attn_tokens
        target_len = max_attn_tokens
        trimmed = [
            p[:, -target_len:] if p.shape[-1] > target_len else p
            for p in per_layer
        ]
    else:
        attn_offset = 0
        target_len = max_kv_len
        trimmed = per_layer

    dev = trimmed[0].device
    aligned = []
    for p in trimmed:
        if p.device != dev:
            p = p.to(dev)
        if p.shape[-1] < target_len:
            p = F.pad(p, (target_len - int(p.shape[-1]), 0), value=0.0)
        aligned.append(p)

    stacked = torch.stack(aligned, dim=0)  # [L, H, target_len]
    attn_u8 = torch.clamp(torch.round(stacked * 255.0), 0, 255).to(torch.uint8).cpu().numpy()
    return attn_u8, attn_offset


class PyTorchInferenceEngine:
    """Real PyTorch + Transformers engine streaming dense/MoE/looped activations and attention arcs."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-4B-Instruct-2507",
        device: str = "auto",
        dtype: str = "auto",
        load_in_4bit: bool = False,
        model: Any | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        import inspect

        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from neural_scope.hooks import TransformerHookBank, get_text_config

        self.model_id = model_id
        self.device = select_device(device)
        self.dtype = select_dtype(self.device, dtype)
        self.load_in_4bit = load_in_4bit and self.device == "cuda"

        if model is not None and tokenizer is not None:
            self.model = model.to(self.device)
            self.tokenizer = tokenizer
        else:
            print(f"[neural-scope] Loading tokenizer: {model_id}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)

            major_ver = int(transformers.__version__.split(".", 1)[0])
            dtype_key = "dtype" if major_ver >= 5 else "torch_dtype"
            load_kwargs: dict[str, Any] = {
                "attn_implementation": "eager",  # Required so output_attentions=True returns weights
                "low_cpu_mem_usage": True,
                dtype_key: self.dtype,
            }
            if self.device == "cuda":
                # Pin directly to the active GPU on single-GPU hosts (e.g. Colab T4/L4/A100, RTX 4090)
                # so transformers/accelerate streams shards straight into GPU VRAM instead of loading
                # the entire checkpoint into CPU System RAM first (and avoids "auto" spilling lm_head).
                if torch.cuda.device_count() == 1:
                    load_kwargs["device_map"] = {"": torch.cuda.current_device()}
                else:
                    load_kwargs["device_map"] = "auto"

            if self.load_in_4bit:
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=self.dtype,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )

            # Resolve AutoModelForCausalLM vs AutoModelForImageTextToText (e.g. inkling2_loop, Gemma 3 VLM)
            model_cls: Any = AutoModelForCausalLM
            vlm_cls: Any | None = None
            try:
                from transformers import AutoConfig, AutoModelForImageTextToText

                vlm_cls = AutoModelForImageTextToText
                hf_cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=False)
                if (
                    type(hf_cfg) not in AutoModelForCausalLM._model_mapping
                    and type(hf_cfg) in AutoModelForImageTextToText._model_mapping
                ):
                    model_cls = AutoModelForImageTextToText
            except Exception:  # noqa: BLE001
                pass

            quant_tag = "4-bit NF4" if self.load_in_4bit else str(self.dtype).replace("torch.", "")
            print(
                f"[neural-scope] Loading model {model_id} on {self.device} "
                f"({quant_tag}, eager attention, {model_cls.__name__})...",
                flush=True,
            )

            def _load_with_cls(cls_to_use: Any) -> Any:
                if self.load_in_4bit:
                    from neural_scope.quant_moe import enable_bnb_4bit_fused_moe

                    with enable_bnb_4bit_fused_moe():
                        return cls_to_use.from_pretrained(model_id, **load_kwargs)
                loaded = cls_to_use.from_pretrained(model_id, **load_kwargs)
                if "device_map" not in load_kwargs:
                    loaded = loaded.to(self.device)
                return loaded

            try:
                self.model = _load_with_cls(model_cls)
            except ValueError as exc:
                if (
                    model_cls is AutoModelForCausalLM
                    and vlm_cls is not None
                    and "Unrecognized configuration class" in str(exc)
                ):
                    print(
                        f"[neural-scope] Retrying {model_id} with {vlm_cls.__name__}...",
                        flush=True,
                    )
                    self.model = _load_with_cls(vlm_cls)
                else:
                    raise

            if self.device == "cuda" and torch.cuda.is_available():
                dev = torch.cuda.current_device()
                alloc_gb = torch.cuda.memory_allocated(dev) / (1024**3)
                res_gb = torch.cuda.memory_reserved(dev) / (1024**3)
                first_dev = next((p.device for p in self.model.parameters()), torch.device("cpu"))
                print(
                    f"[neural-scope] Weights placed on {first_dev} | "
                    f"GPU VRAM: {alloc_gb:.2f} GB allocated ({res_gb:.2f} GB reserved)",
                    flush=True,
                )

        self.model.eval()
        self.hooks = TransformerHookBank(self.model)

        # Resolve exact input embedding device (safe for device_map="auto" on 4-bit models)
        try:
            emb = self.model.get_input_embeddings()
            self._input_device = emb.weight.device if emb is not None else torch.device(self.device)
        except Exception:
            self._input_device = torch.device(self.device)

        fwd_params = inspect.signature(self.model.forward).parameters
        self._kv_arg_name = "cache" if "cache" in fwd_params else "past_key_values"

        cfg = get_text_config(self.model)
        self.n_layers = self.hooks.n_layers
        self.n_physical_layers = self.hooks.n_physical_layers
        self.is_looped = self.hooks.is_looped
        self.loop_schedule = self.hooks.loop_schedule
        self.has_block_attn_res = self.hooks.has_block_attn_res
        self.has_message_gates = self.hooks.has_message_gates
        self.mlp_dim = self.hooks.mlp_dim
        self.hidden_dim = self.hooks.hidden_dim
        self.n_heads = int(getattr(cfg, "num_attention_heads", getattr(cfg, "n_head", 0)))
        self.n_kv_heads = int(getattr(cfg, "num_key_value_heads", self.n_heads))
        self.vocab_size = int(getattr(cfg, "unpadded_vocab_size", getattr(cfg, "vocab_size", 0)))
        self.has_chat_template = bool(getattr(self.tokenizer, "chat_template", None))

        self.is_moe = self.hooks.is_moe
        self.n_experts = self.hooks.n_experts
        self.moe_top_k = self.hooks.moe_top_k
        self.has_shared_expert = self.hooks.has_shared_expert
        self.moe_layers = self.hooks.moe_layers
        self.has_logit_lens = self.hooks.has_logit_lens
        self._tok_cache: dict[int, str] = {}
        self._topology_cache: dict[str, dict[str, Any]] = {}

        if self.is_looped:
            loop_tag = (
                f"{self.n_physical_layers}L × {self.loop_schedule.loop_num_passes}P "
                f"({self.n_layers}V)"
            )
            moe_tag = f" | {self.n_experts}E (Top-{self.moe_top_k})" if self.is_moe else ""
            print(
                f"[neural-scope] Ready (Looped): {loop_tag}{moe_tag} | "
                f"{self.hidden_dim} hidden | {self.n_heads}Q/{self.n_kv_heads}KV heads on {self.device.upper()}"
            )
        elif self.is_moe:
            shared_str = " + shared" if self.has_shared_expert else ""
            print(
                f"[neural-scope] Ready (MoE): {self.n_layers}L | "
                f"{self.n_experts} experts (Top-{self.moe_top_k}{shared_str}) | "
                f"{self.hidden_dim} hidden | {self.n_heads}Q/{self.n_kv_heads}KV heads on {self.device.upper()}"
            )
        else:
            print(
                f"[neural-scope] Ready (Dense): {self.n_layers}L | {self.mlp_dim} MLP neurons/layer "
                f"({self.n_layers * self.mlp_dim:,} total) | {self.hidden_dim} hidden | "
                f"{self.n_heads}Q/{self.n_kv_heads}KV heads on {self.device.upper()}"
            )

    def set_loop_passes(self, num_passes: int) -> dict[str, Any]:
        """Update `loop_num_passes` for variable-loop models and rebuild visit schedule."""
        if not self.is_looped or not self.loop_schedule.can_change_passes:
            return self.info()
        sched = self.hooks.rebuild_loop_schedule(num_passes)
        self.loop_schedule = sched
        self.n_layers = sched.n_layers
        self.moe_layers = self.hooks.moe_layers
        self._topology_cache.clear()
        return self.info()

    def get_topology(self, source: str = "mlp") -> dict[str, Any]:
        """Compute (and cache) deterministic cortical weight-geometry permutation."""
        eff_src = "mlp" if source == "mlp" else "residual"
        cached = self._topology_cache.get(eff_src)
        if cached is not None:
            return cached
        topo = compute_model_weight_topology(
            self.model, self.hooks, source=eff_src, cols=SLAB_COLS
        )
        self._topology_cache[eff_src] = topo
        return topo

    def attach_sae(self, sae: Any) -> dict[str, Any]:
        """Attach a loaded SparseAutoencoder to this engine's hook bank."""
        self.sae = sae
        self.hooks.set_sae(sae)
        return sae.info()

    def detach_sae(self) -> None:
        """Detach any attached SparseAutoencoder from this engine's hook bank."""
        self.sae = None
        self.hooks.clear_sae()

    def sae_info(self) -> dict[str, Any] | None:
        sae = getattr(self, "sae", None)
        return sae.info() if sae is not None else None

    def info(self) -> dict[str, Any]:
        sae_meta = self.sae_info()
        payload: dict[str, Any] = {
            "mode": "pytorch",
            "model_id": self.model_id,
            "device": self.device,
            "dtype": "nf4-4bit" if self.load_in_4bit else str(self.dtype).replace("torch.", ""),
            "n_layers": self.n_layers,
            "n_physical_layers": self.n_physical_layers,
            "mlp_dim": self.mlp_dim,
            "hidden_dim": self.hidden_dim,
            "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads,
            "total_mlp_neurons": self.n_layers * self.mlp_dim,
            "has_chat_template": self.has_chat_template,
            "is_moe": self.is_moe,
            "n_experts": self.n_experts,
            "moe_top_k": self.moe_top_k,
            "has_shared_expert": self.has_shared_expert,
            "moe_layers": self.moe_layers,
            "is_looped": self.is_looped,
            "has_block_attn_res": self.has_block_attn_res,
            "has_message_gates": self.has_message_gates,
            "has_logit_lens": self.has_logit_lens,
            "has_final_norm": self.hooks.has_final_norm,
            "has_topology": True,
            "has_steering": True,
            "has_sae": sae_meta is not None,
            "sae": sae_meta,
        }
        if self.is_looped:
            payload["loop"] = self.loop_schedule.to_dict()
        return payload

    def _encode_prompt(self, cfg: GenerationConfig) -> list[int]:
        text = cfg.prompt
        if cfg.use_chat_template and self.has_chat_template:
            messages = [{"role": "user", "content": cfg.prompt}]
            try:
                text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=cfg.enable_thinking,
                )
            except TypeError:
                text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        ids = self.tokenizer.encode(text, add_special_tokens=not (cfg.use_chat_template and self.has_chat_template))
        return ids if ids else [self.tokenizer.bos_token_id or 0]

    def _decode_token(self, token_id: int) -> str:
        cached = self._tok_cache.get(token_id)
        if cached is not None:
            return cached
        decoded = self.tokenizer.decode([token_id], skip_special_tokens=False)
        if len(self._tok_cache) < 32768:
            self._tok_cache[token_id] = decoded
        return decoded

    def _attach_logit_lens_tokens(self, lens: dict[str, Any] | None) -> dict[str, Any] | None:
        if lens is None:
            return None
        lens["target_text"] = self._decode_token(int(lens["target_id"]))
        lens["topk_tokens"] = [
            [self._decode_token(int(tid)) for tid in row]
            for row in lens["topk_ids"]
        ]
        return lens

    def _attach_loop_coda_tokens(self, loop_meta: dict[str, Any] | None) -> dict[str, Any] | None:
        if loop_meta is None:
            return None
        for entry in loop_meta.get("coda_lens") or []:
            if "top_ids" in entry:
                entry["top_tokens"] = [self._decode_token(int(tid)) for tid in entry["top_ids"]]
            if "target_id" in entry:
                entry["target_text"] = self._decode_token(int(entry["target_id"]))
        return loop_meta

    async def stream_generate(
        self,
        cfg: GenerationConfig,
        controls: LiveControls,
    ) -> AsyncIterator[dict[str, Any] | ActivationFrame]:
        import torch

        if (
            self.is_looped
            and cfg.loop_passes is not None
            and self.loop_schedule.can_change_passes
            and int(cfg.loop_passes) != self.loop_schedule.loop_num_passes
        ):
            self.set_loop_passes(int(cfg.loop_passes))

        self.hooks.reset_ema()
        self.hooks.set_sae_steering(controls.sae_steering)
        prompt_ids = self._encode_prompt(cfg)
        prompt_tokens = [self._decode_token(tid) for tid in prompt_ids]
        all_token_ids = list(prompt_ids)

        special_ids = set(getattr(self.tokenizer, "all_special_ids", None) or ())
        bos_id = getattr(self.tokenizer, "bos_token_id", None)
        if bos_id is not None:
            special_ids.add(int(bos_id))
        token0_is_special = bool(prompt_ids) and int(prompt_ids[0]) in special_ids
        token0_is_bos = bool(prompt_ids) and bos_id is not None and int(prompt_ids[0]) == int(bos_id)

        yield {
            "type": "session_start",
            "prompt": cfg.prompt,
            "prompt_tokens": prompt_tokens,
            "prompt_len": len(prompt_ids),
            "token0_is_special": token0_is_special,
            "token0_is_bos": token0_is_bos,
            "model": self.info(),
        }

        def _extract_cache(outputs: Any) -> Any:
            c = getattr(outputs, "cache", None)
            return c if c is not None else getattr(outputs, "past_key_values", None)

        def _prefill_step():
            t0 = time.perf_counter()
            self.hooks.clear_step()
            steer_snap = controls.steering.snapshot()
            self.hooks.set_steering(steer_snap)
            req_source = controls.source
            req_norm = "raw" if controls.norm_mode == "raw" else "delta"
            req_lens = controls.logit_lens
            req_coda = (
                controls.coda_lens_mode
                if controls.coda_lens_mode in ("block_final", "full_coda", "raw")
                else "block_final"
            )
            self.hooks.set_coda_capture(req_coda == "full_coda")
            input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self._input_device)
            with torch.inference_mode():
                outputs = self.model(
                    input_ids=input_ids,
                    use_cache=True,
                    output_attentions=True,
                    return_dict=True,
                )
                last_logits = outputs.logits[0, -1, :]
                collected = self.hooks.collect(
                    source=req_source,
                    norm_mode=req_norm,
                    logit_lens=req_lens,
                    final_logits=last_logits,
                    coda_lens_mode=req_coda,
                )
                attn_u8, attn_offset = _pack_attentions(outputs.attentions, cfg.max_attn_tokens)
                next_id, top5, sampled_info = _sample_next_token(
                    last_logits,
                    all_token_ids,
                    cfg.temperature,
                    cfg.top_p,
                    cfg.top_k,
                    cfg.repetition_penalty,
                )
                past_kv_out = _extract_cache(outputs)
                del outputs
            self.hooks.clear_step()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            for item in top5:
                item["text"] = self._decode_token(item["id"])
            sampled_info["text"] = self._decode_token(next_id)
            if collected.logit_lens is not None:
                self._attach_logit_lens_tokens(collected.logit_lens)
            if collected.loop is not None:
                self._attach_loop_coda_tokens(collected.loop)
            return past_kv_out, collected, attn_u8, attn_offset, next_id, top5, sampled_info, steer_snap, dt_ms

        try:
            (
                past_kv,
                collected,
                attn_u8,
                attn_offset,
                next_id,
                top5,
                sampled_info,
                steer_snap,
                dt_ms,
            ) = await asyncio.to_thread(_prefill_step)

            prefill_meta: dict[str, Any] = {
                "type": "frame",
                "step": 0,
                "token_index": len(prompt_ids) - 1,
                "token_id": prompt_ids[-1],
                "token_text": prompt_tokens[-1],
                "is_prompt": True,
                "seq_len": len(prompt_ids),
                "attn_offset": attn_offset,
                "step_ms": round(dt_ms, 2),
                "tok_per_sec": round(1000.0 / max(dt_ms, 0.1), 1),
                "source": collected.source,
                "neuron_source": collected.source,
                "norm_mode": collected.norm_mode,
                "layer_stats": collected.layer_stats,
                "top_neurons": collected.top_neurons,
                "top_logits": top5,
                "sampled_token": sampled_info,
            }
            if collected.moe is not None:
                prefill_meta["moe"] = collected.moe
            if collected.logit_lens is not None:
                prefill_meta["logit_lens"] = collected.logit_lens
            if collected.loop is not None:
                prefill_meta["loop"] = collected.loop
            if collected.sae is not None:
                prefill_meta["sae"] = collected.sae
            if not steer_snap.is_empty:
                prefill_meta["steering"] = steer_snap.summary()

            # Emit prefill boundary frame (last prompt token predicting first generated token)
            yield ActivationFrame(
                meta=prefill_meta,
                neurons_u8=collected.neurons_u8,
                attention_u8=attn_u8,
                router_u8=collected.router_u8,
            )

            eos_ids = set()
            if self.tokenizer.eos_token_id is not None:
                if isinstance(self.tokenizer.eos_token_id, (list, tuple, set)):
                    eos_ids.update(self.tokenizer.eos_token_id)
                else:
                    eos_ids.add(int(self.tokenizer.eos_token_id))
            gen_cfg_eos = getattr(self.model.generation_config, "eos_token_id", None)
            if gen_cfg_eos is not None:
                if isinstance(gen_cfg_eos, (list, tuple, set)):
                    eos_ids.update(int(x) for x in gen_cfg_eos)
                else:
                    eos_ids.add(int(gen_cfg_eos))

            def _decode_step(cur_token_id: int, kv_cache: Any):
                t0 = time.perf_counter()
                self.hooks.clear_step()
                snap_s = controls.steering.snapshot()
                self.hooks.set_steering(snap_s)
                req_source = controls.source
                req_norm = "raw" if controls.norm_mode == "raw" else "delta"
                req_lens = controls.logit_lens
                req_coda = (
                    controls.coda_lens_mode
                    if controls.coda_lens_mode in ("block_final", "full_coda", "raw")
                    else "block_final"
                )
                self.hooks.set_coda_capture(req_coda == "full_coda")
                inp = torch.tensor([[cur_token_id]], dtype=torch.long, device=self._input_device)
                with torch.inference_mode():
                    fwd_kwargs = {
                        "input_ids": inp,
                        self._kv_arg_name: kv_cache,
                        "use_cache": True,
                        "output_attentions": True,
                        "return_dict": True,
                    }
                    outputs = self.model(**fwd_kwargs)
                    last_logits = outputs.logits[0, -1, :]
                    collected_s = self.hooks.collect(
                        source=req_source,
                        norm_mode=req_norm,
                        logit_lens=req_lens,
                        final_logits=last_logits,
                        coda_lens_mode=req_coda,
                    )
                    attn_s, offset_s = _pack_attentions(outputs.attentions, cfg.max_attn_tokens)
                    nxt_id, top5_s, sampled_s = _sample_next_token(
                        last_logits,
                        all_token_ids,
                        cfg.temperature,
                        cfg.top_p,
                        cfg.top_k,
                        cfg.repetition_penalty,
                    )
                    past_kv_s = _extract_cache(outputs)
                    del outputs
                self.hooks.clear_step()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                for item in top5_s:
                    item["text"] = self._decode_token(item["id"])
                sampled_s["text"] = self._decode_token(nxt_id)
                if collected_s.logit_lens is not None:
                    self._attach_logit_lens_tokens(collected_s.logit_lens)
                if collected_s.loop is not None:
                    self._attach_loop_coda_tokens(collected_s.loop)
                return past_kv_s, collected_s, attn_s, offset_s, nxt_id, top5_s, sampled_s, snap_s, elapsed_ms

            ema_tps = 0.0
            for step in range(1, cfg.max_new_tokens + 1):
                if controls.stop_requested:
                    break

                while controls.paused and not controls.step_once and not controls.stop_requested:
                    await asyncio.sleep(0.03)
                if controls.stop_requested:
                    break
                if controls.step_once:
                    controls.step_once = False

                cur_id = next_id
                cur_text = self._decode_token(cur_id)
                all_token_ids.append(cur_id)

                if cur_id in eos_ids and step > 1:
                    break

                t_wall = time.perf_counter()
                (
                    past_kv,
                    collected,
                    attn_u8,
                    attn_offset,
                    next_id,
                    top5,
                    sampled_info,
                    steer_snap,
                    dt_ms,
                ) = await asyncio.to_thread(_decode_step, cur_id, past_kv)

                inst_tps = 1000.0 / max(dt_ms, 0.1)
                ema_tps = inst_tps if ema_tps == 0.0 else (0.75 * ema_tps + 0.25 * inst_tps)

                frame_meta: dict[str, Any] = {
                    "type": "frame",
                    "step": step,
                    "token_index": len(all_token_ids) - 1,
                    "token_id": cur_id,
                    "token_text": cur_text,
                    "is_prompt": False,
                    "seq_len": len(all_token_ids),
                    "attn_offset": attn_offset,
                    "step_ms": round(dt_ms, 2),
                    "tok_per_sec": round(ema_tps, 1),
                    "source": collected.source,
                    "neuron_source": collected.source,
                    "norm_mode": collected.norm_mode,
                    "layer_stats": collected.layer_stats,
                    "top_neurons": collected.top_neurons,
                    "top_logits": top5,
                    "sampled_token": sampled_info,
                }
                if collected.moe is not None:
                    frame_meta["moe"] = collected.moe
                if collected.logit_lens is not None:
                    frame_meta["logit_lens"] = collected.logit_lens
                if collected.loop is not None:
                    frame_meta["loop"] = collected.loop
                if collected.sae is not None:
                    frame_meta["sae"] = collected.sae
                if not steer_snap.is_empty:
                    frame_meta["steering"] = steer_snap.summary()

                yield ActivationFrame(
                    meta=frame_meta,
                    neurons_u8=collected.neurons_u8,
                    attention_u8=attn_u8,
                    router_u8=collected.router_u8,
                )

                if controls.max_tps > 0:
                    target_dt = 1.0 / controls.max_tps
                    remaining = target_dt - (time.perf_counter() - t_wall)
                    if remaining > 0.002:
                        await asyncio.sleep(remaining)

                if next_id in eos_ids:
                    break

            yield {"type": "session_end", "total_tokens": len(all_token_ids)}
        finally:
            self.hooks.clear_steering()
            self.hooks.set_coda_capture(False)


class _ByteTokenizer:
    """Minimal deterministic byte tokenizer for fast in-memory PyTorch tests."""

    bos_token_id = 1
    eos_token_id = 2
    chat_template = None

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        raw = [max(3, min(255, b)) for b in text.encode("utf-8")]
        return ([1] + raw) if add_special_tokens else raw

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        out = []
        for tid in ids:
            if tid == 1:
                if not skip_special_tokens:
                    out.append("<bos>")
            elif tid == 2:
                if not skip_special_tokens:
                    out.append("<eos>")
            else:
                ch = chr(tid) if 32 <= tid < 127 else f"\\x{tid:02x}"
                out.append(ch)
        return "".join(out)


def build_tiny_qwen_model():
    """Build a small real PyTorch Qwen3ForCausalLM (in memory) for fast verification."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=384,
        num_hidden_layers=6,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=16,
        max_position_embeddings=512,
    )
    cfg._attn_implementation = "eager"
    torch.manual_seed(42)
    model = Qwen3ForCausalLM(cfg)
    model.eval()
    return model, _ByteTokenizer()


def build_tiny_qwen3_moe_model(
    n_layers: int = 6,
    n_experts: int = 16,
    top_k: int = 4,
    decoder_sparse_step: int = 1,
):
    """Build a small real PyTorch Qwen3MoeForCausalLM (in memory) for fast MoE verification."""
    import torch
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    cfg = Qwen3MoeConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=96,
        num_hidden_layers=n_layers,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=16,
        num_experts=n_experts,
        num_experts_per_tok=top_k,
        decoder_sparse_step=decoder_sparse_step,
        norm_topk_prob=True,
        max_position_embeddings=512,
    )
    cfg._attn_implementation = "eager"
    torch.manual_seed(42)
    model = Qwen3MoeForCausalLM(cfg)
    model.eval()
    return model, _ByteTokenizer()


def build_tiny_loop_moe_model(
    n_physical_layers: int = 8,
    block_size: int = 2,
    loop_start: int = 2,
    loop_end: int = 6,
    loop_num_passes: int = 3,
    n_experts: int = 8,
    top_k: int = 2,
    hidden_size: int = 64,
):
    """Build a tiny real PyTorch Inkling2LoopForCausalLM (in memory) for fast loop verification.

    Default topology: 8 physical layers (L0-L1 pre, L2-L5 looped x3, L6-L7 coda) -> 16 logical visits,
    with real Attention Residuals, Message Gates, Softcapped SwiGLU MoE experts, and causal short convs.
    """
    import torch
    from transformers.models.inkling2_loop import Inkling2LoopForCausalLM, Inkling2LoopTextConfig

    layer_types = [
        "hybrid" if (i + 1) % block_size == 0 else "hybrid_sliding"
        for i in range(n_physical_layers)
    ]
    cfg = Inkling2LoopTextConfig(
        vocab_size=256,
        unpadded_vocab_size=256,
        hidden_size=hidden_size,
        num_hidden_layers=n_physical_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=max(8, hidden_size // 4),
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=max(8, hidden_size // 4),
        sliding_window_size=64,
        d_rel=4,
        rel_extent=64,
        layer_types=layer_types,
        max_position_embeddings=512,
        moe_intermediate_size=32,
        n_routed_experts=n_experts,
        num_experts_per_tok=top_k,
        route_scale=8.0,
        n_layers_per_attn_res_block=block_size,
        loop_layer_index_start=loop_start,
        loop_layer_index_end=loop_end,
        loop_num_passes=loop_num_passes,
        loop_gate_rank=16,
        eos_token_id=2,
        bos_token_id=1,
    )
    cfg._attn_implementation = "eager"
    torch.manual_seed(42)
    model = Inkling2LoopForCausalLM(cfg)
    # Give message gate & block attention projections small non-zero init so gates/residuals move meaningfully in CI
    with torch.no_grad():
        for name, param in model.named_parameters():
            if any(
                tag in name
                for tag in (
                    "message_gate_proj",
                    "forget_gate_proj",
                    "attention_input.query",
                    "mlp_input.query",
                    "final_input.query",
                    "message_input.query",
                )
            ):
                param.normal_(mean=0.0, std=0.15)
    model.eval()
    return model, _ByteTokenizer()


# ---------------------------------------------------------------------------
# Realistic Qwen3-4B-Scale Demo Engine (36L x 9,728 MLP neurons x 32 heads)
# ---------------------------------------------------------------------------

_DEMO_SCRIPTS: list[tuple[str, list[str]]] = [
    (
        "induction",
        [
            " Let", "'s", " trace", " the", " signal", " step", " by", " step", ".",
            "\n\n", "First", ",", " early", " layers", " (", "L0", "–", "L8", ")", " tokenize",
            " syntax", " and", " bind", " each", " word", " to", " its", " immediate", " predecessor", ".",
            " Next", ",", " mid", "-network", " induction", " heads", " (", "L12", "–", "L24", ")",
            " fire", " strong", " long", "-range", " attention", " arcs", " back", " to", " matching",
            " entities", " in", " the", " prompt", ",", " retrieving", " key", " factual", " associations",
            " stored", " inside", " SwiGLU", " MLP", " neurons", ".",
            "\n\n", "Finally", ",", " layers", " L26", "–", "L35", " sharpen", " the", " residual",
            " stream", " toward", " the", " exact", " output", " token", " before", " projecting",
            " through", " `", "lm_head", "`", ".",
        ],
    ),
    (
        "code",
        [
            " Here", " is", " a", " fast", " GPU", " ring", " buffer", " pattern", ":", "\n\n",
            "```", "python", "\n", "def", " pack_activations", "(", "layers", ":", " list", "[",
            "Tensor", "]", ")", " ->", " bytes", ":", "\n",
            "    ", "stacked", " =", " torch", ".", "stack", "(", "layers", ",", " dim", "=", "0", ")", "\n",
            "    ", "normed", " =", " torch", ".", "tanh", "(", "stacked", " /", " 3.0", ")", "\n",
            "    ", "u8", " =", " (", "normed", " *", " 127", " +", " 128", ")", ".", "to", "(",
            "torch", ".", "uint8", ")", "\n",
            "    ", "return", " u8", ".", "cpu", "(", ")", ".", "numpy", "(", ")", ".", "tobytes", "(", ")", "\n",
            "```", "\n", "Doing", " one", " single", " `.cpu()`", " transfer", " avoids", " 36",
            " pipeline", " stalls", " per", " token", ".",
        ],
    ),
    (
        "metaphor",
        [
            " Imagine", " a", " glass", " orchestra", " thirty", "-six", " stories", " tall", ".",
            " Each", " time", " a", " word", " enters", " the", " lobby", ",", " ripples", " of",
            " amber", " and", " cyan", " climb", " the", " stairwell", "—", "some", " chambers",
            " hum", " softly", " with", " grammar", ",", " while", " higher", " galleries", " ignite",
            " with", " memory", ",", " rhythm", ",", " and", " meaning", ".",
            " Attention", " arcs", " stretch", " backward", " like", " luminous", " harp", " strings",
            " plucking", " earlier", " motifs", " into", " the", " present", " chord", ".",
        ],
    ),
]


def _simple_tokenize(text: str) -> list[str]:
    """Readable whitespace-preserving tokenization for demo mode."""
    tokens: list[str] = ["<|im_start|>"]
    buf = ""
    for ch in text:
        if ch.isalnum() or ch in ("_", "'"):
            buf += ch
        else:
            if buf:
                tokens.append(buf)
                buf = ""
            if ch == " ":
                buf = " "
            else:
                tokens.append(ch)
    if buf:
        tokens.append(buf)
    tokens.append("<|im_end|>")
    return tokens


class DemoInferenceEngine:
    """Zero-download Qwen3-4B-scale simulator (36L x 9,728 MLP neurons x 32 heads)."""

    def __init__(
        self,
        n_layers: int = 36,
        mlp_dim: int = 9728,
        hidden_dim: int = 2560,
        n_heads: int = 32,
    ) -> None:
        self.model_id = "Qwen/Qwen3-4B-Instruct-2507 (Simulated)"
        self.n_layers = n_layers
        self.mlp_dim = mlp_dim
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self._rng = np.random.default_rng(2026)

        # Persistent "massive activation" outlier columns to make delta vs raw toggle visibly meaningful!
        self._outlier_cols_mlp = self._rng.integers(0, mlp_dim, size=18)
        self._outlier_cols_res = self._rng.integers(0, hidden_dim, size=10)
        # Precompute smooth neuron cluster masks per layer for realistic circuit bands
        self._layer_phase = np.linspace(0.0, 2.0 * math.pi, n_layers, dtype=np.float32)

        # Latent cortical permutations: maps coherent 2D cortical slab slots -> scrambled raw indices
        # (reflecting transformer neuron permutation symmetry so Index looks scattered while
        # Cortical sorting snaps co-firing semantic circuits into organic 2D/3D brain islands!)
        perm_rng = np.random.default_rng(7777)
        self._sim_perm_mlp = np.vstack(
            [perm_rng.permutation(mlp_dim).astype(np.int32) for _ in range(n_layers)]
        )
        self._sim_perm_res_shared = perm_rng.permutation(hidden_dim).astype(np.int32)
        self._sim_perm_res = np.broadcast_to(
            self._sim_perm_res_shared[None, :], (n_layers, hidden_dim)
        ).copy()
        self._demo_sae: DemoSAEAnalyzer | None = DemoSAEAnalyzer(layer=n_layers // 2)

    def sae_info(self) -> dict[str, Any] | None:
        return self._demo_sae.info() if self._demo_sae is not None else None

    def attach_sae(self, sae: Any) -> dict[str, Any]:
        if isinstance(sae, DemoSAEAnalyzer):
            self._demo_sae = sae
        else:
            layer = getattr(sae, "layer", self.n_layers // 2)
            d_sae = getattr(sae, "d_sae", 16384)
            self._demo_sae = DemoSAEAnalyzer(layer=layer, d_sae=d_sae)
        return self._demo_sae.info()

    def detach_sae(self) -> None:
        self._demo_sae = None

    def get_topology(self, source: str = "mlp") -> dict[str, Any]:
        """Return deterministic simulated weight-geometry cortical map."""
        eff_src = "mlp" if source == "mlp" else "residual"
        is_mlp = eff_src == "mlp"
        perm = self._sim_perm_mlp if is_mlp else self._sim_perm_res
        return {
            "source": eff_src,
            "mode": "weights",
            "n_layers": self.n_layers,
            "n_neurons": self.mlp_dim if is_mlp else self.hidden_dim,
            "slab_cols": SLAB_COLS,
            "shared_across_layers": not is_mlp,
            "method": (
                "Simulated MLP weight-space cortical map (Procrustes-aligned)"
                if is_mlp
                else "Simulated residual-stream cortical map (vertically aligned)"
            ),
            "perm": perm,
        }

    def info(self) -> dict[str, Any]:
        sae_meta = self.sae_info()
        return {
            "mode": "demo",
            "model_id": self.model_id,
            "device": "simulated-qwen3-4b",
            "dtype": "uint8-stream",
            "n_layers": self.n_layers,
            "mlp_dim": self.mlp_dim,
            "hidden_dim": self.hidden_dim,
            "n_heads": self.n_heads,
            "n_kv_heads": 8,
            "total_mlp_neurons": self.n_layers * self.mlp_dim,
            "has_chat_template": True,
            "is_moe": False,
            "n_experts": 0,
            "moe_top_k": 0,
            "has_shared_expert": False,
            "moe_layers": [],
            "has_logit_lens": True,
            "has_final_norm": True,
            "has_topology": True,
            "has_steering": True,
            "has_sae": sae_meta is not None,
            "sae": sae_meta,
        }

    def _pick_script(self, prompt: str) -> list[str]:
        low = prompt.lower()
        if any(k in low for k in ("code", "python", "function", "buffer", "pytorch", "cuda")):
            return _DEMO_SCRIPTS[1][1]
        if any(k in low for k in ("poem", "metaphor", "story", "orchestra", "creative", "music")):
            return _DEMO_SCRIPTS[2][1]
        return _DEMO_SCRIPTS[0][1]

    def _synth_logit_lens(
        self,
        step: int,
        cur_token: str,
        top_logits: list[dict[str, Any]],
        regime: str | None = None,
    ) -> dict[str, Any]:
        """Synthesize a realistic layer-by-layer Logit Lens crystallization trajectory."""
        L = self.n_layers
        K = 5
        target_id = int(top_logits[0]["id"])
        target_text = str(top_logits[0]["text"])
        final_p = float(top_logits[0]["prob"])

        seed = (abs(hash(target_text)) + abs(hash(cur_token)) * 31 + step * 4099) & 0xFFFFFFFF
        rng = np.random.default_rng(seed)

        # Easy syntax/punctuation crystallizes earlier; content/code/math crystallizes deeper
        stripped = target_text.strip()
        is_simple = len(stripped) <= 2 or stripped.lower() in ("the", "of", "in", "to", "and", "a", "for")
        if is_simple or regime in ("syntax", "punct"):
            c_frac = float(rng.uniform(0.42, 0.60))
        else:
            c_frac = float(rng.uniform(0.58, 0.80))
        c_layer = max(1, min(L - 1, int(round(c_frac * (L - 1)))))

        early_pool = [cur_token, " the", ",", "\n", " of", " and", " to", " in", " a", " is", " that", "."]
        mid_pools: dict[str, list[str]] = {
            "code": [" def", " return", " torch", "(", " =", " self", " Tensor", " dim", " x", " if"],
            "math": [" =", " 8", " log", " Σ", " p", " 128", " ×", " +", " -1", " k"],
            "think": [" layer", " route", " token", " expert", " weight", " flow", " step", " model", " norm"],
            "prose": [" light", " stream", " voice", " layer", " wave", " pattern", " glass", " memory", " chord"],
            "syntax": [" the", " that", " with", " from", " into", " for", " each", " while", " and"],
            "punct": [".", ",", ":", ")", "\n", "—", ";", " ("],
        }
        mid_pool = mid_pools.get(regime or "", mid_pools["think"])
        runner_ups = [item["text"] for item in top_logits[1:]]
        runner_ids = [int(item["id"]) for item in top_logits[1:]]

        # Stable competing candidate during mid-layers before crystallization
        decoy_1 = mid_pool[int(seed % len(mid_pool))]
        decoy_2 = mid_pool[int((seed // 7 + 3) % len(mid_pool))]
        if decoy_1 == target_text:
            decoy_1 = runner_ups[0] if runner_ups else " the"
        if decoy_2 in (target_text, decoy_1):
            decoy_2 = runner_ups[1] if len(runner_ups) > 1 else " of"

        topk_ids: list[list[int]] = []
        topk_tokens: list[list[str]] = []
        topk_probs: list[list[float]] = []
        target_probs: list[float] = []
        target_ranks: list[int] = []
        entropies: list[float] = []
        kl_vals: list[float] = []

        for l in range(L):
            depth = l / max(1, L - 1)
            # Smooth sigmoid emergence of target token probability around c_layer
            x_sig = (l - c_layer) / max(1.5, L * 0.10)
            sig = 1.0 / (1.0 + math.exp(-x_sig))
            noise = float(rng.uniform(-0.015, 0.015))
            if l == L - 1:
                t_prob = final_p
            else:
                t_prob = float(np.clip(0.002 + (final_p - 0.002) * (sig ** 1.15) + noise * depth, 0.001, 0.96))

            if l >= c_layer:
                # Crystallized: target_text is rank #1
                t_rank = 1
                row_toks = [target_text]
                row_ids = [target_id]
                # Fill remaining 4 candidates from final runner-ups + mid decoy
                extras = list(zip(runner_ids, runner_ups))
                for rid, rtok in extras:
                    if rtok not in row_toks and len(row_toks) < K:
                        row_toks.append(rtok)
                        row_ids.append(rid)
                while len(row_toks) < K:
                    row_toks.append(early_pool[len(row_toks) % len(early_pool)])
                    row_ids.append(500 + len(row_toks))

                rem = max(0.02, 1.0 - t_prob)
                if l == L - 1:
                    row_probs = [float(item["prob"]) for item in top_logits[:K]]
                else:
                    w_rest = np.array([0.42, 0.26, 0.18, 0.14], dtype=np.float32)
                    rest = (rem * 0.78 * w_rest).tolist()
                    # Ensure top-1 strictly exceeds #2
                    rest = [min(p, t_prob * 0.92) for p in rest]
                    row_probs = [t_prob] + rest[: K - 1]
            elif depth < 0.28:
                # Early layers: lexical echo & diffuse syntactic guesses
                idx0 = int((seed + l * 5) % len(early_pool))
                cands = []
                for j in range(K):
                    cand = early_pool[(idx0 + j * 3) % len(early_pool)]
                    if cand == target_text:
                        cand = early_pool[(idx0 + j * 3 + 1) % len(early_pool)]
                    if cand not in cands:
                        cands.append(cand)
                while len(cands) < K:
                    cands.append(" the")
                row_toks = cands[:K]
                row_ids = [400 + (abs(hash(t)) % 9000) for t in row_toks]
                p0 = float(rng.uniform(0.05, 0.14))
                row_probs = [p0, p0 * 0.76, p0 * 0.58, p0 * 0.44, p0 * 0.34]
                t_prob = min(t_prob, row_probs[-1] * 0.4)
                t_rank = int(round(max(12, 850 * math.exp(-depth * 7.5) + rng.uniform(0, 40))))
            else:
                # Middle layers: semantic contenders compete while target climbs rapidly
                progress = (l - 0.28 * (L - 1)) / max(1.0, c_layer - 0.28 * (L - 1))
                progress = float(np.clip(progress, 0.0, 1.0))
                lead_tok = decoy_1 if progress < 0.65 else (runner_ups[0] if runner_ups else decoy_1)
                if lead_tok == target_text:
                    lead_tok = decoy_2
                p_lead = float(np.clip(0.16 + 0.16 * math.sin(progress * math.pi) + rng.uniform(-0.02, 0.02), 0.10, 0.40))
                t_prob = min(t_prob, p_lead * (0.35 + 0.58 * progress))

                row_toks = [lead_tok]
                row_ids = [600 + (abs(hash(lead_tok)) % 9000)]

                if progress > 0.38:
                    # Target breaks into Top-5 (climbing from #5 -> #2)
                    t_rank = max(2, int(round(5 - 3 * progress)))
                    others = [decoy_2, *(r for r in runner_ups if r not in (lead_tok, target_text)), " the", " of", ","]
                    for ot in others:
                        if ot not in row_toks and ot != target_text and len(row_toks) < K - 1:
                            row_toks.append(ot)
                            row_ids.append(700 + (abs(hash(ot)) % 9000))
                    insert_pos = min(len(row_toks), max(1, t_rank - 1))
                    row_toks.insert(insert_pos, target_text)
                    row_ids.insert(insert_pos, target_id)
                    row_toks = row_toks[:K]
                    row_ids = row_ids[:K]
                    # Build monotonic descending probabilities matching t_rank
                    row_probs = []
                    for pos in range(K):
                        if pos == 0:
                            row_probs.append(p_lead)
                        elif pos == insert_pos:
                            row_probs.append(t_prob)
                        else:
                            frac = 0.82 - 0.14 * pos
                            row_probs.append(max(0.015, p_lead * frac))
                    # Keep sorted descending while keeping target at insert_pos
                    order = np.argsort(-np.array(row_probs))
                    row_toks = [row_toks[i] for i in order]
                    row_ids = [row_ids[i] for i in order]
                    row_probs = [row_probs[i] for i in order]
                    t_rank = row_ids.index(target_id) + 1
                    t_prob = row_probs[t_rank - 1]
                else:
                    t_rank = max(6, int(round(45 * (1.0 - progress) + 6)))
                    others = [decoy_2, *runner_ups, " the", " of", ","]
                    for ot in others:
                        if ot not in row_toks and ot != target_text and len(row_toks) < K:
                            row_toks.append(ot)
                            row_ids.append(700 + (abs(hash(ot)) % 9000))
                    row_probs = [p_lead, p_lead * 0.72, p_lead * 0.52, p_lead * 0.38, p_lead * 0.27]

            # Normalized entropy & KL to final layer
            ent = float(np.clip(0.90 - 0.68 * (depth ** 1.25) - 0.18 * t_prob + rng.uniform(-0.02, 0.02), 0.08, 0.96))
            if l == L - 1:
                kl = 0.0
            else:
                kl = float(max(0.02, 7.8 * ((1.0 - depth) ** 1.65) + max(0.0, (final_p - t_prob) * 2.4)))

            topk_ids.append(row_ids[:K])
            topk_tokens.append(row_toks[:K])
            topk_probs.append([round(float(p), 4) for p in row_probs[:K]])
            target_probs.append(round(float(t_prob), 4))
            target_ranks.append(int(t_rank))
            entropies.append(round(ent, 4))
            kl_vals.append(round(kl, 3))

        # Recompute exact crystallize_layer from generated topk_ids
        exact_c_layer = L - 1
        for li in range(L - 1, -1, -1):
            if topk_ids[li][0] == target_id:
                exact_c_layer = li
            else:
                break

        return {
            "target_id": target_id,
            "target_text": target_text,
            "crystallize_layer": exact_c_layer,
            "has_final_norm": True,
            "topk_ids": topk_ids,
            "topk_tokens": topk_tokens,
            "topk_probs": topk_probs,
            "target_probs": target_probs,
            "target_ranks": target_ranks,
            "entropy": entropies,
            "kl_to_final": kl_vals,
        }

    def _synth_neurons(
        self,
        step: int,
        token_text: str,
        source: str,
        norm_mode: str,
        steering: SteeringSnapshot | None = None,
    ) -> tuple[np.ndarray, list[dict[str, float]], list[dict[str, Any]]]:
        n_dim = self.mlp_dim if source == "mlp" else self.hidden_dim
        seed = (abs(hash(token_text)) + step * 7919) & 0xFFFFFFFF
        rng = np.random.default_rng(seed)

        # Base sparse Gaussian field (realistic LLM sparsity: most neurons quiet, ~3% firing strongly)
        grid = rng.normal(0.0, 0.28, size=(self.n_layers, n_dim)).astype(np.float32)

        # Layer-propagating wave + scattered semantic circuits that live in coherent 2D cortical
        # neighborhoods (visible as glowing islands when Cortical Weights / Co-Act sorting is enabled)
        wave = np.sin(self._layer_phase + step * 0.45)[:, None]
        perm = self._sim_perm_mlp if source == "mlp" else self._sim_perm_res
        cols = SLAB_COLS
        rows = max(1, (n_dim + cols - 1) // cols)
        n_islands = 7
        tok_hash = abs(hash(token_text.strip().lower()))
        for c in range(n_islands):
            # Smoothly drifting cortical island centers on the 128 x rows slab
            angle = step * 0.24 + c * 1.17 + (tok_hash % 19) * 0.12
            center_r = int(((math.sin(angle * 0.7) * 0.36 + 0.5) * rows)) % rows
            center_c = int(((math.cos(angle * 0.9) * 0.38 + 0.5) * min(cols, n_dim))) % min(cols, n_dim)
            rad_r = max(2, min(8, rows // 6))
            rad_c = max(4, min(14, min(cols, n_dim) // 7))
            center_l = int((c * 4.3 + step * 1.15 + (tok_hash % 5)) % self.n_layers)
            sign = 1.0 if (c + (tok_hash & 1)) % 3 != 0 else -0.92

            r_vals = np.arange(max(0, center_r - rad_r), min(rows, center_r + rad_r + 1))
            c_vals = np.arange(max(0, center_c - rad_c), min(cols, center_c + rad_c + 1))
            if r_vals.size == 0 or c_vals.size == 0:
                continue
            dr = (r_vals[:, None] - center_r) / max(1.0, float(rad_r))
            dc = (c_vals[None, :] - center_c) / max(1.0, float(rad_c))
            patch = np.exp(-1.75 * (dr * dr + dc * dc)).astype(np.float32)
            slots = (r_vals[:, None] * cols + c_vals[None, :]).ravel()
            vals = patch.ravel()
            valid = slots < n_dim
            slots = slots[valid]
            vals = vals[valid]
            if slots.size == 0:
                continue

            amp = float(rng.uniform(2.1, 3.8))
            for dl in range(-3, 4):
                li = center_l + dl
                if 0 <= li < self.n_layers:
                    falloff = math.exp(-0.32 * dl * dl)
                    raw_idx = perm[li, slots]
                    grid[li, raw_idx] += sign * amp * falloff * vals

        # Sparse intense "feature spikes" (like monosemantic neurons firing sharply)
        n_spikes = max(40, n_dim // 80)
        spike_l = rng.integers(0, self.n_layers, size=n_spikes)
        spike_n = rng.integers(0, n_dim, size=n_spikes)
        spike_v = rng.choice([-1.0, 1.0], size=n_spikes, p=[0.28, 0.72]) * rng.uniform(2.2, 5.2, size=n_spikes)
        grid[spike_l, spike_n] += spike_v.astype(np.float32)

        # Add persistent "massive activation" columns in RAW mode (stripped in DELTA mode!)
        if norm_mode == "raw":
            out_cols = self._outlier_cols_mlp if source == "mlp" else self._outlier_cols_res
            grid[4:, out_cols] += 4.2 + 0.5 * wave[4:]
            grid += 0.35 * wave

        # Apply interactive steering brush interventions (with simulated causal downstream ripple)
        if steering is not None and not steering.is_empty:
            grid = apply_steering_numpy(grid, steering, source, propagate_ripple=True)

        # Map to uint8 centered at 128
        normed = np.tanh(grid / (2.6 if norm_mode == "delta" else 3.2))
        u8 = np.clip(np.round(normed * 127.0 + 128.0), 0, 255).astype(np.uint8)

        l2s = np.linalg.norm(grid, axis=1)
        mean_abs = np.mean(np.abs(grid), axis=1)
        peaks = np.max(np.abs(grid), axis=1)
        active_pct = np.mean(np.abs(grid) > 1.35, axis=1) * 100.0

        layer_stats = [
            {
                "layer": i,
                "l2": round(float(l2s[i]), 3),
                "mean_abs": round(float(mean_abs[i]), 4),
                "peak": round(float(peaks[i]), 3),
                "active_pct": round(float(active_pct[i]), 2),
            }
            for i in range(self.n_layers)
        ]

        flat = np.abs(grid).ravel()
        top_k = 12
        top_idx = np.argpartition(flat, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(flat[top_idx])[::-1]]
        top_neurons = []
        for fi in top_idx:
            li = int(fi // n_dim)
            ni = int(fi % n_dim)
            val = float(grid[li, ni])
            top_neurons.append(
                {
                    "layer": li,
                    "neuron": ni,
                    "raw": round(val * 1.4, 3),
                    "z": round(val, 2),
                }
            )

        return u8, layer_stats, top_neurons

    def _synth_attention(self, tokens: list[str], step: int) -> np.ndarray:
        seq_len = len(tokens)
        attn = np.zeros((self.n_layers, self.n_heads, seq_len), dtype=np.float32)
        cur_tok = tokens[-1].strip().lower()
        rng = np.random.default_rng((step + 1) * 1337 + seq_len)

        # Find lexical / semantic anchor positions in earlier tokens
        anchors = []
        for idx, tok in enumerate(tokens[:-1]):
            clean = tok.strip().lower()
            if len(clean) >= 3 and (clean == cur_tok or clean[:3] == cur_tok[:3]):
                anchors.append(idx)
        # Also pick 2–3 salient content words from the prompt
        prompt_anchors = [
            i for i, t in enumerate(tokens[: min(seq_len - 1, 24)])
            if len(t.strip()) >= 4 and not t.startswith("<|")
        ]

        for l in range(self.n_layers):
            depth = l / max(1, self.n_layers - 1)
            for h in range(self.n_heads):
                logits = rng.normal(-2.6, 0.55, size=seq_len).astype(np.float32)

                # Attention sink on token 0 (realistic transformer behavior!)
                sink_strength = 2.6 + (1.2 if h % 5 == 0 else 0.0)
                logits[0] += sink_strength

                if h % 4 == 0:
                    # Previous-token / local syntax head
                    if seq_len >= 2:
                        logits[seq_len - 2] += 3.6 - 0.8 * depth
                    if seq_len >= 3:
                        logits[seq_len - 3] += 1.6
                elif h % 4 == 1:
                    # Induction / matching entity head (strongest in middle layers)
                    boost = 2.2 + 2.4 * math.exp(-((depth - 0.55) / 0.28) ** 2)
                    for a in anchors[-3:]:
                        logits[a] += boost
                    if prompt_anchors:
                        pick = prompt_anchors[(h + step) % len(prompt_anchors)]
                        logits[pick] += boost * 0.85
                elif h % 4 == 2:
                    # Prompt-anchor / global topic head
                    if prompt_anchors:
                        for k in range(min(3, len(prompt_anchors))):
                            p = prompt_anchors[(h * 3 + k + l) % len(prompt_anchors)]
                            logits[p] += 2.2 + 0.8 * depth
                else:
                    # Recency + self-attention head
                    pos = np.arange(seq_len, dtype=np.float32)
                    logits += -0.18 * (seq_len - 1 - pos) + 2.0

                logits -= np.max(logits)
                probs = np.exp(logits)
                probs /= np.sum(probs)
                attn[l, h, :] = probs

        return np.clip(np.round(attn * 255.0), 0, 255).astype(np.uint8)

    async def stream_generate(
        self,
        cfg: GenerationConfig,
        controls: LiveControls,
    ) -> AsyncIterator[dict[str, Any] | ActivationFrame]:
        prompt_tokens = _simple_tokenize(cfg.prompt)
        script = self._pick_script(cfg.prompt)[: cfg.max_new_tokens]
        tokens = list(prompt_tokens)

        yield {
            "type": "session_start",
            "prompt": cfg.prompt,
            "prompt_tokens": prompt_tokens,
            "prompt_len": len(prompt_tokens),
            "token0_is_special": True,
            "token0_is_bos": False,
            "model": self.info(),
        }

        # Prefill frame
        t0 = time.perf_counter()
        eff_src = "mlp" if controls.source == "mlp" else "residual"
        norm_mode = "raw" if controls.norm_mode == "raw" else "delta"
        want_lens = controls.logit_lens
        steer_snap = controls.steering.snapshot()
        u8, stats, top_n = self._synth_neurons(0, tokens[-1], eff_src, norm_mode, steering=steer_snap)
        attn_u8 = self._synth_attention(tokens, 0)
        first_tok = script[0] if script else "."
        first_id = 1001 if script else 151645
        prefill_top_logits = [
            {"id": first_id, "text": first_tok, "prob": 0.64},
            {"id": 50001, "text": " The", "prob": 0.16},
            {"id": 50002, "text": " In", "prob": 0.09},
            {"id": 50003, "text": " To", "prob": 0.06},
            {"id": 50004, "text": " Here", "prob": 0.05},
        ]
        prefill_lens = (
            self._synth_logit_lens(0, tokens[-1], prefill_top_logits)
            if want_lens
            else None
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        prefill_meta: dict[str, Any] = {
            "type": "frame",
            "step": 0,
            "token_index": len(tokens) - 1,
            "token_id": 151645,
            "token_text": tokens[-1],
            "is_prompt": True,
            "seq_len": len(tokens),
            "attn_offset": 0,
            "step_ms": round(dt_ms, 2),
            "tok_per_sec": round(1000.0 / max(dt_ms, 0.5), 1),
            "source": eff_src,
            "neuron_source": eff_src,
            "norm_mode": norm_mode,
            "layer_stats": stats,
            "top_neurons": top_n,
            "top_logits": prefill_top_logits,
            "sampled_token": {
                "id": first_id,
                "text": first_tok,
                "prob": prefill_top_logits[0]["prob"],
                "sample_prob": prefill_top_logits[0]["prob"],
                "rank": 1,
            },
        }
        if prefill_lens is not None:
            prefill_meta["logit_lens"] = prefill_lens
        if self._demo_sae is not None:
            self._demo_sae.reset_session()
            prefill_meta["sae"] = self._demo_sae.analyze_demo_token(
                tokens[-1],
                0,
                self._rng,
                steering_entries=controls.sae_steering.snapshot(),
                steering_summary=controls.sae_steering.summary(),
            )
        if not steer_snap.is_empty:
            prefill_meta["steering"] = steer_snap.summary()
        yield ActivationFrame(
            meta=prefill_meta,
            neurons_u8=u8,
            attention_u8=attn_u8,
        )

        default_tps = 10.0  # Nice watchable default cadence in demo mode
        for step, tok in enumerate(script, start=1):
            if controls.stop_requested:
                break
            while controls.paused and not controls.step_once and not controls.stop_requested:
                await asyncio.sleep(0.03)
            if controls.stop_requested:
                break
            if controls.step_once:
                controls.step_once = False

            t0 = time.perf_counter()
            tokens.append(tok)
            eff_src = "mlp" if controls.source == "mlp" else "residual"
            norm_mode = "raw" if controls.norm_mode == "raw" else "delta"
            want_lens = controls.logit_lens
            steer_snap = controls.steering.snapshot()
            u8, stats, top_n = self._synth_neurons(step, tok, eff_src, norm_mode, steering=steer_snap)
            attn_u8 = self._synth_attention(tokens, step)
            next_preview = script[step] if step < len(script) else "<|im_end|>"
            next_id = (1000 + step + 1) if step < len(script) else 151645
            step_top_logits = [
                {"id": next_id, "text": next_preview, "prob": 0.58},
                {"id": 50001, "text": " the", "prob": 0.14},
                {"id": 50002, "text": " of", "prob": 0.11},
                {"id": 50003, "text": ",", "prob": 0.09},
                {"id": 50004, "text": " in", "prob": 0.08},
            ]
            step_lens = (
                self._synth_logit_lens(step, tok, step_top_logits)
                if want_lens
                else None
            )
            compute_ms = (time.perf_counter() - t0) * 1000.0

            target_tps = controls.max_tps if controls.max_tps > 0 else default_tps
            target_dt = 1.0 / target_tps
            remaining = target_dt - (time.perf_counter() - t0)
            if remaining > 0.002:
                await asyncio.sleep(remaining)

            total_ms = (time.perf_counter() - t0) * 1000.0
            step_meta: dict[str, Any] = {
                "type": "frame",
                "step": step,
                "token_index": len(tokens) - 1,
                "token_id": 1000 + step,
                "token_text": tok,
                "is_prompt": False,
                "seq_len": len(tokens),
                "attn_offset": 0,
                "step_ms": round(compute_ms, 2),
                "tok_per_sec": round(1000.0 / max(total_ms, 0.5), 1),
                "source": eff_src,
                "neuron_source": eff_src,
                "norm_mode": norm_mode,
                "layer_stats": stats,
                "top_neurons": top_n,
                "top_logits": step_top_logits,
                "sampled_token": {
                    "id": next_id,
                    "text": next_preview,
                    "prob": step_top_logits[0]["prob"],
                    "sample_prob": step_top_logits[0]["prob"],
                    "rank": 1,
                },
            }
            if step_lens is not None:
                step_meta["logit_lens"] = step_lens
            if self._demo_sae is not None:
                step_meta["sae"] = self._demo_sae.analyze_demo_token(
                    tok,
                    step,
                    self._rng,
                    steering_entries=controls.sae_steering.snapshot(),
                    steering_summary=controls.sae_steering.summary(),
                )
            if not steer_snap.is_empty:
                step_meta["steering"] = steer_snap.summary()
            yield ActivationFrame(
                meta=step_meta,
                neurons_u8=u8,
                attention_u8=attn_u8,
            )

        yield {"type": "session_end", "total_tokens": len(tokens)}


# ---------------------------------------------------------------------------
# Realistic Qwen3-30B-A3B MoE Demo Engine (48L x 128E Top-8 x 32Q/4KV heads)
# ---------------------------------------------------------------------------

_DEMO_MOE_SCRIPTS: list[tuple[str, list[tuple[str, str]]]] = [
    (
        "think_code",
        [
            ("<think>", "think"), ("\n", "think"),
            ("Let", "think"), ("'s", "think"), (" decompose", "think"), (" sparse", "think"),
            (" Top", "think"), ("-8", "math"), (" routing", "think"), (" across", "think"),
            (" 48", "math"), (" layers", "think"), (" and", "syntax"), (" 128", "math"),
            (" experts", "think"), (".", "punct"),
            (" Router", "think"), (" entropy", "think"), (" H", "math"), (" =", "math"),
            (" -", "math"), ("Σ", "math"), (" p_i", "math"), (" log", "math"), ("(", "math"),
            ("p_i", "math"), (")", "math"), (" /", "math"), (" log", "math"), ("(", "math"),
            ("128", "math"), (")", "math"), (" tracks", "think"), (" specialization", "think"),
            (" while", "syntax"), (" Jaccard", "think"), (" drift", "think"), (" captures", "think"),
            (" regime", "think"), (" switches", "think"), (".", "punct"),
            ("\n", "think"), ("</think>", "think"), ("\n\n", "punct"),
            ("In", "syntax"), (" **", "punct"), ("Qwen3", "prose"), ("-30B", "math"),
            ("-A3B", "math"), ("**", "punct"), (",", "punct"), (" each", "syntax"),
            (" token", "prose"), (" activates", "prose"), (" only", "syntax"), (" 8", "math"),
            (" of", "syntax"), (" 128", "math"), (" routed", "prose"), (" experts", "prose"),
            (" per", "syntax"), (" layer", "prose"), (":", "punct"), ("\n\n", "punct"),
            ("```", "code"), ("python", "code"), ("\n", "code"),
            ("def", "code"), (" route_topk", "code"), ("(", "code"), ("logits", "code"),
            (":", "code"), (" Tensor", "code"), (",", "code"), (" k", "code"), ("=", "code"),
            ("8", "math"), ("):", "code"), ("\n", "code"),
            ("    ", "code"), ("probs", "code"), (" =", "code"), (" softmax", "code"),
            ("(", "code"), ("logits", "code"), (",", "code"), (" dim", "code"), ("=", "code"),
            ("-1", "math"), (")", "code"), ("\n", "code"),
            ("    ", "code"), ("w", "code"), (",", "code"), (" idx", "code"), (" =", "code"),
            (" probs", "code"), (".", "code"), ("topk", "code"), ("(", "code"), ("k", "code"),
            (")", "code"), ("\n", "code"),
            ("    ", "code"), ("return", "code"), (" w", "code"), (" /", "math"),
            (" w", "code"), (".", "code"), ("sum", "code"), ("(", "code"), ("-1", "math"),
            (",", "code"), (" keepdim", "code"), ("=", "code"), ("True", "code"), (")", "code"),
            (",", "code"), (" idx", "code"), ("\n", "code"),
            ("```", "code"), ("\n\n", "punct"),
            ("Watch", "prose"), (" the", "syntax"), (" active", "prose"), (" expert", "prose"),
            (" clusters", "prose"), (" shift", "prose"), (" cleanly", "prose"), (" between", "syntax"),
            (" reasoning", "think"), (",", "punct"), (" math", "math"), (",", "punct"),
            (" Python", "code"), (" syntax", "code"), (",", "punct"), (" and", "syntax"),
            (" natural", "prose"), (" prose", "prose"), (".", "punct"),
        ],
    ),
    (
        "math_proof",
        [
            ("<think>", "think"), ("\n", "think"),
            ("We", "think"), (" need", "think"), (" active", "think"), (" FLOPs", "math"),
            (" ratio", "think"), (" for", "syntax"), (" k", "math"), ("=", "math"),
            ("8", "math"), (",", "punct"), (" E", "math"), ("=", "math"), ("128", "math"),
            (",", "punct"), (" d", "math"), ("=", "math"), ("2048", "math"), (".", "punct"),
            (" Per", "think"), (" expert", "think"), (" width", "think"), (" m", "math"),
            (" =", "math"), (" 768", "math"), (",", "punct"), (" so", "syntax"),
            (" active", "think"), (" MLP", "math"), (" width", "think"), (" =", "math"),
            (" 8", "math"), (" ×", "math"), (" 768", "math"), (" =", "math"),
            (" 6144", "math"), (".", "punct"),
            ("\n", "think"), ("</think>", "think"), ("\n\n", "punct"),
            ("Each", "prose"), (" layer", "prose"), (" executes", "prose"), (" only", "syntax"),
            (" 6.25%", "math"), (" of", "syntax"), (" its", "syntax"), (" expert", "prose"),
            (" weights", "prose"), (" (", "punct"), ("3.3B", "math"), (" active", "prose"),
            (" of", "syntax"), (" 30.5B", "math"), (" total", "prose"), (")", "punct"),
            (",", "punct"), (" letting", "prose"), (" specialist", "prose"), (" math", "math"),
            (" and", "syntax"), (" reasoning", "think"), (" experts", "prose"),
            (" crystallize", "prose"), (" deep", "prose"), (" in", "syntax"),
            (" layers", "prose"), (" L18", "math"), ("–", "punct"), ("L42", "math"), (".", "punct"),
        ],
    ),
    (
        "prose_story",
        [
            ("Imagine", "prose"), (" forty", "prose"), ("-eight", "math"), (" luminous", "prose"),
            (" switchboards", "prose"), (" suspended", "prose"), (" in", "syntax"), (" dark", "prose"),
            (" obsidian", "prose"), (".", "punct"), (" Each", "syntax"), (" incoming", "prose"),
            (" word", "prose"), (" chooses", "prose"), (" just", "syntax"), (" eight", "math"),
            (" specialist", "prose"), (" chambers", "prose"), (" out", "syntax"), (" of", "syntax"),
            (" one", "prose"), (" hundred", "prose"), (" twenty", "prose"), ("-eight", "math"),
            (",", "punct"), (" lighting", "prose"), (" a", "syntax"), (" shimmering", "prose"),
            (" specialist", "prose"), (" ensemble", "prose"), (" from", "syntax"), (" early", "prose"),
            (" grammar", "prose"), (" vaults", "prose"), (" up", "syntax"), (" through", "syntax"),
            (" logic", "think"), (",", "punct"), (" code", "code"), (",", "punct"),
            (" and", "syntax"), (" metaphor", "prose"), (" galleries", "prose"), (".", "punct"),
        ],
    ),
]


class DemoMoEInferenceEngine(DemoInferenceEngine):
    """Zero-download Qwen/Qwen3-30B-A3B simulator (48L x 128E Top-8 x 32Q/4KV heads)."""

    REGIME_BANDS: dict[str, tuple[int, int]] = {
        "syntax": (0, 20),
        "think": (20, 44),
        "code": (44, 68),
        "math": (68, 92),
        "prose": (92, 114),
        "punct": (114, 128),
    }

    def __init__(
        self,
        n_layers: int = 48,
        n_experts: int = 128,
        top_k: int = 8,
        hidden_dim: int = 2048,
        n_heads: int = 32,
        n_kv_heads: int = 4,
    ) -> None:
        super().__init__(
            n_layers=n_layers,
            mlp_dim=hidden_dim,
            hidden_dim=hidden_dim,
            n_heads=n_heads,
        )
        self.model_id = "Qwen/Qwen3-30B-A3B (Simulated MoE)"
        self.n_experts = n_experts
        self.moe_top_k = top_k
        self.n_kv_heads = n_kv_heads
        self.moe_layers = list(range(n_layers))

        # Precompute structured per-regime expert affinity tables [L, E] across network depth
        rng = np.random.default_rng(3030)
        self._regime_affinities: dict[str, np.ndarray] = {}
        for regime, (lo_raw, hi_raw) in self.REGIME_BANDS.items():
            lo = int(lo_raw * n_experts / 128)
            hi = max(lo + top_k, int(hi_raw * n_experts / 128))
            hi = min(n_experts, hi)
            table = np.zeros((n_layers, n_experts), dtype=np.float32)

            # Build per-regime specialist clusters across layers L=0..L-1
            n_clusters = max(3, min(6, top_k))
            for c_idx in range(n_clusters):
                cur_e = int(rng.integers(lo, hi))
                for l in range(n_layers):
                    table[l, cur_e] += 3.4 - 0.25 * c_idx
                    # Neighbor specialists inside the band
                    nbr = lo + ((cur_e - lo + 1) % max(1, hi - lo))
                    table[l, nbr] += 1.5
                    # Vary active expert indices per layer inside the regime's specialist band
                    step_delta = int(rng.choice([-2, -1, 0, 0, 1, 2]))
                    cur_e = lo + ((cur_e - lo + step_delta) % max(1, hi - lo))

            # Add slight general-purpose shared anchor experts in early & late layers
            for l in range(n_layers):
                anchor_e = (l * 7 + (hash(regime) & 0x1F)) % n_experts
                table[l, anchor_e] += 1.4

            self._regime_affinities[regime] = table

    def info(self) -> dict[str, Any]:
        sae_meta = self.sae_info()
        return {
            "mode": "demo-moe",
            "model_id": self.model_id,
            "device": "simulated-qwen3-30b-a3b",
            "dtype": "uint8-stream",
            "n_layers": self.n_layers,
            "mlp_dim": self.mlp_dim,
            "hidden_dim": self.hidden_dim,
            "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads,
            "total_mlp_neurons": self.n_layers * self.mlp_dim,
            "has_chat_template": True,
            "is_moe": True,
            "n_experts": self.n_experts,
            "moe_top_k": self.moe_top_k,
            "has_shared_expert": False,
            "moe_layers": self.moe_layers,
            "has_logit_lens": True,
            "has_final_norm": True,
            "has_topology": True,
            "has_steering": True,
            "has_sae": sae_meta is not None,
            "sae": sae_meta,
        }

    def _pick_moe_script(self, prompt: str) -> list[tuple[str, str]]:
        low = prompt.lower()
        if any(k in low for k in ("math", "flop", "equation", "proof", "calculate", "ratio")):
            return _DEMO_MOE_SCRIPTS[1][1]
        if any(k in low for k in ("poem", "metaphor", "story", "orchestra", "creative", "prose")):
            return _DEMO_MOE_SCRIPTS[2][1]
        return _DEMO_MOE_SCRIPTS[0][1]

    def _synth_moe_routing(
        self,
        step: int,
        token_text: str,
        regime: str,
        prev_mask: np.ndarray | None,
        counts: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, Any], np.ndarray]:
        L = self.n_layers
        E = self.n_experts
        K = self.moe_top_k

        seed = (abs(hash(token_text)) + step * 104729) & 0xFFFFFFFF
        rng = np.random.default_rng(seed)

        # Base router logits: regime specialization + token-specific fingerprint + noise
        logits = rng.normal(-1.8, 0.55, size=(L, E)).astype(np.float32)
        logits += self._regime_affinities.get(regime, self._regime_affinities["prose"])

        # Token-specific specialist experts (stable for identical tokens across the prompt!)
        tok_rng = np.random.default_rng(abs(hash(token_text.strip().lower())) & 0xFFFFFFFF)
        tok_experts = tok_rng.integers(0, E, size=(L, 3))
        row_idx = np.arange(L)[:, None]
        logits[row_idx, tok_experts] += 2.35

        # Layer-depth sharpness modulation: middle layers are sharper (lower entropy), early/late slightly broader
        depth = np.linspace(0.0, 1.0, L, dtype=np.float32)
        temp = (1.18 - 0.36 * np.sin(depth * math.pi))[:, None]
        scaled = logits / temp
        scaled -= np.max(scaled, axis=-1, keepdims=True)
        exps = np.exp(scaled)
        probs = exps / np.sum(exps, axis=-1, keepdims=True)

        router_u8 = np.clip(np.round(probs * 255.0), 0, 255).astype(np.uint8)

        # Top-K extraction & renormalization (matching Qwen3MoeTopKRouter norm_topk_prob=True)
        part_idx = np.argpartition(probs, -K, axis=-1)[:, -K:]
        part_w = np.take_along_axis(probs, part_idx, axis=-1)
        order = np.argsort(-part_w, axis=-1)
        topk_idx = np.take_along_axis(part_idx, order, axis=-1)
        topk_w = np.take_along_axis(part_w, order, axis=-1)
        topk_w = topk_w / np.maximum(topk_w.sum(axis=-1, keepdims=True), 1e-9)

        # Normalized per-layer entropy H_l in [0, 1]
        max_ent = math.log(max(2, E))
        ent = -np.sum(probs * np.log(np.maximum(probs, 1e-9)), axis=-1) / max_ent
        ent = np.clip(ent, 0.0, 1.0)

        # Binary active mask & Jaccard turnover
        cur_mask = np.zeros((L, E), dtype=bool)
        cur_mask[row_idx, topk_idx] = True
        if prev_mask is None:
            turnover = np.zeros(L, dtype=np.float32)
        else:
            inter = np.sum(cur_mask & prev_mask, axis=-1).astype(np.float32)
            union = np.maximum(np.sum(cur_mask | prev_mask, axis=-1).astype(np.float32), 1.0)
            turnover = 1.0 - inter / union

        counts += cur_mask.astype(np.int32)
        total_steps = step + 1

        flat_c = counts.ravel()
        hot_k = min(16, flat_c.size)
        hot_idx = np.argpartition(flat_c, -hot_k)[-hot_k:]
        hot_idx = hot_idx[np.argsort(-flat_c[hot_idx])]
        hot_experts = []
        for fi in hot_idx:
            cnt = int(flat_c[fi])
            if cnt <= 0:
                continue
            hot_experts.append(
                {
                    "layer": int(fi // E),
                    "expert": int(fi % E),
                    "count": cnt,
                    "pct": round(100.0 * cnt / max(1, total_steps), 1),
                }
            )

        moe_meta: dict[str, Any] = {
            "n_experts": E,
            "top_k": K,
            "topk_indices": [[int(e) for e in row] for row in topk_idx.tolist()],
            "topk_weights": [[round(float(w), 4) for w in row] for row in topk_w.tolist()],
            "layer_entropy": [round(float(x), 4) for x in ent.tolist()],
            "layer_turnover": [round(float(x), 4) for x in turnover.tolist()],
            "mean_entropy": round(float(np.mean(ent)), 4),
            "mean_turnover": round(float(np.mean(turnover)), 4),
            "hot_experts": hot_experts,
            "session_tokens": total_steps,
            "has_shared_expert": False,
            "moe_layers": self.moe_layers,
            "scoring_func": "softmax",
            "routed_scaling_factor": 1.0,
            "regime": regime,
        }
        return router_u8, moe_meta, cur_mask

    async def stream_generate(
        self,
        cfg: GenerationConfig,
        controls: LiveControls,
    ) -> AsyncIterator[dict[str, Any] | ActivationFrame]:
        prompt_tokens = _simple_tokenize(cfg.prompt)
        script = self._pick_moe_script(cfg.prompt)[: cfg.max_new_tokens]
        tokens = list(prompt_tokens)

        yield {
            "type": "session_start",
            "prompt": cfg.prompt,
            "prompt_tokens": prompt_tokens,
            "prompt_len": len(prompt_tokens),
            "token0_is_special": True,
            "token0_is_bos": False,
            "model": self.info(),
        }

        counts = np.zeros((self.n_layers, self.n_experts), dtype=np.int32)
        prev_mask: np.ndarray | None = None

        # Prefill frame
        t0 = time.perf_counter()
        eff_src = "mlp" if controls.source == "mlp" else "residual"
        norm_mode = "raw" if controls.norm_mode == "raw" else "delta"
        want_lens = controls.logit_lens
        steer_snap = controls.steering.snapshot()
        u8, stats, top_n = self._synth_neurons(0, tokens[-1], eff_src, norm_mode, steering=steer_snap)
        attn_u8 = self._synth_attention(tokens, 0)
        router_u8, moe_meta, prev_mask = self._synth_moe_routing(0, tokens[-1], "syntax", prev_mask, counts)
        first_tok = script[0][0] if script else "."
        first_regime = script[0][1] if script else "prose"
        first_id = 2001 if script else 151645
        prefill_top_logits = [
            {"id": first_id, "text": first_tok, "prob": 0.71},
            {"id": 50001, "text": " Let", "prob": 0.12},
            {"id": 50002, "text": " In", "prob": 0.08},
            {"id": 50003, "text": " Here", "prob": 0.05},
            {"id": 50004, "text": " To", "prob": 0.04},
        ]
        prefill_lens = (
            self._synth_logit_lens(0, tokens[-1], prefill_top_logits, regime=first_regime)
            if want_lens
            else None
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        prefill_meta: dict[str, Any] = {
            "type": "frame",
            "step": 0,
            "token_index": len(tokens) - 1,
            "token_id": 151645,
            "token_text": tokens[-1],
            "is_prompt": True,
            "seq_len": len(tokens),
            "attn_offset": 0,
            "step_ms": round(dt_ms, 2),
            "tok_per_sec": round(1000.0 / max(dt_ms, 0.5), 1),
            "source": eff_src,
            "neuron_source": eff_src,
            "norm_mode": norm_mode,
            "layer_stats": stats,
            "top_neurons": top_n,
            "moe": moe_meta,
            "top_logits": prefill_top_logits,
            "sampled_token": {
                "id": first_id,
                "text": first_tok,
                "prob": prefill_top_logits[0]["prob"],
                "sample_prob": prefill_top_logits[0]["prob"],
                "rank": 1,
            },
        }
        if prefill_lens is not None:
            prefill_meta["logit_lens"] = prefill_lens
        if self._demo_sae is not None:
            self._demo_sae.reset_session()
            prefill_meta["sae"] = self._demo_sae.analyze_demo_token(
                tokens[-1],
                0,
                self._rng,
                steering_entries=controls.sae_steering.snapshot(),
                steering_summary=controls.sae_steering.summary(),
            )
        if not steer_snap.is_empty:
            prefill_meta["steering"] = steer_snap.summary()

        yield ActivationFrame(
            meta=prefill_meta,
            neurons_u8=u8,
            attention_u8=attn_u8,
            router_u8=router_u8,
        )

        default_tps = 10.0
        for step, (tok, regime) in enumerate(script, start=1):
            if controls.stop_requested:
                break
            while controls.paused and not controls.step_once and not controls.stop_requested:
                await asyncio.sleep(0.03)
            if controls.stop_requested:
                break
            if controls.step_once:
                controls.step_once = False

            t0 = time.perf_counter()
            tokens.append(tok)
            eff_src = "mlp" if controls.source == "mlp" else "residual"
            norm_mode = "raw" if controls.norm_mode == "raw" else "delta"
            want_lens = controls.logit_lens
            steer_snap = controls.steering.snapshot()
            u8, stats, top_n = self._synth_neurons(step, tok, eff_src, norm_mode, steering=steer_snap)
            attn_u8 = self._synth_attention(tokens, step)
            router_u8, moe_meta, prev_mask = self._synth_moe_routing(step, tok, regime, prev_mask, counts)
            next_preview = script[step][0] if step < len(script) else "<|im_end|>"
            next_regime = script[step][1] if step < len(script) else regime
            next_id = (2000 + step + 1) if step < len(script) else 151645
            step_top_logits = [
                {"id": next_id, "text": next_preview, "prob": 0.62},
                {"id": 50001, "text": " the", "prob": 0.13},
                {"id": 50002, "text": " of", "prob": 0.10},
                {"id": 50003, "text": ",", "prob": 0.08},
                {"id": 50004, "text": " in", "prob": 0.07},
            ]
            step_lens = (
                self._synth_logit_lens(step, tok, step_top_logits, regime=next_regime)
                if want_lens
                else None
            )
            compute_ms = (time.perf_counter() - t0) * 1000.0

            target_tps = controls.max_tps if controls.max_tps > 0 else default_tps
            target_dt = 1.0 / target_tps
            remaining = target_dt - (time.perf_counter() - t0)
            if remaining > 0.002:
                await asyncio.sleep(remaining)

            total_ms = (time.perf_counter() - t0) * 1000.0
            step_meta: dict[str, Any] = {
                "type": "frame",
                "step": step,
                "token_index": len(tokens) - 1,
                "token_id": 2000 + step,
                "token_text": tok,
                "is_prompt": False,
                "seq_len": len(tokens),
                "attn_offset": 0,
                "step_ms": round(compute_ms, 2),
                "tok_per_sec": round(1000.0 / max(total_ms, 0.5), 1),
                "source": eff_src,
                "neuron_source": eff_src,
                "norm_mode": norm_mode,
                "layer_stats": stats,
                "top_neurons": top_n,
                "moe": moe_meta,
                "top_logits": step_top_logits,
                "sampled_token": {
                    "id": next_id,
                    "text": next_preview,
                    "prob": step_top_logits[0]["prob"],
                    "sample_prob": step_top_logits[0]["prob"],
                    "rank": 1,
                },
            }
            if step_lens is not None:
                step_meta["logit_lens"] = step_lens
            if self._demo_sae is not None:
                step_meta["sae"] = self._demo_sae.analyze_demo_token(
                    tok,
                    step,
                    self._rng,
                    steering_entries=controls.sae_steering.snapshot(),
                    steering_summary=controls.sae_steering.summary(),
                )
            if not steer_snap.is_empty:
                step_meta["steering"] = steer_snap.summary()

            yield ActivationFrame(
                meta=step_meta,
                neurons_u8=u8,
                attention_u8=attn_u8,
                router_u8=router_u8,
            )

        yield {"type": "session_end", "total_tokens": len(tokens)}


# ---------------------------------------------------------------------------
# Realistic Inkling-2-Mini Looped MoE Demo Engine (24L x 3P = 48V x 128E Top-8)
# ---------------------------------------------------------------------------

_DEMO_LOOP_SCRIPTS: list[tuple[str, list[tuple[str, str]]]] = [
    (
        "loop_reasoning",
        [
            ("In", "syntax"), (" **", "punct"), ("Inkling", "prose"), (" 2", "math"),
            (" Mini", "prose"), ("**", "punct"), (",", "punct"), (" 24", "math"),
            (" physical", "prose"), (" layers", "prose"), (" unroll", "think"), (" into", "syntax"),
            (" 48", "math"), (" logical", "prose"), (" visits", "prose"), (":", "punct"),
            (" L00", "math"), ("–", "punct"), ("L05", "math"), (" build", "prose"),
            (" the", "syntax"), (" pre", "think"), ("-loop", "think"), (" state", "prose"),
            (",", "punct"), (" then", "syntax"), (" core", "think"), (" layers", "prose"),
            (" L06", "math"), ("–", "punct"), ("L17", "math"), (" iterate", "think"),
            (" three", "math"), (" passes", "think"), (" via", "syntax"), (" cross", "think"),
            ("-loop", "think"), (" message", "think"), (" gates", "think"), (".", "punct"),
            ("\n\n", "punct"), ("Pass", "think"), (" 1", "math"), (" drafts", "prose"),
            (" broad", "prose"), (" candidates", "prose"), (";", "punct"), (" Pass", "think"),
            (" 2", "math"), (" opens", "prose"), (" forget", "think"), ("/", "punct"),
            ("message", "think"), (" gates", "think"), (" and", "syntax"), (" re", "think"),
            ("-routes", "think"), (" ~40%", "math"), (" of", "syntax"), (" Top", "prose"),
            ("-8", "math"), (" experts", "prose"), (";", "punct"), (" Pass", "think"),
            (" 3", "math"), (" converges", "think"), (" toward", "syntax"), (" a", "syntax"),
            (" sharp", "prose"), (" fixed", "think"), (" point", "think"), (" before", "syntax"),
            (" Coda", "think"), (" L18", "math"), ("–", "punct"), ("L23", "math"),
            (" projects", "prose"), (" through", "syntax"), (" `", "code"), ("final_input", "code"),
            ("`", "code"), (".", "punct"),
        ],
    ),
    (
        "loop_code",
        [
            ("```", "code"), ("python", "code"), ("\n", "code"),
            ("def", "code"), (" message_gate", "code"), ("(", "code"), ("h", "code"),
            (",", "code"), (" m", "code"), (",", "code"), (" f_g", "code"),
            (",", "code"), (" m_g", "code"), ("):", "code"), ("\n", "code"),
            ("    ", "code"), ("return", "code"), (" (", "code"), ("1", "math"),
            (" -", "math"), (" f_g", "code"), (")", "code"), (" *", "math"),
            (" h", "code"), (" +", "math"), (" m_g", "code"), (" *", "math"),
            (" m", "code"), ("\n", "code"),
            ("```", "code"), ("\n\n", "punct"),
            ("Each", "syntax"), (" loop", "think"), (" pass", "think"), (" restarts", "prose"),
            (" from", "syntax"), (" `", "code"), ("pre_loop", "code"), ("`", "code"),
            (" while", "syntax"), (" injecting", "think"), (" Attention", "prose"),
            (" Residual", "prose"), (" messages", "think"), (" from", "syntax"),
            (" the", "syntax"), (" prior", "prose"), (" pass", "think"), (".", "punct"),
        ],
    ),
]


class DemoLoopMoEInferenceEngine(DemoMoEInferenceEngine):
    """Zero-download Inkling-2-Mini Looped MoE simulator (24L x 3P = 48V x 128E Top-8)."""

    def __init__(
        self,
        n_physical_layers: int = 24,
        loop_start: int = 6,
        loop_end: int = 18,
        loop_num_passes: int = 3,
        block_size: int = 6,
        n_experts: int = 128,
        top_k: int = 8,
        hidden_dim: int = 2304,
        n_heads: int = 24,
        n_kv_heads: int = 8,
    ) -> None:
        from neural_scope.hooks import build_loop_schedule

        self.n_physical_layers = n_physical_layers
        self.loop_start = loop_start
        self.loop_end = loop_end
        self.block_size = block_size
        self.loop_schedule = build_loop_schedule(
            n_physical_layers,
            loop_start=loop_start,
            loop_end=loop_end,
            loop_num_passes=loop_num_passes,
            block_size=block_size,
            can_change_passes=True,
        )
        super().__init__(
            n_layers=self.loop_schedule.n_layers,
            n_experts=n_experts,
            top_k=top_k,
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
        )
        self.model_id = "Inkling-2-Mini (Demo)"
        self.is_looped = True
        self.has_block_attn_res = True
        self.has_message_gates = True

    def set_loop_passes(self, num_passes: int) -> dict[str, Any]:
        """Dynamically change simulated loop passes (1..4) and rebuild visit schedule."""
        from neural_scope.hooks import build_loop_schedule

        clamped = max(1, min(6, int(num_passes)))
        self.loop_schedule = build_loop_schedule(
            self.n_physical_layers,
            loop_start=self.loop_start,
            loop_end=self.loop_end,
            loop_num_passes=clamped,
            block_size=self.block_size,
            can_change_passes=True,
        )
        self.n_layers = self.loop_schedule.n_layers
        self.moe_layers = list(range(self.n_layers))
        self._rebuild_demo_tables()
        return self.info()

    def _rebuild_demo_tables(self) -> None:
        """Resize cached demo neuron & regime tables when loop_passes changes."""
        rng = np.random.default_rng(3030)
        self._regime_affinities = {}
        L = self.n_layers
        E = self.n_experts
        K = self.moe_top_k
        for regime, (lo_raw, hi_raw) in self.REGIME_BANDS.items():
            lo = int(lo_raw * E / 128)
            hi = min(E, max(lo + K, int(hi_raw * E / 128)))
            table = np.zeros((L, E), dtype=np.float32)
            n_clusters = max(3, min(6, K))
            for c_idx in range(n_clusters):
                cur_e = int(rng.integers(lo, hi))
                for v in range(L):
                    table[v, cur_e] += 3.4 - 0.25 * c_idx
                    nbr = lo + ((cur_e - lo + 1) % max(1, hi - lo))
                    table[v, nbr] += 1.5
                    step_delta = int(rng.choice([-2, -1, 0, 0, 1, 2]))
                    cur_e = lo + ((cur_e - lo + step_delta) % max(1, hi - lo))
            for v in range(L):
                anchor_e = (v * 7 + (hash(regime) & 0x1F)) % E
                table[v, anchor_e] += 1.4
            self._regime_affinities[regime] = table

        # Re-initialize DemoInferenceEngine per-layer arrays to match new visit count L
        self._layer_phase = np.linspace(0.0, 2.0 * math.pi, L, dtype=np.float32)
        perm_rng = np.random.default_rng(7777)
        self._sim_perm_mlp = np.vstack(
            [perm_rng.permutation(self.mlp_dim).astype(np.int32) for _ in range(L)]
        )
        self._sim_perm_res = np.broadcast_to(
            self._sim_perm_res_shared[None, :], (L, self.hidden_dim)
        ).copy()
        if self._demo_sae is not None:
            self._demo_sae.layer = min(self._demo_sae.layer, max(0, L - 1))

    def info(self) -> dict[str, Any]:
        base = super().info()
        base.update(
            {
                "mode": "demo-loop",
                "model_id": self.model_id,
                "device": "sim-loop",
                "n_physical_layers": self.n_physical_layers,
                "is_looped": True,
                "has_block_attn_res": True,
                "has_message_gates": True,
                "loop": self.loop_schedule.to_dict(),
            }
        )
        return base

    def _pick_loop_script(self, prompt: str) -> list[tuple[str, str]]:
        low = prompt.lower()
        if any(k in low for k in ("code", "python", "function", "gate", "def")):
            return _DEMO_LOOP_SCRIPTS[1][1]
        return _DEMO_LOOP_SCRIPTS[0][1]

    def _synth_loop_routing_and_telemetry(
        self,
        step: int,
        token_text: str,
        regime: str,
        prev_mask: np.ndarray | None,
        counts: np.ndarray,
        top_logits: list[dict[str, Any]],
        coda_lens_mode: str,
    ) -> tuple[np.ndarray, dict[str, Any], np.ndarray, dict[str, Any], dict[str, Any]]:
        """Synthesize pass-aware MoE routing (sigmoid + route_scale=8.0), gates, and Coda Lens."""
        L = self.n_layers
        E = self.n_experts
        K = self.moe_top_k
        sched = self.loop_schedule
        num_passes = sched.loop_num_passes
        ranges = sched.pass_visit_ranges

        seed = (abs(hash(token_text)) + step * 104729 + 77) & 0xFFFFFFFF
        rng = np.random.default_rng(seed)
        tok_rng = np.random.default_rng((abs(hash(token_text.strip().lower())) + 19) & 0xFFFFFFFF)

        # Build physical-layer base affinities so Pass 1/2/3 share physical weight priors while refining
        phys_logits = rng.normal(-1.8, 0.50, size=(self.n_physical_layers, E)).astype(np.float32)
        phys_tok_experts = tok_rng.integers(0, E, size=(self.n_physical_layers, 4))
        for p_l in range(self.n_physical_layers):
            phys_logits[p_l, phys_tok_experts[p_l]] += 2.2

        regime_table = self._regime_affinities.get(regime, self._regime_affinities["prose"])
        logits = np.empty((L, E), dtype=np.float32)
        for v, entry in enumerate(sched.visit_map):
            phys = int(entry["physical_layer"])
            p_idx = int(entry["pass_idx"])
            phase = entry["phase"]
            base_row = phys_logits[phys] + 0.72 * regime_table[v]
            if phase == "loop":
                # Each successive pass sharpens regime experts and introduces deliberate cross-pass shifts
                pass_shift = rng.normal(0.0, 0.95 / (1.0 + 0.55 * p_idx), size=E).astype(np.float32)
                sharp = 1.0 + 0.28 * p_idx
                logits[v] = base_row * sharp + pass_shift
            else:
                logits[v] = base_row + rng.normal(0.0, 0.25, size=E).astype(np.float32)

        # Sigmoid scoring + route_scale=8.0 matching Inkling2LoopTopKRouter
        scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -12.0, 12.0)))
        probs = scores / np.maximum(scores.sum(axis=-1, keepdims=True), 1e-9)
        router_u8 = np.clip(np.round(probs * 255.0), 0, 255).astype(np.uint8)

        part_idx = np.argpartition(scores, -K, axis=-1)[:, -K:]
        part_w = np.take_along_axis(scores, part_idx, axis=-1)
        order = np.argsort(-part_w, axis=-1)
        topk_idx = np.take_along_axis(part_idx, order, axis=-1)
        topk_w = np.take_along_axis(part_w, order, axis=-1)
        route_scale = 8.0
        topk_w = (topk_w / np.maximum(topk_w.sum(axis=-1, keepdims=True), 1e-9)) * route_scale

        max_ent = math.log(max(2, E))
        ent = -np.sum(probs * np.log(np.maximum(probs, 1e-9)), axis=-1) / max_ent
        ent = np.clip(ent, 0.0, 1.0)

        row_idx = np.arange(L)[:, None]
        cur_mask = np.zeros((L, E), dtype=bool)
        cur_mask[row_idx, topk_idx] = True
        if prev_mask is None or prev_mask.shape != cur_mask.shape:
            turnover = np.zeros(L, dtype=np.float32)
        else:
            inter = np.sum(cur_mask & prev_mask, axis=-1).astype(np.float32)
            union = np.maximum(np.sum(cur_mask | prev_mask, axis=-1).astype(np.float32), 1.0)
            turnover = 1.0 - inter / union

        counts += cur_mask.astype(np.int32)
        total_steps = step + 1
        flat_c = counts.ravel()
        hot_k = min(16, flat_c.size)
        hot_idx = np.argpartition(flat_c, -hot_k)[-hot_k:]
        hot_idx = hot_idx[np.argsort(-flat_c[hot_idx])]
        hot_experts = [
            {
                "layer": int(fi // E),
                "expert": int(fi % E),
                "count": int(flat_c[fi]),
                "pct": round(100.0 * float(flat_c[fi]) / max(1, total_steps), 1),
            }
            for fi in hot_idx
            if int(flat_c[fi]) > 0
        ]

        moe_meta: dict[str, Any] = {
            "n_experts": E,
            "top_k": K,
            "topk_indices": [[int(e) for e in row] for row in topk_idx.tolist()],
            "topk_weights": [[round(float(w), 4) for w in row] for row in topk_w.tolist()],
            "layer_entropy": [round(float(x), 4) for x in ent.tolist()],
            "layer_turnover": [round(float(x), 4) for x in turnover.tolist()],
            "mean_entropy": round(float(np.mean(ent)), 4),
            "mean_turnover": round(float(np.mean(turnover)), 4),
            "hot_experts": hot_experts,
            "session_tokens": total_steps,
            "has_shared_expert": False,
            "moe_layers": self.moe_layers,
            "scoring_func": "sigmoid",
            "routed_scaling_factor": route_scale,
            "regime": regime,
        }

        # Cross-pass MoE turnover
        pass_expert_turnover = [0.0] * num_passes
        for p_idx in range(1, len(ranges)):
            a0, a1 = ranges[p_idx - 1]
            b0, b1 = ranges[p_idx]
            inter_p = np.sum(cur_mask[a0:a1] & cur_mask[b0:b1], axis=-1).astype(np.float32)
            union_p = np.maximum(np.sum(cur_mask[a0:a1] | cur_mask[b0:b1], axis=-1).astype(np.float32), 1.0)
            pass_expert_turnover[p_idx] = round(float(np.mean(1.0 - inter_p / union_p)), 4)

        # Simulated cross-pass convergence & message gate openness
        pass_residual_cosine = [1.0]
        pass_delta_l2 = [0.0]
        for p_idx in range(1, num_passes):
            base_cos = min(0.97, 0.74 + 0.14 * (p_idx - 1) + float(rng.uniform(-0.04, 0.04)))
            pass_residual_cosine.append(round(base_cos, 4))
            pass_delta_l2.append(round(max(0.05, (1.0 - base_cos) * 1.9), 4))

        visit_gate_open = [0.0] * L
        visit_forget_mean = [0.0] * L
        for v, entry in enumerate(sched.visit_map):
            if entry["phase"] == "loop" and int(entry["pass_idx"]) >= 1:
                p_idx = int(entry["pass_idx"])
                # Gates open strongest in Pass 2 to pull prior-pass context, then settle in Pass 3+
                pos_in_core = (int(entry["physical_layer"]) - self.loop_start) / max(
                    1, self.loop_end - self.loop_start - 1
                )
                bell = 0.72 + 0.28 * math.sin(pos_in_core * math.pi)
                decay = 1.0 / (1.0 + 0.35 * (p_idx - 1))
                g_open = float(np.clip(0.58 * bell * decay + rng.uniform(-0.06, 0.06), 0.08, 0.92))
                f_mean = float(np.clip(0.18 * bell * decay + rng.uniform(-0.04, 0.05), -0.25, 0.55))
                visit_gate_open[v] = round(g_open, 4)
                visit_forget_mean[v] = round(f_mean, 4)

        pass_gate_open = []
        pass_forget_mean = []
        for v0, v1 in ranges:
            span = max(1, v1 - v0)
            pass_gate_open.append(round(sum(visit_gate_open[v0:v1]) / span, 4))
            pass_forget_mean.append(round(sum(visit_forget_mean[v0:v1]) / span, 4))

        # Synthesize 48-row Logit Lens + pass-boundary Coda Lens showing loop crystallization
        lens = self._synth_logit_lens(step, token_text, top_logits, regime=regime)
        lens["lens_mode"] = coda_lens_mode
        if coda_lens_mode == "raw":
            # In raw mode, visibly simulate Attention Residuals block-boundary dips at L06, L12, L18
            for v, entry in enumerate(sched.visit_map):
                if int(entry["physical_layer"]) % self.block_size == 0 and v < L - 1:
                    lens["target_probs"][v] = round(lens["target_probs"][v] * 0.25, 4)
                    lens["entropy"][v] = round(min(0.98, lens["entropy"][v] + 0.22), 4)
                    lens["target_ranks"][v] = max(lens["target_ranks"][v], 14)

        target_tok = top_logits[0]["text"]
        target_id = int(top_logits[0]["id"])
        final_prob = float(top_logits[0]["prob"])
        distractors = [
            (50010, " the"),
            (50011, " in"),
            (50012, " a"),
            (50013, " of"),
            (50014, " and"),
        ]
        coda_entries: list[dict[str, Any]] = []
        for p_idx, v_end in enumerate(sched.pass_end_visits):
            frac = (p_idx + 1) / max(1, num_passes)
            # Full Coda Lens resolves slightly earlier/sharper than Block-Final; Raw is noisier
            mode_bonus = 0.08 if coda_lens_mode == "full_coda" else (-0.18 if coda_lens_mode == "raw" else 0.0)
            p_target = float(np.clip(final_prob * (0.34 + 0.66 * (frac ** 0.85)) + mode_bonus, 0.06, 0.96))
            if p_idx == num_passes - 1 and coda_lens_mode == "full_coda":
                p_target = final_prob

            # Pass 1 frequently predicts a generic distractor before Pass 2 flips to target!
            flip_to_target = (p_idx > 0) or (num_passes == 1) or (p_target >= 0.44)
            if flip_to_target:
                alt_toks = [item["text"] for item in top_logits[1:5]]
                alt_ids = [int(item["id"]) for item in top_logits[1:5]]
                top_ids_p = [target_id, *alt_ids]
                top_toks_p = [target_tok, *alt_toks]
                rem = max(0.02, 1.0 - p_target)
                top_probs_p = [
                    round(p_target, 4),
                    round(rem * 0.42, 4),
                    round(rem * 0.26, 4),
                    round(rem * 0.18, 4),
                    round(rem * 0.14, 4),
                ]
                t_rank = 1
            else:
                d_id, d_tok = distractors[(step + p_idx) % len(distractors)]
                p_d = float(np.clip(p_target + 0.14, 0.22, 0.55))
                rem = max(0.02, 1.0 - p_d - p_target)
                top_ids_p = [d_id, target_id, 50015, 50016, 50017]
                top_toks_p = [d_tok, target_tok, " to", ",", " is"]
                top_probs_p = [
                    round(p_d, 4),
                    round(p_target, 4),
                    round(rem * 0.45, 4),
                    round(rem * 0.30, 4),
                    round(rem * 0.25, 4),
                ]
                t_rank = 2

            ent_p = round(float(np.clip(0.56 - 0.38 * frac - mode_bonus * 0.5, 0.06, 0.88)), 4)
            kl_p = round(float(max(0.0, (1.0 - frac) * 2.4 + (0.45 if coda_lens_mode == "raw" else 0.0))), 3)
            coda_entries.append(
                {
                    "pass_idx": p_idx,
                    "visit": v_end,
                    "mode": coda_lens_mode,
                    "top_ids": top_ids_p,
                    "top_tokens": top_toks_p,
                    "top_probs": top_probs_p,
                    "target_id": target_id,
                    "target_text": target_tok,
                    "target_prob": round(p_target, 4),
                    "target_rank": t_rank,
                    "entropy": ent_p,
                    "kl_to_final": kl_p,
                }
            )

        loop_meta: dict[str, Any] = {
            "num_passes": num_passes,
            "loop_start": self.loop_start,
            "loop_end": self.loop_end,
            "coda_lens_mode": coda_lens_mode,
            "pass_expert_turnover": pass_expert_turnover,
            "pass_residual_cosine": pass_residual_cosine,
            "pass_delta_l2": pass_delta_l2,
            "pass_gate_open": pass_gate_open,
            "pass_forget_mean": pass_forget_mean,
            "visit_gate_open": visit_gate_open,
            "visit_forget_mean": visit_forget_mean,
            "coda_lens": coda_entries,
        }
        return router_u8, moe_meta, cur_mask, lens, loop_meta

    async def stream_generate(
        self,
        cfg: GenerationConfig,
        controls: LiveControls,
    ) -> AsyncIterator[dict[str, Any] | ActivationFrame]:
        if cfg.loop_passes is not None and int(cfg.loop_passes) != self.loop_schedule.loop_num_passes:
            self.set_loop_passes(int(cfg.loop_passes))

        prompt_tokens = _simple_tokenize(cfg.prompt)
        script = self._pick_loop_script(cfg.prompt)[: cfg.max_new_tokens]
        tokens = list(prompt_tokens)

        yield {
            "type": "session_start",
            "prompt": cfg.prompt,
            "prompt_tokens": prompt_tokens,
            "prompt_len": len(prompt_tokens),
            "token0_is_special": True,
            "token0_is_bos": False,
            "model": self.info(),
        }

        counts = np.zeros((self.n_layers, self.n_experts), dtype=np.int32)
        prev_mask: np.ndarray | None = None

        def _emit_step(
            step_idx: int,
            tok_text: str,
            tok_id: int,
            is_prompt: bool,
            regime: str,
            top_logits: list[dict[str, Any]],
            elapsed_ms: float,
            tps: float,
            steer_snap: SteeringSnapshot,
            u8: np.ndarray,
            stats: list[dict[str, float]],
            top_n: list[dict[str, Any]],
            attn_u8: np.ndarray,
            router_u8: np.ndarray,
            moe_meta: dict[str, Any],
            lens: dict[str, Any] | None,
            loop_meta: dict[str, Any],
            eff_src: str,
            norm_mode: str,
        ) -> ActivationFrame:
            meta: dict[str, Any] = {
                "type": "frame",
                "step": step_idx,
                "token_index": len(tokens) - 1,
                "token_id": tok_id,
                "token_text": tok_text,
                "is_prompt": is_prompt,
                "seq_len": len(tokens),
                "attn_offset": 0,
                "step_ms": round(elapsed_ms, 2),
                "tok_per_sec": round(tps, 1),
                "source": eff_src,
                "neuron_source": eff_src,
                "norm_mode": norm_mode,
                "layer_stats": stats,
                "top_neurons": top_n,
                "moe": moe_meta,
                "loop": loop_meta,
                "top_logits": top_logits,
                "sampled_token": {
                    "id": int(top_logits[0]["id"]),
                    "text": top_logits[0]["text"],
                    "prob": top_logits[0]["prob"],
                    "sample_prob": top_logits[0]["prob"],
                    "rank": 1,
                },
            }
            if lens is not None:
                meta["logit_lens"] = lens
            if self._demo_sae is not None:
                if step_idx == 0:
                    self._demo_sae.reset_session()
                meta["sae"] = self._demo_sae.analyze_demo_token(
                    tok_text,
                    step_idx,
                    self._rng,
                    steering_entries=controls.sae_steering.snapshot(),
                    steering_summary=controls.sae_steering.summary(),
                )
            if not steer_snap.is_empty:
                meta["steering"] = steer_snap.summary()
            return ActivationFrame(
                meta=meta,
                neurons_u8=u8,
                attention_u8=attn_u8,
                router_u8=router_u8,
            )

        # Prefill frame
        t0 = time.perf_counter()
        eff_src = "mlp" if controls.source == "mlp" else "residual"
        norm_mode = "raw" if controls.norm_mode == "raw" else "delta"
        coda_mode = (
            controls.coda_lens_mode
            if controls.coda_lens_mode in ("block_final", "full_coda", "raw")
            else "block_final"
        )
        steer_snap = controls.steering.snapshot()
        u8, stats, top_n = self._synth_neurons(0, tokens[-1], eff_src, norm_mode, steering=steer_snap)
        attn_u8 = self._synth_attention(tokens, 0)
        first_tok = script[0][0] if script else "."
        first_regime = script[0][1] if script else "think"
        prefill_top_logits = [
            {"id": 3001, "text": first_tok, "prob": 0.78},
            {"id": 50001, "text": " The", "prob": 0.09},
            {"id": 50002, "text": " Here", "prob": 0.06},
            {"id": 50003, "text": " Let", "prob": 0.04},
            {"id": 50004, "text": " Each", "prob": 0.03},
        ]
        router_u8, moe_meta, prev_mask, prefill_lens, loop_meta = self._synth_loop_routing_and_telemetry(
            0, tokens[-1], first_regime, prev_mask, counts, prefill_top_logits, coda_mode
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        yield _emit_step(
            0,
            tokens[-1],
            200006,
            True,
            first_regime,
            prefill_top_logits,
            dt_ms,
            1000.0 / max(dt_ms, 0.5),
            steer_snap,
            u8,
            stats,
            top_n,
            attn_u8,
            router_u8,
            moe_meta,
            prefill_lens if controls.logit_lens else None,
            loop_meta,
            eff_src,
            norm_mode,
        )

        default_tps = 8.0
        for step, (tok, regime) in enumerate(script, start=1):
            if controls.stop_requested:
                break
            while controls.paused and not controls.step_once and not controls.stop_requested:
                await asyncio.sleep(0.03)
            if controls.stop_requested:
                break
            if controls.step_once:
                controls.step_once = False

            t0 = time.perf_counter()
            tokens.append(tok)
            eff_src = "mlp" if controls.source == "mlp" else "residual"
            norm_mode = "raw" if controls.norm_mode == "raw" else "delta"
            coda_mode = (
                controls.coda_lens_mode
                if controls.coda_lens_mode in ("block_final", "full_coda", "raw")
                else "block_final"
            )
            steer_snap = controls.steering.snapshot()
            u8, stats, top_n = self._synth_neurons(step, tok, eff_src, norm_mode, steering=steer_snap)
            attn_u8 = self._synth_attention(tokens, step)
            next_preview = script[step][0] if step < len(script) else "<|endoftext|>"
            next_id = (3000 + step + 1) if step < len(script) else 200006
            step_top_logits = [
                {"id": next_id, "text": next_preview, "prob": 0.74},
                {"id": 50001, "text": " the", "prob": 0.10},
                {"id": 50002, "text": " of", "prob": 0.07},
                {"id": 50003, "text": ",", "prob": 0.05},
                {"id": 50004, "text": " in", "prob": 0.04},
            ]
            router_u8, moe_meta, prev_mask, step_lens, loop_meta = self._synth_loop_routing_and_telemetry(
                step, tok, regime, prev_mask, counts, step_top_logits, coda_mode
            )
            compute_ms = (time.perf_counter() - t0) * 1000.0

            target_tps = controls.max_tps if controls.max_tps > 0 else default_tps
            target_dt = 1.0 / target_tps
            remaining = target_dt - (time.perf_counter() - t0)
            if remaining > 0.002:
                await asyncio.sleep(remaining)

            total_ms = (time.perf_counter() - t0) * 1000.0
            yield _emit_step(
                step,
                tok,
                3000 + step,
                False,
                regime,
                step_top_logits,
                compute_ms,
                1000.0 / max(total_ms, 0.5),
                steer_snap,
                u8,
                stats,
                top_n,
                attn_u8,
                router_u8,
                moe_meta,
                step_lens if controls.logit_lens else None,
                loop_meta,
                eff_src,
                norm_mode,
            )

        yield {"type": "session_end", "total_tokens": len(tokens)}
