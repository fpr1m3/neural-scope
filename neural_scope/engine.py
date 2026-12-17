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
    source: str = "mlp"        # "mlp" | "residual"
    norm_mode: str = "delta"   # "delta" | "raw"
    max_tps: float = 0.0       # 0 = unlimited; >0 = throttle to target tokens/sec
    max_attn_tokens: int = 512


@dataclass
class LiveControls:
    """Mutable live controls updated asynchronously from WebSocket client commands."""

    source: str = "mlp"
    norm_mode: str = "delta"
    max_tps: float = 0.0
    paused: bool = False
    step_once: bool = False
    stop_requested: bool = False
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
) -> tuple[int, list[dict[str, Any]]]:
    """Sample a token id and return (next_id, top5_candidates_with_probs)."""
    import torch

    scores = logits.float().clone()

    # Apply light repetition penalty to previously seen tokens
    if repetition_penalty != 1.0 and generated_ids:
        seen = torch.tensor(list(set(generated_ids)), device=scores.device, dtype=torch.long)
        seen_scores = scores[seen]
        scores[seen] = torch.where(
            seen_scores < 0, seen_scores * repetition_penalty, seen_scores / repetition_penalty
        )

    # Top-5 raw distribution for telemetry display
    raw_probs = torch.softmax(scores, dim=-1)
    top5_p, top5_i = torch.topk(raw_probs, k=min(5, scores.numel()))
    top5 = [
        {"id": int(idx), "prob": round(float(prob), 4)}
        for idx, prob in zip(top5_i.cpu().tolist(), top5_p.cpu().tolist())
    ]

    if temperature <= 1e-4:
        return int(torch.argmax(scores).item()), top5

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

    probs = torch.softmax(scores, dim=-1)
    next_id = int(torch.multinomial(probs, num_samples=1).item())
    return next_id, top5


def _pack_attentions(attentions: tuple[Any, ...], max_attn_tokens: int) -> tuple[np.ndarray, int]:
    """Stack last-token attention weights from all layers on GPU -> uint8 [L, H, attn_len]."""
    import torch

    # Each element: [batch=1, n_heads, q_len, kv_len]
    per_layer = [a[0, :, -1, :].float() for a in attentions]
    stacked = torch.stack(per_layer, dim=0)  # [L, H, kv_len]
    kv_len = int(stacked.shape[-1])
    if kv_len > max_attn_tokens:
        attn_offset = kv_len - max_attn_tokens
        stacked = stacked[:, :, attn_offset:]
    else:
        attn_offset = 0

    attn_u8 = torch.clamp(torch.round(stacked * 255.0), 0, 255).to(torch.uint8).cpu().numpy()
    return attn_u8, attn_offset


class PyTorchInferenceEngine:
    """Real PyTorch + Transformers engine streaming dense/MoE activations and attention arcs."""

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

        from neural_scope.hooks import TransformerHookBank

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
            if self.load_in_4bit:
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=self.dtype,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
                # On single-GPU setups (e.g. 24 GB RTX 4090), pin directly to the active GPU
                # rather than "auto", which applies a double 0.9*0.9 safety discount and can
                # falsely spill lm_head to CPU for ~16-17 GB 4-bit MoE models.
                if torch.cuda.device_count() == 1:
                    load_kwargs["device_map"] = {"": torch.cuda.current_device()}
                else:
                    load_kwargs["device_map"] = "auto"

            quant_tag = "4-bit NF4" if self.load_in_4bit else str(self.dtype).replace("torch.", "")
            print(
                f"[neural-scope] Loading model {model_id} on {self.device} "
                f"({quant_tag}, eager attention)..."
            )
            if self.load_in_4bit:
                from neural_scope.quant_moe import enable_bnb_4bit_fused_moe

                with enable_bnb_4bit_fused_moe():
                    self.model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
            else:
                self.model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
                self.model = self.model.to(self.device)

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

        cfg = self.model.config
        self.n_layers = self.hooks.n_layers
        self.mlp_dim = self.hooks.mlp_dim
        self.hidden_dim = self.hooks.hidden_dim
        self.n_heads = int(getattr(cfg, "num_attention_heads", getattr(cfg, "n_head", 0)))
        self.n_kv_heads = int(getattr(cfg, "num_key_value_heads", self.n_heads))
        self.vocab_size = int(getattr(cfg, "vocab_size", 0))
        self.has_chat_template = bool(getattr(self.tokenizer, "chat_template", None))

        self.is_moe = self.hooks.is_moe
        self.n_experts = self.hooks.n_experts
        self.moe_top_k = self.hooks.moe_top_k
        self.has_shared_expert = self.hooks.has_shared_expert
        self.moe_layers = self.hooks.moe_layers

        if self.is_moe:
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

    def info(self) -> dict[str, Any]:
        return {
            "mode": "pytorch",
            "model_id": self.model_id,
            "device": self.device,
            "dtype": "nf4-4bit" if self.load_in_4bit else str(self.dtype).replace("torch.", ""),
            "n_layers": self.n_layers,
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
        }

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
        return self.tokenizer.decode([token_id], skip_special_tokens=False)

    async def stream_generate(
        self,
        cfg: GenerationConfig,
        controls: LiveControls,
    ) -> AsyncIterator[dict[str, Any] | ActivationFrame]:
        import torch

        self.hooks.reset_ema()
        prompt_ids = self._encode_prompt(cfg)
        prompt_tokens = [self._decode_token(tid) for tid in prompt_ids]
        all_token_ids = list(prompt_ids)

        yield {
            "type": "session_start",
            "prompt": cfg.prompt,
            "prompt_tokens": prompt_tokens,
            "prompt_len": len(prompt_ids),
            "model": self.info(),
        }

        def _prefill_step():
            t0 = time.perf_counter()
            self.hooks.clear_step()
            input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self._input_device)
            with torch.inference_mode():
                outputs = self.model(
                    input_ids=input_ids,
                    use_cache=True,
                    output_attentions=True,
                    return_dict=True,
                )
                collected = self.hooks.collect(source=controls.source, norm_mode=controls.norm_mode)
                attn_u8, attn_offset = _pack_attentions(outputs.attentions, cfg.max_attn_tokens)
                next_id, top5 = _sample_next_token(
                    outputs.logits[0, -1, :],
                    all_token_ids,
                    cfg.temperature,
                    cfg.top_p,
                    cfg.top_k,
                    cfg.repetition_penalty,
                )
                past_kv_out = outputs.past_key_values
                del outputs
            self.hooks.clear_step()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            for item in top5:
                item["text"] = self._decode_token(item["id"])
            return past_kv_out, collected, attn_u8, attn_offset, next_id, top5, dt_ms

        past_kv, collected, attn_u8, attn_offset, next_id, top5, dt_ms = await asyncio.to_thread(_prefill_step)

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
            "norm_mode": collected.norm_mode,
            "layer_stats": collected.layer_stats,
            "top_neurons": collected.top_neurons,
            "top_logits": top5,
        }
        if collected.moe is not None:
            prefill_meta["moe"] = collected.moe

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
                collected_s = self.hooks.collect(source=controls.source, norm_mode=controls.norm_mode)
                attn_s, offset_s = _pack_attentions(outputs.attentions, cfg.max_attn_tokens)
                nxt_id, top5_s = _sample_next_token(
                    outputs.logits[0, -1, :],
                    all_token_ids,
                    cfg.temperature,
                    cfg.top_p,
                    cfg.top_k,
                    cfg.repetition_penalty,
                )
                past_kv_s = outputs.past_key_values
                del outputs
            self.hooks.clear_step()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            for item in top5_s:
                item["text"] = self._decode_token(item["id"])
            return past_kv_s, collected_s, attn_s, offset_s, nxt_id, top5_s, elapsed_ms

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
            past_kv, collected, attn_u8, attn_offset, next_id, top5, dt_ms = await asyncio.to_thread(
                _decode_step, cur_id, past_kv
            )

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
                "norm_mode": collected.norm_mode,
                "layer_stats": collected.layer_stats,
                "top_neurons": collected.top_neurons,
                "top_logits": top5,
            }
            if collected.moe is not None:
                frame_meta["moe"] = collected.moe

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

    def info(self) -> dict[str, Any]:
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
        }

    def _pick_script(self, prompt: str) -> list[str]:
        low = prompt.lower()
        if any(k in low for k in ("code", "python", "function", "buffer", "pytorch", "cuda")):
            return _DEMO_SCRIPTS[1][1]
        if any(k in low for k in ("poem", "metaphor", "story", "orchestra", "creative", "music")):
            return _DEMO_SCRIPTS[2][1]
        return _DEMO_SCRIPTS[0][1]

    def _synth_neurons(
        self, step: int, token_text: str, source: str, norm_mode: str
    ) -> tuple[np.ndarray, list[dict[str, float]], list[dict[str, Any]]]:
        n_dim = self.mlp_dim if source == "mlp" else self.hidden_dim
        seed = (abs(hash(token_text)) + step * 7919) & 0xFFFFFFFF
        rng = np.random.default_rng(seed)

        # Base sparse Gaussian field (realistic LLM sparsity: most neurons quiet, ~3% firing strongly)
        grid = rng.normal(0.0, 0.32, size=(self.n_layers, n_dim)).astype(np.float32)

        # Layer-propagating wave + semantic clusters (6–12 active functional bands)
        wave = np.sin(self._layer_phase + step * 0.45)[:, None]
        n_clusters = 10
        for c in range(n_clusters):
            center_l = int((c * 3.7 + step * 1.9 + (seed % 7)) % self.n_layers)
            center_n = int((seed * (c + 3) * 2654435761) % n_dim)
            width_n = max(24, n_dim // 42)
            lo_n = max(0, center_n - width_n)
            hi_n = min(n_dim, center_n + width_n)
            sign = 1.0 if (c + step) % 3 != 0 else -0.85
            for dl in range(-2, 3):
                li = center_l + dl
                if 0 <= li < self.n_layers:
                    falloff = math.exp(-0.55 * dl * dl)
                    burst = rng.exponential(1.4, size=(hi_n - lo_n,)).astype(np.float32)
                    grid[li, lo_n:hi_n] += sign * falloff * burst

        # Sparse intense "feature spikes" (like monosemantic neurons firing sharply)
        n_spikes = max(40, n_dim // 80)
        spike_l = rng.integers(0, self.n_layers, size=n_spikes)
        spike_n = rng.integers(0, n_dim, size=n_spikes)
        spike_v = rng.choice([-1.0, 1.0], size=n_spikes, p=[0.28, 0.72]) * rng.uniform(2.2, 5.2, size=n_spikes)
        grid[spike_l, spike_n] += spike_v.astype(np.float32)

        # Add persistent "massive activation" columns in RAW mode (stripped in DELTA mode!)
        if norm_mode == "raw":
            cols = self._outlier_cols_mlp if source == "mlp" else self._outlier_cols_res
            grid[4:, cols] += 4.2 + 0.5 * wave[4:]
            grid += 0.35 * wave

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
            "model": self.info(),
        }

        # Prefill frame
        t0 = time.perf_counter()
        u8, stats, top_n = self._synth_neurons(0, tokens[-1], controls.source, controls.norm_mode)
        attn_u8 = self._synth_attention(tokens, 0)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        first_tok = script[0] if script else "."
        yield ActivationFrame(
            meta={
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
                "source": controls.source,
                "norm_mode": controls.norm_mode,
                "layer_stats": stats,
                "top_neurons": top_n,
                "top_logits": [
                    {"id": 100, "text": first_tok, "prob": 0.64},
                    {"id": 101, "text": " The", "prob": 0.16},
                    {"id": 102, "text": " In", "prob": 0.09},
                    {"id": 103, "text": " To", "prob": 0.06},
                    {"id": 104, "text": " Here", "prob": 0.05},
                ],
            },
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
            u8, stats, top_n = self._synth_neurons(step, tok, controls.source, controls.norm_mode)
            attn_u8 = self._synth_attention(tokens, step)
            compute_ms = (time.perf_counter() - t0) * 1000.0

            next_preview = script[step] if step < len(script) else "<|im_end|>"
            target_tps = controls.max_tps if controls.max_tps > 0 else default_tps
            target_dt = 1.0 / target_tps
            remaining = target_dt - (time.perf_counter() - t0)
            if remaining > 0.002:
                await asyncio.sleep(remaining)

            total_ms = (time.perf_counter() - t0) * 1000.0
            yield ActivationFrame(
                meta={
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
                    "source": controls.source,
                    "norm_mode": controls.norm_mode,
                    "layer_stats": stats,
                    "top_neurons": top_n,
                    "top_logits": [
                        {"id": 2000 + step, "text": next_preview, "prob": 0.58},
                        {"id": 2001, "text": " the", "prob": 0.14},
                        {"id": 2002, "text": " of", "prob": 0.11},
                        {"id": 2003, "text": ",", "prob": 0.09},
                        {"id": 2004, "text": " in", "prob": 0.08},
                    ],
                },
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
            ("Watch", "prose"), (" the", "syntax"), (" 3D", "prose"), (" circuit", "prose"),
            (" highways", "prose"), (" jump", "prose"), (" cleanly", "prose"), (" between", "syntax"),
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
            (",", "punct"), (" threading", "prose"), (" a", "syntax"), (" shimmering", "prose"),
            (" circuit", "prose"), (" pathway", "prose"), (" from", "syntax"), (" early", "prose"),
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

        # Precompute structured per-regime expert affinity tables [L, E] with smooth L -> L+1 circuit paths
        rng = np.random.default_rng(3030)
        self._regime_affinities: dict[str, np.ndarray] = {}
        for regime, (lo_raw, hi_raw) in self.REGIME_BANDS.items():
            lo = int(lo_raw * n_experts / 128)
            hi = max(lo + top_k, int(hi_raw * n_experts / 128))
            hi = min(n_experts, hi)
            table = np.zeros((n_layers, n_experts), dtype=np.float32)

            # Build 4 coherent circuit "highways" per regime that weave gently through layers L=0..L-1
            n_highways = max(3, min(6, top_k))
            for h_idx in range(n_highways):
                cur_e = int(rng.integers(lo, hi))
                for l in range(n_layers):
                    table[l, cur_e] += 3.4 - 0.25 * h_idx
                    # Neighbor specialists inside the band
                    nbr = lo + ((cur_e - lo + 1) % max(1, hi - lo))
                    table[l, nbr] += 1.5
                    # Gentle drift to create clear, traceable L -> L+1 diagonal/vertical circuit edges
                    step_delta = int(rng.choice([-2, -1, 0, 0, 1, 2]))
                    cur_e = lo + ((cur_e - lo + step_delta) % max(1, hi - lo))

            # Add slight general-purpose shared anchor experts in early & late layers
            for l in range(n_layers):
                anchor_e = (l * 7 + (hash(regime) & 0x1F)) % n_experts
                table[l, anchor_e] += 1.4

            self._regime_affinities[regime] = table

    def info(self) -> dict[str, Any]:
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
            "model": self.info(),
        }

        counts = np.zeros((self.n_layers, self.n_experts), dtype=np.int32)
        prev_mask: np.ndarray | None = None

        # Prefill frame
        t0 = time.perf_counter()
        eff_src = "residual" if controls.source == "experts" else controls.source
        u8, stats, top_n = self._synth_neurons(0, tokens[-1], eff_src, controls.norm_mode)
        attn_u8 = self._synth_attention(tokens, 0)
        router_u8, moe_meta, prev_mask = self._synth_moe_routing(0, tokens[-1], "syntax", prev_mask, counts)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        first_tok = script[0][0] if script else "."

        yield ActivationFrame(
            meta={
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
                "source": controls.source,
                "norm_mode": controls.norm_mode,
                "layer_stats": stats,
                "top_neurons": top_n,
                "moe": moe_meta,
                "top_logits": [
                    {"id": 151667, "text": first_tok, "prob": 0.71},
                    {"id": 101, "text": " Let", "prob": 0.12},
                    {"id": 102, "text": " In", "prob": 0.08},
                    {"id": 103, "text": " Here", "prob": 0.05},
                    {"id": 104, "text": " To", "prob": 0.04},
                ],
            },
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
            eff_src = "residual" if controls.source == "experts" else controls.source
            u8, stats, top_n = self._synth_neurons(step, tok, eff_src, controls.norm_mode)
            attn_u8 = self._synth_attention(tokens, step)
            router_u8, moe_meta, prev_mask = self._synth_moe_routing(step, tok, regime, prev_mask, counts)
            compute_ms = (time.perf_counter() - t0) * 1000.0

            next_preview = script[step][0] if step < len(script) else "<|im_end|>"
            target_tps = controls.max_tps if controls.max_tps > 0 else default_tps
            target_dt = 1.0 / target_tps
            remaining = target_dt - (time.perf_counter() - t0)
            if remaining > 0.002:
                await asyncio.sleep(remaining)

            total_ms = (time.perf_counter() - t0) * 1000.0
            yield ActivationFrame(
                meta={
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
                    "source": controls.source,
                    "norm_mode": controls.norm_mode,
                    "layer_stats": stats,
                    "top_neurons": top_n,
                    "moe": moe_meta,
                    "top_logits": [
                        {"id": 3000 + step, "text": next_preview, "prob": 0.62},
                        {"id": 3001, "text": " the", "prob": 0.13},
                        {"id": 3002, "text": " of", "prob": 0.10},
                        {"id": 3003, "text": ",", "prob": 0.08},
                        {"id": 3004, "text": " in", "prob": 0.07},
                    ],
                },
                neurons_u8=u8,
                attention_u8=attn_u8,
                router_u8=router_u8,
            )

        yield {"type": "session_end", "total_tokens": len(tokens)}
