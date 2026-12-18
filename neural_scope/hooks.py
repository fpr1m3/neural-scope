"""PyTorch forward hooks for capturing live MLP, residual, and MoE router activations on GPU.

Design goals:
- Works automatically across dense models (Qwen3, Qwen2.5, Llama, Gemma, Mistral, Phi, GPT-2)
  AND Mixture-of-Experts models (Qwen3-MoE, Qwen2-MoE, Granite-MoE, OLMoE, Mixtral, DeepSeek-MoE)
  across both `transformers` 4.51+ and 5.x router conventions.
- Zero per-layer GPU->CPU synchronization inside hooks: each hook stores a detached
  last-token slice reference on-device, and `collect()` stacks, normalizes, quantizes
  to uint8, computes router entropy/turnover/usage counts on-device, and performs ONE
  batched `.cpu()` transfer per generated token.
- Maintains a per-neuron exponential moving average (EMA) and variance on-device so
  users can toggle between `delta` (z-score relative to baseline, filtering out static
  massive-activation columns) and `raw` (signed asinh compressed magnitude).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn

from neural_scope.steering import EMPTY_STEERING, SteeringSnapshot

logger = logging.getLogger(__name__)

ActivationSource = Literal["mlp", "residual", "experts", "logit_lens", "sae"]
NormMode = Literal["delta", "raw"]


@dataclass
class MoELayerSpec:
    """Detected Mixture-of-Experts routing structure for a single decoder layer."""

    layer_idx: int
    block: nn.Module
    router: nn.Module
    n_experts: int
    top_k: int
    norm_topk_prob: bool
    scoring_func: str = "softmax"
    routed_scaling_factor: float = 1.0
    n_group: int = 1
    topk_group: int = 1
    shared_expert: nn.Module | None = None


@dataclass
class CollectedActivations:
    """Processed single-token activation snapshot ready for WebSocket streaming."""

    neurons_u8: np.ndarray  # (n_layers, n_neurons), uint8 centered at 128
    layer_stats: list[dict[str, float]]
    top_neurons: list[dict[str, Any]]
    source: str
    norm_mode: NormMode
    router_u8: np.ndarray | None = None  # optional (n_layers, n_experts), uint8 [0..255]
    moe: dict[str, Any] | None = None
    logit_lens: dict[str, Any] | None = None
    sae: dict[str, Any] | None = None


def find_final_norm(model: nn.Module) -> nn.Module | None:
    """Locate the final normalization module applied before `lm_head`."""
    candidates = [
        ("model", "norm"),                         # Qwen3, Qwen3-MoE, GraniteMoE, Llama, Gemma, Mistral, OLMoE, DeepSeek, Phi-3/4
        ("model", "language_model", "norm"),       # Gemma 3 multimodal (4B+)
        ("language_model", "model", "norm"),       # VLM wrappers
        ("model", "final_layernorm"),              # Phi-1/1.5/2, Jamba, Persimmon
        ("model", "final_layer_norm"),             # Custom / OPT-like variants
        ("model", "final_norm"),                   # Custom decoder variants
        ("model", "decoder", "final_layer_norm"),  # OPT
        ("transformer", "ln_f"),                   # GPT-2, Falcon, StarCoder
        ("gpt_neox", "final_layer_norm"),          # Pythia / GPT-NeoX
        ("transformer", "norm_f"),                 # MPT / DBRX
    ]
    for path in candidates:
        obj: Any = model
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if isinstance(obj, nn.Module):
            return obj
    return None


def find_lm_head(model: nn.Module) -> nn.Module | None:
    """Locate the output unembedding head (`lm_head` / `get_output_embeddings()`)."""
    get_out = getattr(model, "get_output_embeddings", None)
    if callable(get_out):
        head = get_out()
        if isinstance(head, nn.Module):
            return head
    for attr in ("lm_head", "embed_out", "output_projection"):
        head = getattr(model, attr, None)
        if isinstance(head, nn.Module):
            return head
    return None


def _align_for_module(x: torch.Tensor, module: nn.Module) -> torch.Tensor:
    """Move tensor `x` to match `module`'s parameter device and floating-point dtype."""
    target_device: torch.device | None = None
    target_dtype: torch.dtype | None = None
    for p in module.parameters(recurse=True):
        target_device = p.device
        if p.is_floating_point():
            target_dtype = p.dtype
        break
    if target_dtype is None:
        compute_dtype = getattr(module, "compute_dtype", None)
        if isinstance(compute_dtype, torch.dtype) and compute_dtype.is_floating_point:
            target_dtype = compute_dtype
    if target_device is not None and x.device != target_device:
        x = x.to(target_device)
    if target_dtype is not None and x.dtype != target_dtype:
        x = x.to(target_dtype)
    return x


def find_transformer_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the decoder layer stack on standard Hugging Face causal LMs."""
    candidates = [
        ("model", "layers"),          # Qwen3, Qwen3-MoE, GraniteMoE, Llama, Gemma, Mistral, OLMoE, DeepSeek
        ("model", "decoder", "layers"),
        ("transformer", "h"),         # GPT-2, Falcon, Starcoder
        ("gpt_neox", "layers"),       # Pythia / GPT-NeoX
        ("transformer", "blocks"),    # MPT / DBRX
    ]
    for path in candidates:
        obj: Any = model
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if isinstance(obj, nn.ModuleList) and len(obj) > 0:
            return obj

    raise ValueError(
        f"Could not locate transformer decoder layers on {type(model).__name__}. "
        "Expected attributes like model.model.layers or model.transformer.h."
    )


def find_ffn_block(layer: nn.Module) -> nn.Module:
    """Locate the feed-forward / MoE block inside a decoder layer."""
    for attr in ("mlp", "block_sparse_moe", "feed_forward", "moe"):
        block = getattr(layer, attr, None)
        if isinstance(block, nn.Module):
            return block
    raise ValueError(f"Could not find MLP/MoE module inside layer {type(layer).__name__}")


def find_moe_spec(layer: nn.Module, layer_idx: int, config: Any | None = None) -> MoELayerSpec | None:
    """Detect if a decoder layer contains a Mixture-of-Experts router block.

    Supports:
    - Qwen3MoeSparseMoeBlock (`layer.mlp.gate` + `layer.mlp.experts`)
    - Qwen2MoeSparseMoeBlock (`layer.mlp.gate` + `layer.mlp.experts` + `shared_expert`)
    - GraniteMoeMoE (`layer.block_sparse_moe.router` + `layer.block_sparse_moe.experts`)
    - OlmoeSparseMoeBlock / MixtralSparseMoeBlock (`layer.mlp.gate` / `layer.block_sparse_moe.gate`)
    - DeepseekV3MoE / DeepseekV2MoE (`layer.mlp.gate` + `experts` + `shared_experts`)
    """
    try:
        block = find_ffn_block(layer)
    except ValueError:
        return None

    router: nn.Module | None = None
    for attr in ("gate", "router", "routing_gate"):
        cand = getattr(block, attr, None)
        if isinstance(cand, nn.Module):
            router = cand
            break

    if router is None:
        return None

    # Distinguish true MoE blocks from dense SwiGLU MLPs (which use gate_proj, not gate+experts)
    block_name = type(block).__name__.lower()
    router_name = type(router).__name__.lower()
    has_experts = hasattr(block, "experts") or hasattr(block, "routed_experts")
    looks_moe = (
        has_experts
        or "moe" in block_name
        or "router" in router_name
        or "gating" in router_name
        or hasattr(router, "num_experts")
        or hasattr(block, "num_experts")
    )
    if not looks_moe:
        return None

    # Infer num_experts
    n_experts = 0
    for candidate in (
        getattr(router, "num_experts", None),
        getattr(router, "n_routed_experts", None),
        getattr(router, "out_features", None),
        getattr(block, "num_experts", None),
        getattr(block, "num_local_experts", None),
        getattr(config, "num_experts", None),
        getattr(config, "num_local_experts", None),
        getattr(config, "n_routed_experts", None),
    ):
        if isinstance(candidate, int) and candidate > 0:
            n_experts = candidate
            break
    if n_experts == 0 and hasattr(router, "weight") and isinstance(router.weight, torch.Tensor):
        n_experts = int(router.weight.shape[0])
    if n_experts <= 0:
        return None

    # Infer top_k
    top_k = 0
    for candidate in (
        getattr(router, "top_k", None),
        getattr(block, "top_k", None),
        getattr(block, "num_experts_per_tok", None),
        getattr(config, "num_experts_per_tok", None),
        getattr(config, "top_k", None),
    ):
        if isinstance(candidate, int) and candidate > 0:
            top_k = candidate
            break
    if top_k <= 0:
        top_k = min(2, n_experts)
    top_k = min(top_k, n_experts)

    model_type = str(getattr(config, "model_type", "") or "").lower()
    arch_hint = f"{model_type} {block_name} {router_name}"

    norm_topk_prob: bool | None = None
    for obj in (router, block, config):
        if obj is None:
            continue
        val = getattr(obj, "norm_topk_prob", None)
        if isinstance(val, bool):
            norm_topk_prob = val
            break
        val_norm = getattr(obj, "moe_normalize_expert_weights", None)
        if isinstance(val_norm, bool):
            norm_topk_prob = val_norm
            break
        if isinstance(val_norm, (int, float)) and val_norm != 0:
            norm_topk_prob = True
            break
    if norm_topk_prob is None:
        known_renorm = ("mixtral", "granitemoe", "granite_moe", "granitemoehybrid", "arctic", "dbrx")
        norm_topk_prob = any(tag in arch_hint for tag in known_renorm)

    scoring_func: str | None = None
    for obj in (router, block, config):
        if obj is None:
            continue
        sf = getattr(obj, "scoring_func", None)
        if isinstance(sf, str) and sf.strip():
            scoring_func = sf.strip().lower()
            break
    if scoring_func is None:
        has_bias = getattr(router, "e_score_correction_bias", None) is not None
        known_sigmoid = ("deepseek_v3", "deepseekv3", "glm4_moe", "glm4moe", "llama4")
        if has_bias or any(tag in arch_hint for tag in known_sigmoid):
            scoring_func = "sigmoid"
        else:
            scoring_func = "softmax"

    routed_scaling_factor = 1.0
    for obj in (router, block, config):
        if obj is None:
            continue
        rsf = getattr(obj, "routed_scaling_factor", None)
        if isinstance(rsf, (int, float)) and not isinstance(rsf, bool) and math.isfinite(rsf) and rsf > 0:
            routed_scaling_factor = float(rsf)
            break

    n_group = 1
    for obj in (router, block, config):
        if obj is None:
            continue
        ng = getattr(obj, "n_group", None)
        if isinstance(ng, int) and not isinstance(ng, bool) and ng > 0:
            n_group = ng
            break

    topk_group = 1
    for obj in (router, block, config):
        if obj is None:
            continue
        tg = getattr(obj, "topk_group", None)
        if isinstance(tg, int) and not isinstance(tg, bool) and tg > 0:
            topk_group = tg
            break

    shared_expert = (
        getattr(block, "shared_expert", None)
        or getattr(block, "shared_experts", None)
        or getattr(block, "shared_mlp", None)
    )
    if not isinstance(shared_expert, nn.Module):
        shared_expert = None

    return MoELayerSpec(
        layer_idx=layer_idx,
        block=block,
        router=router,
        n_experts=n_experts,
        top_k=top_k,
        norm_topk_prob=norm_topk_prob,
        scoring_func=scoring_func,
        routed_scaling_factor=routed_scaling_factor,
        n_group=n_group,
        topk_group=topk_group,
        shared_expert=shared_expert,
    )


def find_mlp_down_proj(layer: nn.Module) -> nn.Module:
    """Locate the dense MLP output projection whose *input* is the gated neuron vector.

    For SwiGLU / GeGLU architectures (Qwen3, Llama, Gemma, Mistral, Phi3):
        mlp.down_proj receives `act_fn(gate_proj(x)) * up_proj(x)` -> exact neuron activations!
    For classic 2-layer MLPs (GPT-2):
        mlp.c_proj receives `act_fn(c_fc(x))`.
    """
    mlp = find_ffn_block(layer)
    for attr in ("down_proj", "c_proj", "dense_4h_to_h", "w2", "fc2"):
        proj = getattr(mlp, attr, None)
        if proj is not None:
            return proj

    raise ValueError(
        f"Could not find MLP output projection (down_proj/c_proj/w2/fc2) inside {type(mlp).__name__}"
    )


def _last_token_slice(t: torch.Tensor, expected_last_dim: int | None = None) -> torch.Tensor:
    """Extract the last sequence position's 1D vector on GPU without copying or syncing."""
    if t.ndim == 1:
        return t.detach()
    last_dim = expected_last_dim if (expected_last_dim and t.shape[-1] == expected_last_dim) else t.shape[-1]
    return t.reshape(-1, last_dim)[-1].detach()


class TransformerHookBank:
    """Attaches lightweight GPU-only hooks across every layer of a dense or MoE causal LM."""

    def __init__(self, model: nn.Module, ema_decay: float = 0.92) -> None:
        self.model = model
        self.layers = find_transformer_layers(model)
        self.n_layers = len(self.layers)
        self.ema_decay = ema_decay

        cfg = getattr(self.model, "config", None)
        self.moe_specs: dict[int, MoELayerSpec] = {}
        for idx, layer in enumerate(self.layers):
            spec = find_moe_spec(layer, idx, cfg)
            if spec is not None:
                self.moe_specs[idx] = spec

        self.moe_layers: list[int] = sorted(self.moe_specs.keys())
        self.is_moe: bool = len(self.moe_layers) > 0
        if self.is_moe:
            first_spec = self.moe_specs[self.moe_layers[0]]
            self.n_experts: int = first_spec.n_experts
            self.moe_top_k: int = first_spec.top_k
            self.norm_topk_prob: bool = first_spec.norm_topk_prob
            self.scoring_func: str = first_spec.scoring_func
            self.routed_scaling_factor: float = first_spec.routed_scaling_factor
            self.n_group: int = first_spec.n_group
            self.topk_group: int = first_spec.topk_group
            self.has_shared_expert: bool = any(
                s.shared_expert is not None for s in self.moe_specs.values()
            )
        else:
            self.n_experts = 0
            self.moe_top_k = 0
            self.norm_topk_prob = False
            self.scoring_func = "softmax"
            self.routed_scaling_factor = 1.0
            self.n_group = 1
            self.topk_group = 1
            self.has_shared_expert = False

        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._mlp_buf: list[torch.Tensor | None] = [None] * self.n_layers
        self._res_buf: list[torch.Tensor | None] = [None] * self.n_layers

        # MoE router buffers (last-token slices on GPU)
        self._router_logits_buf: list[torch.Tensor | None] = [None] * self.n_layers
        self._router_weights_buf: list[torch.Tensor | None] = [None] * self.n_layers
        self._router_indices_buf: list[torch.Tensor | None] = [None] * self.n_layers
        self._shared_norm_buf: list[torch.Tensor | None] = [None] * self.n_layers

        # Running EMA stats per source, allocated lazily on the active device in fp32
        self._ema_mean: dict[str, torch.Tensor] = {}
        self._ema_var: dict[str, torch.Tensor] = {}
        self._ema_steps: dict[str, int] = {"mlp": 0, "residual": 0}

        # Running MoE session telemetry on-device
        self._prev_expert_mask: torch.Tensor | None = None
        self._expert_counts: torch.Tensor | None = None
        self._moe_steps: int = 0

        # Active live steering snapshot (immutable, swapped atomically between steps)
        self._steering: SteeringSnapshot = EMPTY_STEERING

        # Optional plug-in Sparse Autoencoder (SAE) + concept-level steering
        self._sae: Any | None = None
        self._sae_steering: Any | None = None

        self.final_norm: nn.Module | None = find_final_norm(model)
        self.lm_head: nn.Module | None = find_lm_head(model)
        self.has_final_norm: bool = self.final_norm is not None
        self.has_logit_lens: bool = self.lm_head is not None
        if self.lm_head is not None and self.final_norm is None:
            logger.warning(
                "Final normalization module not found on %s; Logit Lens will project "
                "unnormalized residual states into lm_head.",
                type(model).__name__,
            )

        self.hidden_dim = self._infer_hidden_dim()
        self.mlp_dim = self._infer_mlp_dim()
        self._register_hooks()

    def set_sae(self, sae: Any | None, sae_steering: Any | None = None) -> None:
        """Attach (or replace) a Sparse Autoencoder and optional concept-steering manager."""
        self._sae = sae
        if sae_steering is not None:
            self._sae_steering = sae_steering

    def set_sae_steering(self, sae_steering: Any | None) -> None:
        """Attach or update the live SAE concept-steering manager."""
        self._sae_steering = sae_steering

    def clear_sae(self) -> None:
        """Detach any active Sparse Autoencoder."""
        self._sae = None
        self._sae_steering = None

    def _apply_sae_steering_tensor(
        self,
        tensor: torch.Tensor,
        target: str,
        layer_idx: int,
    ) -> tuple[torch.Tensor, bool]:
        """Inject concept-level SAE decoder steering vectors into the hooked layer's last token."""
        sae = self._sae
        mgr = self._sae_steering
        if sae is None or mgr is None:
            return tensor, False
        if sae.hook_target != target or sae.layer != layer_idx:
            return tensor, False
        entries = mgr.snapshot()
        if not entries:
            return tensor, False

        last_vec = tensor[0, -1, :].detach() if tensor.ndim == 3 else tensor[-1, :].detach()
        delta = sae.compute_steering_delta(entries, last_vec)
        if delta is None:
            return tensor, False

        out = tensor.clone()
        if out.ndim == 3:
            out[0, -1, :] = out[0, -1, :] + delta
        elif out.ndim == 2:
            out[-1, :] = out[-1, :] + delta
        return out, True

    def set_steering(self, snapshot: SteeringSnapshot | None) -> None:
        """Install an immutable compiled steering snapshot for subsequent forward passes."""
        self._steering = snapshot if snapshot is not None else EMPTY_STEERING

    def clear_steering(self) -> None:
        """Remove all active steering interventions from hooks."""
        self._steering = EMPTY_STEERING

    def _apply_steering_tensor(
        self,
        tensor: torch.Tensor,
        target: str,
        layer_idx: int,
    ) -> tuple[torch.Tensor, bool]:
        """Apply active excite/suppress/ablate steering to a layer activation tensor."""
        snap = self._steering
        if snap.is_empty:
            return tensor, False
        spec = snap.by_target.get(target, {}).get(layer_idx)
        if spec is None:
            return tensor, False

        n_dim = int(tensor.shape[-1])
        out = tensor.clone()

        if spec.add_idx.size > 0:
            valid = spec.add_idx < n_dim
            add_idx_np = spec.add_idx[valid]
            add_sig_np = spec.add_sigma[valid]
            if add_idx_np.size > 0:
                idx_t = torch.as_tensor(add_idx_np, dtype=torch.long, device=out.device)
                sig_t = torch.as_tensor(add_sig_np, dtype=torch.float32, device=out.device)
                ema_var = self._ema_var.get(target)
                if (
                    ema_var is not None
                    and layer_idx < ema_var.shape[0]
                    and ema_var.shape[1] == n_dim
                ):
                    ref_scale = torch.sqrt(ema_var[layer_idx, idx_t].clamp_min(1e-4)).to(
                        device=out.device, dtype=torch.float32
                    )
                    delta = (sig_t * ref_scale).to(dtype=out.dtype)
                else:
                    last_slice = out.reshape(-1, n_dim)[-1].float()
                    layer_std = float(last_slice.std().item()) if last_slice.numel() > 1 else 1.0
                    if not math.isfinite(layer_std) or layer_std < 0.05:
                        layer_std = 0.25
                    delta = (sig_t * layer_std).to(dtype=out.dtype)

                if out.ndim == 3:
                    out[:, :, idx_t] = out[:, :, idx_t] + delta
                elif out.ndim == 2:
                    out[:, idx_t] = out[:, idx_t] + delta
                else:
                    out[idx_t] = out[idx_t] + delta

        if spec.ablate_idx.size > 0:
            valid_ab = spec.ablate_idx < n_dim
            ab_idx_np = spec.ablate_idx[valid_ab]
            if ab_idx_np.size > 0:
                ab_t = torch.as_tensor(ab_idx_np, dtype=torch.long, device=out.device)
                if out.ndim == 3:
                    out[:, :, ab_t] = 0
                elif out.ndim == 2:
                    out[:, ab_t] = 0
                else:
                    out[ab_t] = 0

        return out, True

    def _infer_mlp_dim(self) -> int:
        if self.is_moe:
            # For MoE models, `mlp` captures the routed MoE block output [hidden_dim]
            # (cleanly handles 128 experts + 4-bit quantization + hybrid dense/MoE layers).
            return self.hidden_dim

        cfg = getattr(self.model, "config", None)
        for attr in ("intermediate_size", "n_inner", "ffn_dim"):
            val = getattr(cfg, attr, None)
            if isinstance(val, int) and val > 0:
                return val
        proj = find_mlp_down_proj(self.layers[0])
        if hasattr(proj, "in_features"):
            return int(proj.in_features)
        if hasattr(proj, "weight"):
            return int(proj.weight.shape[-1])
        return 0

    def _infer_hidden_dim(self) -> int:
        cfg = getattr(self.model, "config", None)
        for attr in ("hidden_size", "n_embd", "d_model"):
            val = getattr(cfg, attr, None)
            if isinstance(val, int) and val > 0:
                return val
        return 0

    def _register_hooks(self) -> None:
        for idx, layer in enumerate(self.layers):
            def _make_layer_post_hook(layer_idx: int):
                def _hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
                    is_seq = isinstance(output, (tuple, list))
                    hidden = output[0] if is_seq else output
                    if isinstance(hidden, torch.Tensor) and hidden.ndim >= 2:
                        steered, changed = self._apply_steering_tensor(hidden, "residual", layer_idx)
                        steered, sae_changed = self._apply_sae_steering_tensor(
                            steered, "residual", layer_idx
                        )
                        changed = changed or sae_changed
                        self._res_buf[layer_idx] = steered[0, -1, :].detach()
                        if changed:
                            if isinstance(output, tuple):
                                return (steered, *output[1:])
                            if isinstance(output, list):
                                return [steered, *output[1:]]
                            return steered
                    return None

                return _hook

            self._handles.append(layer.register_forward_hook(_make_layer_post_hook(idx)))

            if not self.is_moe:
                # Dense transformer path: exact SwiGLU / MLP gated neuron vector entering down_proj
                down_proj = find_mlp_down_proj(layer)

                def _make_mlp_pre_hook(layer_idx: int):
                    def _hook(_module: nn.Module, inputs: tuple[Any, ...]) -> Any:
                        if not inputs:
                            return None
                        x = inputs[0]
                        if isinstance(x, torch.Tensor) and x.ndim >= 2:
                            steered, changed = self._apply_steering_tensor(x, "mlp", layer_idx)
                            steered, sae_changed = self._apply_sae_steering_tensor(
                                steered, "mlp", layer_idx
                            )
                            changed = changed or sae_changed
                            self._mlp_buf[layer_idx] = steered[0, -1, :].detach()
                            if changed:
                                return (steered, *inputs[1:])
                        return None

                    return _hook

                self._handles.append(down_proj.register_forward_pre_hook(_make_mlp_pre_hook(idx)))
            else:
                # MoE transformer path: hook FFN/MoE block output [hidden_dim] for active-expert delta
                ffn_block = find_ffn_block(layer)

                def _make_ffn_post_hook(layer_idx: int):
                    def _hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
                        is_seq = isinstance(output, (tuple, list))
                        hidden = output[0] if is_seq else output
                        if isinstance(hidden, torch.Tensor) and hidden.ndim >= 2:
                            steered, changed = self._apply_steering_tensor(hidden, "mlp", layer_idx)
                            self._mlp_buf[layer_idx] = _last_token_slice(steered, self.hidden_dim)
                            if changed:
                                if isinstance(output, tuple):
                                    return (steered, *output[1:])
                                if isinstance(output, list):
                                    return [steered, *output[1:]]
                                return steered
                        return None

                    return _hook

                self._handles.append(ffn_block.register_forward_hook(_make_ffn_post_hook(idx)))

                spec = self.moe_specs.get(idx)
                if spec is not None:
                    def _make_router_post_hook(layer_idx: int, n_exp: int, k: int):
                        def _hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
                            if isinstance(output, torch.Tensor):
                                self._router_logits_buf[layer_idx] = _last_token_slice(output, n_exp)
                                self._router_weights_buf[layer_idx] = None
                                self._router_indices_buf[layer_idx] = None
                                return

                            if isinstance(output, (tuple, list)):
                                logits_t: torch.Tensor | None = None
                                weights_t: torch.Tensor | None = None
                                indices_t: torch.Tensor | None = None
                                for elem in output:
                                    if not isinstance(elem, torch.Tensor):
                                        continue
                                    last_d = elem.shape[-1] if elem.ndim >= 1 else 0
                                    if elem.dtype in (torch.int64, torch.int32, torch.int16, torch.uint8):
                                        # Require ndim >= 2 so 1D dispatch/sort-index tuples (e.g. GraniteMoeTopKGating)
                                        # on single-token decode are not misidentified as [T, K] expert indices.
                                        if indices_t is None and elem.ndim >= 2 and last_d == k:
                                            indices_t = _last_token_slice(elem, k)
                                    elif elem.is_floating_point() and logits_t is None and last_d == n_exp:
                                        logits_t = _last_token_slice(elem, n_exp)
                                    elif elem.is_floating_point() and weights_t is None and elem.ndim >= 2 and last_d == k:
                                        weights_t = _last_token_slice(elem, k)

                                # Fallback when n_exp == k
                                if (
                                    logits_t is None
                                    and len(output) >= 1
                                    and isinstance(output[0], torch.Tensor)
                                    and output[0].is_floating_point()
                                    and output[0].ndim >= 1
                                    and output[0].shape[-1] == n_exp
                                ):
                                    logits_t = _last_token_slice(output[0], n_exp)

                                self._router_logits_buf[layer_idx] = logits_t
                                self._router_weights_buf[layer_idx] = weights_t
                                self._router_indices_buf[layer_idx] = indices_t

                        return _hook

                    self._handles.append(
                        spec.router.register_forward_hook(
                            _make_router_post_hook(idx, spec.n_experts, spec.top_k)
                        )
                    )

                    if spec.shared_expert is not None:
                        def _make_shared_post_hook(layer_idx: int):
                            def _hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
                                hidden = output[0] if isinstance(output, (tuple, list)) else output
                                if isinstance(hidden, torch.Tensor) and hidden.ndim >= 2:
                                    vec = _last_token_slice(hidden, self.hidden_dim).float()
                                    self._shared_norm_buf[layer_idx] = torch.linalg.vector_norm(vec)

                            return _hook

                        self._handles.append(
                            spec.shared_expert.register_forward_hook(_make_shared_post_hook(idx))
                        )

    def reset_ema(self) -> None:
        """Reset running per-neuron baselines and MoE/SAE session counters (e.g. on new prompt)."""
        self._ema_mean.clear()
        self._ema_var.clear()
        self._ema_steps = {"mlp": 0, "residual": 0}
        self._prev_expert_mask = None
        self._expert_counts = None
        self._moe_steps = 0
        if self._sae is not None and callable(getattr(self._sae, "reset_session", None)):
            self._sae.reset_session()

    def clear_step(self) -> None:
        """Drop references to the previous token's activation tensors."""
        for i in range(self.n_layers):
            self._mlp_buf[i] = None
            self._res_buf[i] = None
            self._router_logits_buf[i] = None
            self._router_weights_buf[i] = None
            self._router_indices_buf[i] = None
            self._shared_norm_buf[i] = None

    def remove(self) -> None:
        """Detach all PyTorch hooks and drop module/tensor references so VRAM can be freed."""
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.clear_step()
        self.reset_ema()
        self.clear_steering()
        self.clear_sae()
        self.model = None  # type: ignore[assignment]
        self.layers = []
        self.moe_specs.clear()
        self.final_norm = None
        self.lm_head = None

    @staticmethod
    def _stack_to_device(tensors: list[torch.Tensor]) -> torch.Tensor:
        """Stack layer tensors onto a common device (zero-copy when already colocated)."""
        dev = tensors[0].device
        aligned = [t if t.device == dev else t.to(dev) for t in tensors]
        return torch.stack(aligned, dim=0)

    @torch.no_grad()
    def _collect_moe_gpu(self, target_dev: torch.device) -> tuple[np.ndarray, dict[str, Any]]:
        """Process all captured MoE router tensors on GPU and transfer once to CPU."""
        n_layers = self.n_layers
        n_exp = self.n_experts
        top_k = self.moe_top_k

        logits_list: list[torch.Tensor] = []
        moe_mask_list: list[bool] = []
        have_direct_topk = True

        zero_logits = torch.zeros(n_exp, dtype=torch.float32, device=target_dev)
        for i in range(n_layers):
            lt = self._router_logits_buf[i]
            if lt is not None:
                logits_list.append(lt.to(target_dev, dtype=torch.float32))
                moe_mask_list.append(True)
                if self._router_indices_buf[i] is None or self._router_weights_buf[i] is None:
                    have_direct_topk = False
            else:
                logits_list.append(zero_logits)
                moe_mask_list.append(False)

        if not any(moe_mask_list):
            raise RuntimeError("MoE model detected, but no router activations were captured during forward.")

        moe_mask = torch.tensor(moe_mask_list, dtype=torch.bool, device=target_dev)  # [L]
        moe_mask_f = moe_mask.unsqueeze(-1).float()  # [L, 1]
        logits = torch.stack(logits_list, dim=0)  # [L, E] float32

        if self.scoring_func == "sigmoid":
            scores = torch.sigmoid(logits) * moe_mask_f  # [L, E] in [0, 1]
            probs = (scores / scores.sum(dim=-1, keepdim=True).clamp_min(1e-9)) * moe_mask_f
        else:
            probs = torch.softmax(logits, dim=-1) * moe_mask_f  # [L, E] float32
            scores = probs

        router_u8_gpu = torch.clamp(torch.round(probs * 255.0), 0, 255).to(torch.uint8)

        if have_direct_topk:
            zero_idx = torch.zeros(top_k, dtype=torch.long, device=target_dev)
            zero_w = torch.zeros(top_k, dtype=torch.float32, device=target_dev)
            idx_list = [
                self._router_indices_buf[i].to(target_dev, dtype=torch.long)
                if moe_mask_list[i] and self._router_indices_buf[i] is not None
                else zero_idx
                for i in range(n_layers)
            ]
            w_list = [
                self._router_weights_buf[i].to(target_dev, dtype=torch.float32)
                if moe_mask_list[i] and self._router_weights_buf[i] is not None
                else zero_w
                for i in range(n_layers)
            ]
            topk_indices = torch.stack(idx_list, dim=0)  # [L, K]
            topk_weights = torch.stack(w_list, dim=0) * moe_mask_f  # [L, K]
        elif self.scoring_func == "sigmoid":
            scores_for_choice = scores.clone()
            for i in range(n_layers):
                if not moe_mask_list[i] or i not in self.moe_specs:
                    continue
                bias = getattr(self.moe_specs[i].router, "e_score_correction_bias", None)
                if isinstance(bias, torch.Tensor) and bias.numel() == n_exp:
                    scores_for_choice[i] = scores_for_choice[i] + bias.detach().to(
                        target_dev, dtype=torch.float32
                    ).reshape(n_exp)

            if self.n_group > 1 and self.topk_group < self.n_group and n_exp % self.n_group == 0:
                group_size = n_exp // self.n_group
                grouped = scores_for_choice.view(n_layers, self.n_group, group_size)
                k_grp = min(2, group_size)
                group_scores = grouped.topk(k=k_grp, dim=-1).values.sum(dim=-1)  # [L, n_group]
                group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False).indices
                group_mask = torch.zeros((n_layers, self.n_group), dtype=torch.bool, device=target_dev)
                group_mask.scatter_(1, group_idx, True)
                score_mask = group_mask.unsqueeze(-1).expand(-1, -1, group_size).reshape(n_layers, n_exp)
                scores_for_choice = scores_for_choice.masked_fill(~score_mask, float("-inf"))

            topk_indices = torch.topk(scores_for_choice, k=top_k, dim=-1).indices
            topk_weights = torch.gather(scores, 1, topk_indices)
            if self.norm_topk_prob:
                denom = topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)
                topk_weights = topk_weights / denom
            if self.routed_scaling_factor != 1.0:
                topk_weights = topk_weights * float(self.routed_scaling_factor)
            topk_weights = topk_weights * moe_mask_f
        else:
            topk_weights, topk_indices = torch.topk(probs, k=top_k, dim=-1)
            if self.norm_topk_prob:
                denom = topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)
                topk_weights = topk_weights / denom
            if self.routed_scaling_factor != 1.0:
                topk_weights = topk_weights * float(self.routed_scaling_factor)
            topk_weights = topk_weights * moe_mask_f

        # Sort each layer's Top-K experts descending by weight so rank 0 is always dominant
        order = torch.argsort(topk_weights, dim=-1, descending=True)
        topk_weights = torch.gather(topk_weights, 1, order)
        topk_indices = torch.gather(topk_indices, 1, order)

        # Normalized per-layer router entropy H_l in [0, 1]
        max_ent = math.log(max(2, n_exp))
        raw_ent = -(probs * torch.log(probs.clamp_min(1e-9))).sum(dim=-1)
        layer_entropy = (raw_ent / max_ent).clamp(0.0, 1.0) * moe_mask.float()

        # Per-layer Jaccard turnover vs. previous token in [0, 1]
        cur_mask = torch.zeros((n_layers, n_exp), dtype=torch.bool, device=target_dev)
        valid_indices = topk_indices.clamp(0, n_exp - 1)
        cur_mask.scatter_(1, valid_indices, moe_mask.unsqueeze(-1).expand(-1, top_k))

        if self._prev_expert_mask is None or self._prev_expert_mask.shape != cur_mask.shape:
            layer_turnover = torch.zeros(n_layers, dtype=torch.float32, device=target_dev)
        else:
            prev = self._prev_expert_mask.to(target_dev)
            inter = (cur_mask & prev).sum(dim=-1).float()
            union = (cur_mask | prev).sum(dim=-1).float().clamp_min(1.0)
            layer_turnover = (1.0 - inter / union) * moe_mask.float()
        self._prev_expert_mask = cur_mask

        # Cumulative session expert usage counts on GPU
        if self._expert_counts is None or self._expert_counts.shape != cur_mask.shape:
            self._expert_counts = torch.zeros((n_layers, n_exp), dtype=torch.int32, device=target_dev)
        self._expert_counts = self._expert_counts.to(target_dev) + cur_mask.to(torch.int32)
        self._moe_steps += 1

        flat_counts = self._expert_counts.reshape(-1)
        hot_k = min(16, flat_counts.numel())
        hot_vals, hot_flat_idx = torch.topk(flat_counts, k=hot_k)

        # Optional shared expert norms
        shared_norms_cpu: list[float] | None = None
        if self.has_shared_expert and any(t is not None for t in self._shared_norm_buf):
            sn = torch.stack(
                [
                    t.to(target_dev, dtype=torch.float32) if t is not None else torch.tensor(0.0, device=target_dev)
                    for t in self._shared_norm_buf
                ]
            )
            shared_norms_cpu = [round(float(x), 3) for x in sn.cpu().tolist()]

        # Batched GPU -> CPU copy for MoE telemetry
        router_u8 = router_u8_gpu.cpu().numpy()
        topk_idx_cpu = topk_indices.cpu().tolist()
        topk_w_cpu = topk_weights.cpu().tolist()
        ent_cpu = layer_entropy.cpu().tolist()
        turn_cpu = layer_turnover.cpu().tolist()
        hot_vals_cpu = hot_vals.cpu().tolist()
        hot_idx_cpu = hot_flat_idx.cpu().tolist()

        active_layers = [i for i, m in enumerate(moe_mask_list) if m]
        active_layer_count = max(1, len(active_layers))
        mean_entropy = sum(ent_cpu[i] for i in active_layers) / active_layer_count
        mean_turnover = sum(turn_cpu[i] for i in active_layers) / active_layer_count

        hot_experts = []
        for fi, cnt in zip(hot_idx_cpu, hot_vals_cpu):
            if cnt <= 0:
                continue
            li = int(fi // n_exp)
            ei = int(fi % n_exp)
            hot_experts.append(
                {
                    "layer": li,
                    "expert": ei,
                    "count": int(cnt),
                    "pct": round(100.0 * float(cnt) / max(1, self._moe_steps), 1),
                }
            )

        moe_meta: dict[str, Any] = {
            "n_experts": n_exp,
            "top_k": top_k,
            "topk_indices": [
                [int(e) for e in topk_idx_cpu[i]] if moe_mask_list[i] else []
                for i in range(n_layers)
            ],
            "topk_weights": [
                [round(float(w), 4) for w in topk_w_cpu[i]] if moe_mask_list[i] else []
                for i in range(n_layers)
            ],
            "layer_entropy": [round(float(x), 4) for x in ent_cpu],
            "layer_turnover": [round(float(x), 4) for x in turn_cpu],
            "mean_entropy": round(float(mean_entropy), 4),
            "mean_turnover": round(float(mean_turnover), 4),
            "hot_experts": hot_experts,
            "session_tokens": self._moe_steps,
            "has_shared_expert": self.has_shared_expert,
            "moe_layers": self.moe_layers,
            "scoring_func": self.scoring_func,
            "routed_scaling_factor": round(float(self.routed_scaling_factor), 4),
        }
        if shared_norms_cpu is not None:
            moe_meta["shared_expert_norms"] = shared_norms_cpu

        return router_u8, moe_meta

    @torch.no_grad()
    def _collect_logit_lens_gpu(
        self,
        top_k: int = 5,
        chunk_size: int = 16,
        final_logits: torch.Tensor | None = None,
    ) -> dict[str, Any] | None:
        """Project each layer's captured residual stream through final norm + lm_head.

        Processes layers in reverse chunks so the final layer's distribution is obtained
        first without duplicating its projection, keeping peak VRAM low (~10 MB even at
        152k vocab) and doing a single batched GPU->CPU transfer at the end.
        """
        if self.lm_head is None:
            return None
        if any(t is None for t in self._res_buf):
            return None

        res_stack = self._stack_to_device([t for t in self._res_buf if t is not None])  # [L, D]
        n_layers = int(res_stack.shape[0])

        cfg = getattr(self.model, "config", None)
        logits_scaling = getattr(cfg, "logits_scaling", None)
        softcap = getattr(cfg, "final_logit_softcapping", None)

        fl_tensor: torch.Tensor | None = None
        if final_logits is not None:
            fl_tensor = final_logits.detach().float()
            if fl_tensor.ndim == 1:
                fl_tensor = fl_tensor.unsqueeze(0)
            else:
                fl_tensor = fl_tensor.reshape(-1, fl_tensor.shape[-1])[-1:]

        chunks: list[tuple[int, int]] = [
            (start, min(start + chunk_size, n_layers))
            for start in range(0, n_layers, max(1, chunk_size))
        ]
        n_chunks = len(chunks)

        topk_ids_chunks: list[torch.Tensor | None] = [None] * n_chunks
        topk_probs_chunks: list[torch.Tensor | None] = [None] * n_chunks
        entropy_chunks: list[torch.Tensor | None] = [None] * n_chunks
        target_prob_chunks: list[torch.Tensor | None] = [None] * n_chunks
        target_rank_chunks: list[torch.Tensor | None] = [None] * n_chunks
        kl_chunks: list[torch.Tensor | None] = [None] * n_chunks

        p_final: torch.Tensor | None = None
        log_p_final: torch.Tensor | None = None
        target_id_tensor: torch.Tensor | None = None
        max_ent = 1.0

        # Iterate from last chunk to first so layer L-1 defines p_final & target_id
        for c_idx in range(n_chunks - 1, -1, -1):
            start, end = chunks[c_idx]
            if fl_tensor is not None and end == n_layers:
                if end - start == 1:
                    logits = fl_tensor
                else:
                    h = res_stack[start : end - 1]
                    if self.final_norm is not None:
                        h = _align_for_module(h, self.final_norm)
                        h = self.final_norm(h)
                    h = _align_for_module(h, self.lm_head)
                    proj_logits = self.lm_head(h).float()
                    if isinstance(logits_scaling, (int, float)) and logits_scaling not in (0, 1, 1.0):
                        proj_logits = proj_logits / float(logits_scaling)
                    if isinstance(softcap, (int, float)) and softcap > 0:
                        proj_logits = torch.tanh(proj_logits / float(softcap)) * float(softcap)
                    logits = torch.cat([proj_logits, fl_tensor.to(proj_logits.device)], dim=0)
            else:
                h = res_stack[start:end]
                if self.final_norm is not None:
                    h = _align_for_module(h, self.final_norm)
                    h = self.final_norm(h)
                h = _align_for_module(h, self.lm_head)
                logits = self.lm_head(h).float()  # [C, V]
                if isinstance(logits_scaling, (int, float)) and logits_scaling not in (0, 1, 1.0):
                    logits = logits / float(logits_scaling)
                if isinstance(softcap, (int, float)) and softcap > 0:
                    logits = torch.tanh(logits / float(softcap)) * float(softcap)

            vocab_size = int(logits.shape[-1])
            k = min(max(1, top_k), vocab_size)
            log_probs = torch.log_softmax(logits, dim=-1)
            probs = torch.softmax(logits, dim=-1)

            tk_probs, tk_ids = torch.topk(probs, k=k, dim=-1)

            if p_final is None:
                p_final = probs[-1]
                log_p_final = log_probs[-1]
                target_id_tensor = tk_ids[-1, 0]
                max_ent = math.log(max(2, vocab_size))
            elif p_final.device != logits.device:
                p_final = p_final.to(logits.device)
                log_p_final = log_p_final.to(logits.device)
                target_id_tensor = target_id_tensor.to(logits.device)

            safe_log_p = log_probs.clamp_min(-100.0)
            ent = -(probs * safe_log_p).sum(dim=-1) / max_ent
            ent = ent.clamp(0.0, 1.0)

            assert target_id_tensor is not None and p_final is not None and log_p_final is not None
            t_prob = probs[:, target_id_tensor]
            t_logit = logits[:, target_id_tensor].unsqueeze(-1)
            t_rank = (logits > t_logit).sum(dim=-1) + 1

            kl = (p_final * (log_p_final.clamp_min(-100.0) - safe_log_p)).sum(dim=-1).clamp_min(0.0)

            topk_ids_chunks[c_idx] = tk_ids
            topk_probs_chunks[c_idx] = tk_probs
            entropy_chunks[c_idx] = ent
            target_prob_chunks[c_idx] = t_prob
            target_rank_chunks[c_idx] = t_rank
            kl_chunks[c_idx] = kl

        def _cat_aligned(parts: list[torch.Tensor | None]) -> torch.Tensor:
            valid = [c for c in parts if c is not None]
            dev = valid[0].device
            return torch.cat([c if c.device == dev else c.to(dev) for c in valid], dim=0)

        topk_ids_all = _cat_aligned(topk_ids_chunks)
        topk_probs_all = _cat_aligned(topk_probs_chunks)
        entropy_all = _cat_aligned(entropy_chunks)
        target_prob_all = _cat_aligned(target_prob_chunks)
        target_rank_all = _cat_aligned(target_rank_chunks)
        kl_all = _cat_aligned(kl_chunks)

        # Batched GPU -> CPU transfer
        topk_ids_cpu = topk_ids_all.cpu().tolist()
        topk_probs_cpu = topk_probs_all.cpu().tolist()
        entropy_cpu = entropy_all.cpu().tolist()
        target_prob_cpu = target_prob_all.cpu().tolist()
        target_rank_cpu = target_rank_all.cpu().tolist()
        kl_cpu = kl_all.cpu().tolist()

        target_id = int(topk_ids_cpu[-1][0])
        crystallize_layer = n_layers - 1
        for li in range(n_layers - 1, -1, -1):
            if int(topk_ids_cpu[li][0]) == target_id:
                crystallize_layer = li
            else:
                break

        return {
            "target_id": target_id,
            "crystallize_layer": crystallize_layer,
            "has_final_norm": self.final_norm is not None,
            "topk_ids": [[int(tid) for tid in row] for row in topk_ids_cpu],
            "topk_probs": [[round(float(p), 4) for p in row] for row in topk_probs_cpu],
            "target_probs": [round(float(p), 4) for p in target_prob_cpu],
            "target_ranks": [int(r) for r in target_rank_cpu],
            "entropy": [round(float(h), 4) for h in entropy_cpu],
            "kl_to_final": [round(float(k), 3) for k in kl_cpu],
        }

    @torch.no_grad()
    def collect(
        self,
        source: ActivationSource = "mlp",
        norm_mode: NormMode = "delta",
        top_k: int = 12,
        logit_lens: bool = False,
        lens_top_k: int = 5,
        final_logits: torch.Tensor | None = None,
    ) -> CollectedActivations:
        """Stack captured GPU slices, normalize, quantize to uint8, and transfer once."""
        # When viewing MoE experts or Logit Lens in the UI, keep residual stream flowing cleanly in neurons_u8
        effective_source = "mlp" if source == "mlp" else "residual"
        buf = self._mlp_buf if effective_source == "mlp" else self._res_buf
        if any(t is None for t in buf):
            missing = [i for i, t in enumerate(buf) if t is None]
            raise RuntimeError(
                f"Missing captured {effective_source} activations for layers: {missing[:5]}"
            )

        # Single stack on GPU -> float32 for accurate EMA / normalization
        raw = self._stack_to_device([t for t in buf if t is not None]).float()  # [L, D]
        n_layers, n_dim = raw.shape

        # Update running EMA baseline on GPU (freezing baselines on actively steered neurons)
        steered_layers = (
            self._steering.by_target.get(effective_source)
            if not self._steering.is_empty
            else None
        )
        step = self._ema_steps.get(effective_source, 0)
        if effective_source not in self._ema_mean or self._ema_mean[effective_source].shape != raw.shape:
            init_mean = raw.clone()
            layer_mean = raw.mean(dim=-1, keepdim=True)
            layer_var_1d = raw.var(dim=-1, keepdim=True).clamp_min(1e-4)
            layer_var = layer_var_1d.expand_as(raw).clone()
            if steered_layers:
                for l_idx, spec in steered_layers.items():
                    if 0 <= l_idx < n_layers and spec.all_idx.size > 0:
                        valid = spec.all_idx[spec.all_idx < n_dim]
                        if valid.size > 0:
                            idx_t = torch.as_tensor(valid, dtype=torch.long, device=raw.device)
                            mask = torch.ones(n_dim, dtype=torch.bool, device=raw.device)
                            mask[idx_t] = False
                            if int(mask.sum().item()) >= 2:
                                unsteered = raw[l_idx, mask]
                                u_mean = unsteered.mean()
                                u_var = unsteered.var().clamp_min(1e-4)
                                layer_mean[l_idx, 0] = u_mean
                                layer_var_1d[l_idx, 0] = u_var
                                layer_var[l_idx, :] = u_var
                                init_mean[l_idx, idx_t] = u_mean
                            else:
                                init_mean[l_idx, idx_t] = layer_mean[l_idx, 0]
            self._ema_mean[effective_source] = init_mean
            self._ema_var[effective_source] = layer_var
            self._ema_steps[effective_source] = 1
            z_scores = (raw - layer_mean) / torch.sqrt(layer_var_1d)
        else:
            mean = self._ema_mean[effective_source]
            var = self._ema_var[effective_source]
            diff = raw - mean
            std = torch.sqrt(var.clamp_min(1e-5))
            z_scores = diff / std

            decay = self.ema_decay if step > 4 else 0.75
            new_mean = decay * mean + (1.0 - decay) * raw
            new_var = decay * var + (1.0 - decay) * (diff * diff)
            if steered_layers:
                for l_idx, spec in steered_layers.items():
                    if 0 <= l_idx < n_layers and spec.all_idx.size > 0:
                        valid = spec.all_idx[spec.all_idx < n_dim]
                        if valid.size > 0:
                            idx_t = torch.as_tensor(valid, dtype=torch.long, device=raw.device)
                            new_mean[l_idx, idx_t] = mean[l_idx, idx_t]
                            new_var[l_idx, idx_t] = var[l_idx, idx_t]
            self._ema_mean[effective_source] = new_mean
            self._ema_var[effective_source] = new_var
            self._ema_steps[effective_source] = step + 1

        if norm_mode == "delta":
            normed = torch.tanh(z_scores / 3.0)
        else:
            layer_scale = raw.abs().mean(dim=-1, keepdim=True).clamp_min(1e-3) * 2.0
            normed = torch.tanh(torch.asinh(raw / layer_scale) / 2.2)

        quantized_gpu = torch.clamp(torch.round(normed * 127.0 + 128.0), 0, 255).to(torch.uint8)

        # Compute per-layer summary metrics on GPU before transferring
        l2_norms = torch.linalg.vector_norm(raw, dim=-1)  # [L]
        mean_abs = raw.abs().mean(dim=-1)                 # [L]
        peak_abs = raw.abs().amax(dim=-1)                 # [L]
        active_frac = (z_scores.abs() > 1.5).float().mean(dim=-1)  # [L]

        rank_metric = z_scores.abs() if norm_mode == "delta" else raw.abs()
        flat_metric = rank_metric.reshape(-1)
        k = min(top_k, flat_metric.numel())
        _top_vals, top_flat_idx = torch.topk(flat_metric, k=k)
        top_raw = raw.reshape(-1)[top_flat_idx]
        top_z = z_scores.reshape(-1)[top_flat_idx]

        # Batched transfer to CPU
        neurons_u8 = quantized_gpu.cpu().numpy()
        stats_cpu = torch.stack((l2_norms, mean_abs, peak_abs, active_frac), dim=-1).cpu().numpy()
        top_idx_cpu = top_flat_idx.cpu().numpy()
        top_raw_cpu = top_raw.cpu().numpy()
        top_z_cpu = top_z.cpu().numpy()

        layer_stats = [
            {
                "layer": i,
                "l2": round(float(stats_cpu[i, 0]), 3),
                "mean_abs": round(float(stats_cpu[i, 1]), 4),
                "peak": round(float(stats_cpu[i, 2]), 3),
                "active_pct": round(float(stats_cpu[i, 3]) * 100.0, 2),
            }
            for i in range(n_layers)
        ]

        top_neurons = []
        for flat_i, r_val, z_val in zip(top_idx_cpu, top_raw_cpu, top_z_cpu):
            l_idx = int(flat_i // n_dim)
            n_idx = int(flat_i % n_dim)
            top_neurons.append(
                {
                    "layer": l_idx,
                    "neuron": n_idx,
                    "raw": round(float(r_val), 3),
                    "z": round(float(z_val), 2),
                }
            )

        router_u8: np.ndarray | None = None
        moe_meta: dict[str, Any] | None = None
        if self.is_moe:
            router_u8, moe_meta = self._collect_moe_gpu(raw.device)

        logit_lens_meta: dict[str, Any] | None = None
        if logit_lens and self.has_logit_lens:
            logit_lens_meta = self._collect_logit_lens_gpu(
                top_k=lens_top_k,
                final_logits=final_logits,
            )

        sae_meta: dict[str, Any] | None = None
        if self._sae is not None:
            sae_layer = int(self._sae.layer)
            sae_buf = self._mlp_buf if self._sae.hook_target == "mlp" else self._res_buf
            if 0 <= sae_layer < len(sae_buf) and sae_buf[sae_layer] is not None:
                steer_sum = (
                    self._sae_steering.summary()
                    if self._sae_steering is not None
                    else None
                )
                sae_meta = self._sae.analyze_token(
                    sae_buf[sae_layer],
                    steering_summary=steer_sum,
                )

        return CollectedActivations(
            neurons_u8=neurons_u8,
            layer_stats=layer_stats,
            top_neurons=top_neurons,
            source=effective_source,
            norm_mode=norm_mode,
            router_u8=router_u8,
            moe=moe_meta,
            logit_lens=logit_lens_meta,
            sae=sae_meta,
        )
