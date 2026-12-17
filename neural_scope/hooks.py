"""PyTorch forward hooks for capturing live MLP & residual activations on GPU.

Design goals:
- Works automatically across Qwen3, Qwen2.5, Llama, Gemma, Mistral, Phi, and GPT-2.
- Zero per-layer GPU->CPU synchronization inside hooks: each hook stores a detached
  slice reference on-device, and `collect()` stacks, normalizes, quantizes to uint8,
  and performs ONE single `.cpu()` transfer per generated token.
- Maintains a per-neuron exponential moving average (EMA) and variance on-device so
  users can toggle between `delta` (z-score relative to baseline, filtering out static
  massive-activation columns) and `raw` (signed asinh compressed magnitude).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn

ActivationSource = Literal["mlp", "residual"]
NormMode = Literal["delta", "raw"]


@dataclass
class CollectedActivations:
    """Processed single-token activation snapshot ready for WebSocket streaming."""

    neurons_u8: np.ndarray  # (n_layers, n_neurons), uint8 centered at 128
    layer_stats: list[dict[str, float]]
    top_neurons: list[dict[str, Any]]
    source: ActivationSource
    norm_mode: NormMode


def find_transformer_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the decoder layer stack on standard Hugging Face causal LMs."""
    candidates = [
        ("model", "layers"),          # Qwen3, Qwen2, Llama, Gemma, Mistral, Phi3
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


def find_mlp_down_proj(layer: nn.Module) -> nn.Module:
    """Locate the MLP output projection whose *input* is the gated neuron vector.

    For SwiGLU / GeGLU architectures (Qwen3, Llama, Gemma, Mistral, Phi3):
        mlp.down_proj receives `act_fn(gate_proj(x)) * up_proj(x)` -> exact neuron activations!
    For classic 2-layer MLPs (GPT-2):
        mlp.c_proj receives `act_fn(c_fc(x))`.
    """
    mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
    if mlp is None:
        raise ValueError(f"Could not find MLP module inside layer {type(layer).__name__}")

    for attr in ("down_proj", "c_proj", "dense_4h_to_h", "w2", "fc2"):
        proj = getattr(mlp, attr, None)
        if proj is not None:
            return proj

    raise ValueError(
        f"Could not find MLP output projection (down_proj/c_proj/w2/fc2) inside {type(mlp).__name__}"
    )


class TransformerHookBank:
    """Attaches lightweight GPU-only hooks across every layer of a causal LM."""

    def __init__(self, model: nn.Module, ema_decay: float = 0.92) -> None:
        self.model = model
        self.layers = find_transformer_layers(model)
        self.n_layers = len(self.layers)
        self.ema_decay = ema_decay

        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._mlp_buf: list[torch.Tensor | None] = [None] * self.n_layers
        self._res_buf: list[torch.Tensor | None] = [None] * self.n_layers

        # Running EMA stats per source, allocated lazily on the active device in fp32
        self._ema_mean: dict[ActivationSource, torch.Tensor] = {}
        self._ema_var: dict[ActivationSource, torch.Tensor] = {}
        self._ema_steps: dict[ActivationSource, int] = {"mlp": 0, "residual": 0}

        self.mlp_dim = self._infer_mlp_dim()
        self.hidden_dim = self._infer_hidden_dim()
        self._register_hooks()

    def _infer_mlp_dim(self) -> int:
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
            down_proj = find_mlp_down_proj(layer)

            def _make_mlp_pre_hook(layer_idx: int):
                def _hook(_module: nn.Module, inputs: tuple[Any, ...]) -> None:
                    if not inputs:
                        return
                    x = inputs[0]
                    if isinstance(x, torch.Tensor) and x.ndim >= 2:
                        # Grab ONLY the last sequence position, staying on GPU
                        self._mlp_buf[layer_idx] = x[0, -1, :].detach()

                return _hook

            def _make_layer_post_hook(layer_idx: int):
                def _hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
                    hidden = output[0] if isinstance(output, (tuple, list)) else output
                    if isinstance(hidden, torch.Tensor) and hidden.ndim >= 2:
                        self._res_buf[layer_idx] = hidden[0, -1, :].detach()

                return _hook

            self._handles.append(down_proj.register_forward_pre_hook(_make_mlp_pre_hook(idx)))
            self._handles.append(layer.register_forward_hook(_make_layer_post_hook(idx)))

    def reset_ema(self) -> None:
        """Reset running per-neuron baselines (e.g. on new prompt)."""
        self._ema_mean.clear()
        self._ema_var.clear()
        self._ema_steps = {"mlp": 0, "residual": 0}

    def clear_step(self) -> None:
        """Drop references to the previous token's activation tensors."""
        for i in range(self.n_layers):
            self._mlp_buf[i] = None
            self._res_buf[i] = None

    def remove(self) -> None:
        """Detach all PyTorch hooks cleanly."""
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.clear_step()

    @torch.no_grad()
    def collect(
        self,
        source: ActivationSource = "mlp",
        norm_mode: NormMode = "delta",
        top_k: int = 12,
    ) -> CollectedActivations:
        """Stack captured GPU slices, normalize, quantize to uint8, and transfer once."""
        buf = self._mlp_buf if source == "mlp" else self._res_buf
        if any(t is None for t in buf):
            missing = [i for i, t in enumerate(buf) if t is None]
            raise RuntimeError(f"Missing captured {source} activations for layers: {missing[:5]}")

        # Single stack on GPU -> float32 for accurate EMA / normalization
        raw = torch.stack([t for t in buf if t is not None], dim=0).float()  # [L, D]
        n_layers, n_dim = raw.shape

        # Update running EMA baseline on GPU
        step = self._ema_steps[source]
        if source not in self._ema_mean or self._ema_mean[source].shape != raw.shape:
            self._ema_mean[source] = raw.clone()
            # Initialize variance with per-layer variance so step 0 is well-scaled
            layer_var = raw.var(dim=-1, keepdim=True).clamp_min(1e-4).expand_as(raw)
            self._ema_var[source] = layer_var.clone()
            self._ema_steps[source] = 1
            z_scores = (raw - raw.mean(dim=-1, keepdim=True)) / (
                raw.std(dim=-1, keepdim=True).clamp_min(1e-4)
            )
        else:
            mean = self._ema_mean[source]
            var = self._ema_var[source]
            diff = raw - mean
            std = torch.sqrt(var.clamp_min(1e-5))
            z_scores = diff / std

            decay = self.ema_decay if step > 4 else 0.75
            self._ema_mean[source] = decay * mean + (1.0 - decay) * raw
            self._ema_var[source] = decay * var + (1.0 - decay) * (diff * diff)
            self._ema_steps[source] = step + 1

        if norm_mode == "delta":
            # Map z-score in [-4.5, +4.5] smoothly through tanh -> [-1, +1]
            normed = torch.tanh(z_scores / 3.0)
        else:
            # Signed symmetric log compression normalized by per-layer median/std scale
            layer_scale = raw.abs().mean(dim=-1, keepdim=True).clamp_min(1e-3) * 2.0
            normed = torch.tanh(torch.asinh(raw / layer_scale) / 2.2)

        # Quantize [-1, +1] -> uint8 [0, 255] with 128 = 0
        quantized_gpu = torch.clamp(torch.round(normed * 127.0 + 128.0), 0, 255).to(torch.uint8)

        # Compute per-layer summary metrics on GPU before transferring
        l2_norms = torch.linalg.vector_norm(raw, dim=-1)  # [L]
        mean_abs = raw.abs().mean(dim=-1)                 # [L]
        peak_abs = raw.abs().amax(dim=-1)                 # [L]
        active_frac = (z_scores.abs() > 1.5).float().mean(dim=-1)  # [L]

        # Global top-K firing neurons (ranked by |z_score| in delta mode, or |raw| in raw mode)
        rank_metric = z_scores.abs() if norm_mode == "delta" else raw.abs()
        flat_metric = rank_metric.reshape(-1)
        k = min(top_k, flat_metric.numel())
        top_vals, top_flat_idx = torch.topk(flat_metric, k=k)
        top_raw = raw.reshape(-1)[top_flat_idx]
        top_z = z_scores.reshape(-1)[top_flat_idx]

        # ONE batched transfer to CPU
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

        return CollectedActivations(
            neurons_u8=neurons_u8,
            layer_stats=layer_stats,
            top_neurons=top_neurons,
            source=source,
            norm_mode=norm_mode,
        )
