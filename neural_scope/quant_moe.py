"""4-bit NF4 quantization support for fused 3D MoE experts in `transformers >= 5.0`.

Why this exists:
In `transformers` v5+, MoE architectures (`Qwen3MoeExperts`, `Qwen2MoeExperts`,
`GraniteMoeExperts`, `MixtralExperts`, `OlmoeExperts`, `DeepseekV3Experts`) store
all experts as fused 3D `nn.Parameter` tensors (`gate_up_proj`, `down_proj`) instead
of `nn.ModuleList` of `nn.Linear`. Stock `bitsandbytes` (`replace_with_bnb_linear`)
only swaps `nn.Linear` submodules, silently leaving ~95% of MoE parameters in 16-bit
(e.g. ~55 GB instead of ~17 GB for `Qwen/Qwen3-30B-A3B`).

This module provides:
- `NF4Experts3D`: A drop-in replacement for fused 3D MoE expert modules that packs
  each expert independently into bitsandbytes 4-bit NF4 (with optional double
  quantization) and dequantizes *only* the active Top-K experts per token on the fly.
- `enable_bnb_4bit_fused_moe()`: A scoped context manager wrapping
  `AutoModelForCausalLM.from_pretrained(..., quantization_config=BitsAndBytesConfig(load_in_4bit=True))`
  so `accelerate` computes the true 4-bit VRAM footprint (`0.5` bytes/param) and
  `transformers` quantizes each layer's 3D expert tensors on the fly as shards load.
"""

from __future__ import annotations

from contextlib import contextmanager
import inspect
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

FUSED_EXPERT_PARAMS = ("gate_up_proj", "down_proj")


def _act_fn_accepts_pair(act_fn: Any) -> bool:
    """Return True if `act_fn` accepts two arguments `(gate, up)` (e.g. Inkling2LoopSoftcappedSwiGLU)."""
    target = act_fn.forward if isinstance(act_fn, nn.Module) else act_fn
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return False
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    return len(positional) >= 2


def _is_fused_3d_experts_module(module: nn.Module) -> bool:
    """Detect fused 3D MoE expert containers used across transformers v5+ MoEs."""
    gu = getattr(module, "gate_up_proj", None)
    dn = getattr(module, "down_proj", None)
    act = getattr(module, "act_fn", None)
    return (
        isinstance(gu, nn.Parameter)
        and isinstance(dn, nn.Parameter)
        and gu.ndim == 3
        and dn.ndim == 3
        and act is not None
    )


def _move_quant_state(state: Any, device: torch.device) -> None:
    """Move a bitsandbytes QuantState (including nested double-quant state) to `device`."""
    if state is None:
        return
    if hasattr(state, "to"):
        if getattr(state, "absmax", None) is not None and state.absmax.device != device:
            state.to(device)
        return
    for attr in ("absmax", "code", "offset"):
        val = getattr(state, attr, None)
        if isinstance(val, torch.Tensor) and val.device != device:
            setattr(state, attr, val.to(device))
    if getattr(state, "state2", None) is not None:
        _move_quant_state(state.state2, device)


class NF4Experts3D(nn.Module):
    """Drop-in 4-bit NF4 replacement for fused 3D MoE expert blocks (`gate_up_proj` + `down_proj`).

    Stores each expert independently packed in NF4 so forward only dequantizes the
    active Top-K experts for each token (e.g. 8 of 128 in Qwen3-30B-A3B or Inkling-2-Mini).
    """

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        act_fn: nn.Module,
        compute_dtype: torch.dtype = torch.bfloat16,
        quant_type: str = "nf4",
        compress_statistics: bool = True,
        blocksize: int = 64,
        two_arg_act: bool | None = None,
        accumulate_fp32: bool = False,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.intermediate_dim = int(intermediate_dim)
        self.act_fn = act_fn
        self.compute_dtype = compute_dtype
        self.quant_type = quant_type
        self.compress_statistics = bool(compress_statistics)
        self.blocksize = int(blocksize)
        self._two_arg_act = (
            _act_fn_accepts_pair(act_fn) if two_arg_act is None else bool(two_arg_act)
        )
        self._accumulate_fp32 = bool(accumulate_fp32)

        # Placeholder meta-shaped parameters matching the original 3D shapes so
        # accelerate/transformers computes the exact 0.5 byte/param footprint during device_map planning.
        self.gate_up_proj = nn.Parameter(
            torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim),
            requires_grad=False,
        )
        self.down_proj = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim),
            requires_grad=False,
        )
        self._qstates: dict[str, list[Any]] = {}

    @classmethod
    def from_fused_experts(
        cls,
        module: nn.Module,
        quantization_config: Any,
    ) -> "NF4Experts3D":
        gu_shape = module.gate_up_proj.shape
        dn_shape = module.down_proj.shape
        num_experts = int(gu_shape[0])
        hidden_dim = int(gu_shape[2])
        intermediate_dim = int(dn_shape[2])
        compute_dtype = getattr(quantization_config, "bnb_4bit_compute_dtype", None) or torch.bfloat16
        quant_type = getattr(quantization_config, "bnb_4bit_quant_type", "nf4") or "nf4"
        compress_statistics = bool(getattr(quantization_config, "bnb_4bit_use_double_quant", True))
        two_arg_act = _act_fn_accepts_pair(module.act_fn)
        mod_name = type(module).__name__.lower()
        accumulate_fp32 = two_arg_act or "inkling2" in mod_name
        return cls(
            num_experts=num_experts,
            hidden_dim=hidden_dim,
            intermediate_dim=intermediate_dim,
            act_fn=module.act_fn,
            compute_dtype=compute_dtype,
            quant_type=quant_type,
            compress_statistics=compress_statistics,
            two_arg_act=two_arg_act,
            accumulate_fp32=accumulate_fp32,
        )

    def quantize_expert_param(self, attr_name: str, weight_3d: torch.Tensor) -> nn.Parameter:
        """Quantize a loaded [E, out_dim, in_dim] tensor per-expert into packed NF4 uint8 [E, packed]."""
        import bitsandbytes.functional as F_bnb

        n_exp = int(weight_3d.shape[0])
        packed_slices: list[torch.Tensor] = []
        qstates: list[Any] = []

        for e in range(n_exp):
            # Quantize one expert at a time to keep temporary memory tiny (~4-6 MB)
            w_e = weight_3d[e].detach().contiguous()
            if w_e.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                w_e = w_e.to(self.compute_dtype)
            q_e, state_e = F_bnb.quantize_4bit(
                w_e,
                blocksize=self.blocksize,
                compress_statistics=self.compress_statistics,
                quant_type=self.quant_type,
            )
            packed_slices.append(q_e.reshape(-1))
            qstates.append(state_e)

        packed = torch.stack(packed_slices, dim=0).contiguous()  # [E, packed_len], uint8
        self._qstates[attr_name] = qstates
        param = nn.Parameter(packed, requires_grad=False)
        param._is_hf_initialized = True
        return param

    def _apply(self, fn, recurse: bool = True):
        res = super()._apply(fn, recurse=recurse)
        target_dev = self.gate_up_proj.device
        if target_dev.type != "meta":
            for states in self._qstates.values():
                for st in states:
                    _move_quant_state(st, target_dev)
        return res

    def _dequantize_expert(self, attr_name: str, expert_idx: int, dtype: torch.dtype) -> torch.Tensor:
        import bitsandbytes.functional as F_bnb

        packed_param: torch.Tensor = getattr(self, attr_name)
        qstates = self._qstates.get(attr_name)
        if qstates is None:
            # Unquantized fallback (should not happen after quantized loading)
            return packed_param[expert_idx].to(dtype)

        q_slice = packed_param[expert_idx].unsqueeze(-1).contiguous()
        qstate = qstates[expert_idx]
        if qstate.absmax.device != q_slice.device:
            _move_quant_state(qstate, q_slice.device)
        w = F_bnb.dequantize_4bit(q_slice, qstate, quant_type=self.quant_type)
        return w.to(dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        out_dtype = hidden_states.dtype
        compute_dtype = self.compute_dtype if hidden_states.device.type != "cpu" else out_dtype
        acc_dtype = torch.float32 if self._accumulate_fp32 else out_dtype
        final_hidden_states = torch.zeros_like(hidden_states, dtype=acc_dtype)

        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        expert_ids = expert_hit.reshape(-1).tolist()
        for expert_idx in expert_ids:
            if expert_idx >= self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx].to(compute_dtype)

            w_gu = self._dequantize_expert("gate_up_proj", expert_idx, compute_dtype)
            gate, up = F.linear(current_state, w_gu).chunk(2, dim=-1)
            del w_gu
            if self._two_arg_act:
                current_hidden = self.act_fn(gate, up)
            else:
                current_hidden = self.act_fn(gate) * up

            w_down = self._dequantize_expert("down_proj", expert_idx, compute_dtype)
            current_hidden = F.linear(current_hidden, w_down)
            del w_down

            current_hidden = current_hidden * top_k_weights[token_idx, top_k_pos, None].to(compute_dtype)
            final_hidden_states.index_add_(0, token_idx, current_hidden.to(acc_dtype))

        return final_hidden_states.to(out_dtype)


def replace_fused_moe_experts_with_nf4(
    model: nn.Module,
    quantization_config: Any,
    modules_to_not_convert: list[str] | None = None,
) -> int:
    """Replace fused 3D MoE expert modules with NF4Experts3D on meta device. Returns count replaced."""
    from transformers.quantizers.quantizers_utils import should_convert_module

    replaced = 0
    skip = modules_to_not_convert or []
    # Collect targets first so we don't mutate during iteration
    targets: list[tuple[str, nn.Module]] = []
    for name, module in model.named_modules():
        if isinstance(module, NF4Experts3D):
            continue
        if _is_fused_3d_experts_module(module) and should_convert_module(name, skip):
            targets.append((name, module))

    for name, module in targets:
        with torch.device("meta"):
            nf4_mod = NF4Experts3D.from_fused_experts(module, quantization_config)
        model.set_submodule(name, nf4_mod)
        replaced += 1

    return replaced


@contextmanager
def enable_bnb_4bit_fused_moe() -> Iterator[None]:
    """Temporarily extend transformers v5+ Bnb4BitHfQuantizer to quantize 3D fused MoE experts.

    No-op on transformers < 5.0 (where MoE experts are already nn.Linear modules).
    Cleanly restores all original methods on exit.
    """
    import transformers

    major_ver = int(transformers.__version__.split(".", 1)[0])
    if major_ver < 5:
        yield
        return

    from transformers.integrations.bitsandbytes import Bnb4bitQuantize
    from transformers.quantizers.quantizer_bnb_4bit import Bnb4BitHfQuantizer
    from transformers.quantizers.quantizers_utils import get_module_from_name

    orig_before = Bnb4BitHfQuantizer._process_model_before_weight_loading
    orig_needs_q = Bnb4BitHfQuantizer.param_needs_quantization
    orig_convert = Bnb4bitQuantize.convert

    def _patched_before(self, model, device_map, **kwargs):
        orig_before(self, model, device_map, **kwargs)
        if not getattr(self, "pre_quantized", False):
            n_rep = replace_fused_moe_experts_with_nf4(
                model,
                quantization_config=self.quantization_config,
                modules_to_not_convert=getattr(self, "modules_to_not_convert", None),
            )
            if n_rep > 0:
                print(
                    f"[neural-scope] Enabled 4-bit NF4 quantization for {n_rep} fused 3D MoE expert blocks"
                )

    def _patched_needs_q(self, model, param_name: str, **kwargs) -> bool:
        if orig_needs_q(self, model, param_name, **kwargs):
            return True
        try:
            module, name = get_module_from_name(model, param_name)
        except Exception:
            return False
        return isinstance(module, NF4Experts3D) and name in FUSED_EXPERT_PARAMS

    def _patched_convert(self, input_dict, full_layer_name=None, model=None, **kwargs):
        if model is None:
            return orig_convert(self, input_dict, full_layer_name=full_layer_name, model=model, **kwargs)

        remaining: dict[str, Any] = {}
        result: dict[str, torch.Tensor] = {}

        for param_name, value in input_dict.items():
            tensor = value[0] if isinstance(value, list) else value
            try:
                module, attr_name = get_module_from_name(model, param_name)
            except Exception:
                remaining[param_name] = value
                continue

            if isinstance(module, NF4Experts3D) and attr_name in FUSED_EXPERT_PARAMS:
                result[param_name] = module.quantize_expert_param(attr_name, tensor)
                module._is_hf_initialized = True
            else:
                remaining[param_name] = value

        if remaining:
            result.update(
                orig_convert(self, remaining, full_layer_name=full_layer_name, model=model, **kwargs)
            )
        return result

    Bnb4BitHfQuantizer._process_model_before_weight_loading = _patched_before
    Bnb4BitHfQuantizer.param_needs_quantization = _patched_needs_q
    Bnb4bitQuantize.convert = _patched_convert
    try:
        yield
    finally:
        Bnb4BitHfQuantizer._process_model_before_weight_loading = orig_before
        Bnb4BitHfQuantizer.param_needs_quantization = orig_needs_q
        Bnb4bitQuantize.convert = orig_convert
