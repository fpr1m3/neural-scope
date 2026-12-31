---
tags: interpretability, moe, looped-transformers, nf4, coda-lens, neural-scope, bridge-to-code
---

# Observing MoE & Loop Transformers in Neural Scope

Sparse MoE models route tokens to only a few experts, and looped transformers reuse physical weights across passes. Observing them requires unrolled visit schedules, per-expert 4-bit packing, and pass-aware Coda Lens.

## Core Principle

Two modern scaling tricks break assumptions baked into standard dense visualizers:

1. **Conditional MoE sparsity:** Every token hits only Top-K of `E` experts (for instance, 8 of 128 in `Qwen3-30B-A3B`). Interpreting routing requires tracking **router entropy** (spread of routing probabilities across experts), **Jaccard expert turnover** (fraction of active experts swapped between steps), and keeping **fused 3D expert tensors** (all experts packed into one 3D parameter) compressed via **NF4 double quantization** (4-bit normal-float weights with quantized block scales) so only active experts dequantize.
2. **Weight-tied looped depth:** When a transformer runs physical layers `loop_start..loop_end` for `P` passes, physical layer index no longer identifies depth. Hooks must unroll execution into **logical visits** `v`, monitor **message gates** (learned projections gating cross-loop state updates), and evaluate intermediate pass boundaries through **Attention Residuals** (learned attention mixing across saved block states) or full post-loop **Coda Lens** replay rather than raw intermediate unembedding.

## How Neural Scope Implements It

- **MoE discovery & router telemetry (`neural_scope/hooks.py`):**
  - `MoELayerSpec` and `find_moe_spec()` detect `Qwen3-MoE`, `Qwen2-MoE`, `Granite-MoE`, `OLMoE`, `Mixtral`, and `DeepSeek-MoE` conventions, capturing `scoring_func` (`"softmax"` or `"sigmoid"` with `e_score_correction_bias`), grouped routing (`n_group`, `topk_group`), `routed_scaling_factor`, and optional `shared_expert` / `shared_experts` (including hybrid dense+MoE stacks).
  - `_make_router_post_hook()` captures router logits and direct Top-K indices/weights (enforcing `ndim >= 2` to ignore Granite 1D dispatch tuples), while `_make_shared_post_hook()` records shared expert norms.
  - `_collect_moe_gpu()` computes `router_u8`, sorted Top-K pairs, normalized router entropy $H_l \in [0, 1]$, Jaccard turnover $\Delta \in [0, 1]$, and cumulative `_expert_counts` in one GPU→CPU transfer.
- **4-bit NF4 for fused 3D MoE experts (`neural_scope/quant_moe.py`):**
  - `NF4Experts3D` replaces fused 3D `gate_up_proj` / `down_proj` parameters in `transformers >= 5.0`. `quantize_expert_param()` packs each expert independently with `bitsandbytes.functional.quantize_4bit` (`nf4`, `blocksize=64`, optional `compress_statistics`).
  - `NF4Experts3D.forward()` checks `expert_hit` and invokes `_dequantize_expert()` strictly for active Top-K experts per token, supporting two-argument softcapped activations and fp32 accumulation (`_accumulate_fp32`).
  - `enable_bnb_4bit_fused_moe()` temporarily patches `Bnb4BitHfQuantizer` and `Bnb4bitQuantize.convert` (calling `replace_fused_moe_experts_with_nf4()` during meta-device planning so `accelerate` counts `0.5` bytes/param; clean no-op on `transformers < 5.0`).
- **Loop unrolling, message gates & Coda Lens (`hooks.py`, `engine.py`):**
  - `LoopSchedule` and `build_loop_schedule()` unroll physical layers into logical visits (`pre`, `loop` labeled `L##·P#`, and `post` coda) with `visit_map`, `physical_to_visits`, `pass_boundaries`, `pass_end_visits`, and `pass_visit_ranges`. `TransformerHookBank.rebuild_loop_schedule()` updates pass counts dynamically and resets EMA.
  - `_make_layer_pre_hook()` tracks `_visit_cursor[phys_idx]` to assign each call's logical visit `v` and snapshots post-loop KV cache layers (`_coda_cache_snapshot`) plus kwargs (`_coda_layer_kwargs`). `_make_msg_gate_hook()` and `_make_fgt_gate_hook()` hook `q_message_gate`, `k_message_gate`, `v_message_gate`, and `mlp_message_gate` (`message_gate_proj`, `forget_gate_proj`).
  - `_collect_loop_telemetry_gpu()` computes `pass_expert_turnover`, `pass_residual_cosine`, `pass_delta_l2`, `pass_gate_open`, `pass_forget_mean`, and pass-boundary `coda_lens` in three modes (`coda_lens_mode`):
    - **`full_coda`:** Calls `_run_full_coda_replay()` to run post-loop coda layers (`loop_end..N-1`) on a deep-copied cache snapshot with `self._suppress_hooks = True` (never mutating live `DynamicCache`).
    - **`block_final`:** Calls `_apply_block_final_vec()` (`final_input`) over captured Attention Residuals `block_states` before `final_norm → lm_head`.
    - **`raw`:** Projects the raw visit residual directly through `final_norm → lm_head`.
  - `PyTorchInferenceEngine._attach_loop_coda_tokens()` decodes `top_ids` and `target_id` to readable strings; `DemoMoEInferenceEngine` (`--demo-moe`), `DemoLoopMoEInferenceEngine` (`--demo-loop`, `set_loop_passes()`, simulating Inkling-2-Mini `24L × 3P = 48V × 128E Top-8`), `--tiny-moe-test`, and `--tiny-loop-test` enable lightweight verification.
- **UI views (`neural_scope/static/moe_viz.js`, `index.html`, `app.js`):**
  - `MoERoutingRenderer` powers the 2D `L × E` matrix, **3D Stack (`3`)** (`16×8` slabs for 128E, `8×8` for 64E), **Current Token** / **Session Heatmap**, gold **Pinned Expert Beacon** (synced to `LIVE OUTPUT` & Attention Token Rail), and `MOE TELEMETRY` (`Hot`, `Layer K`, `Neurons`).
  - Loop UI adds `#coda-lens-select` (`Full Coda`, `Block-Final`, `Raw Layer`) and pass-by-pass `loop-pass-card` badges showing prediction flips, turnover, cosine convergence, gate openness, and forget mean.

## What Breaks (Failure Modes & Tradeoffs)

- **Stock `bitsandbytes` misses fused 3D experts:** In `transformers >= 5.0`, `replace_with_bnb_linear` only swaps `nn.Linear`, silently leaving ~95% of fused 3D MoE parameters in 16-bit (~55 GB instead of ~17 GB for `Qwen/Qwen3-30B-A3B`) unless `enable_bnb_4bit_fused_moe()` wraps `from_pretrained()`.
- **Per-expert dequant latency vs. VRAM:** `NF4Experts3D.forward()` loops in Python over active `expert_hit` IDs—saving massive VRAM at the cost of extra decode kernel launches and nested `QuantState` device sync (`_move_quant_state()`).
- **Fused router tuple traps & scaling factors:** Without the `ndim >= 2` check in `_make_router_post_hook()`, 1D dispatch/sort tuples (e.g., `GraniteMoeTopKGating`) can masquerade as `[T, K]` indices. Models with `routed_scaling_factor != 1.0` output scalar weights (`1.240`) rather than `%` probabilities.
- **Full Coda Lens length cap & replay cost:** `_make_layer_post_hook()` only records `_pass_boundary_full[v]` when `steered.shape[1] <= 128`. On prompts longer than 128 tokens or without a cache snapshot, `full_coda` silently falls back to `block_final` (or `raw` if `has_block_attn_res` is false). When active, `_run_full_coda_replay()` pays deep-copy memory + post-loop forward FLOPs per pass boundary.
- **Pass-count changes reset EMA:** Updating `loop_passes` via `rebuild_loop_schedule()` changes logical visit count `n_layers`, reallocates step buffers, and calls `reset_ema()`, requiring a brief warmup before `Delta Z` stabilizes.

## Minimal Concrete Example

1. **Explore MoE routing:** Run `uv run neural-scope --demo-moe` (`48L × 128E Top-8`). Toggle **`Current Token` → `Session Heatmap`**, click an active expert `(L19, E33)` to pin its gold beacon across `LIVE OUTPUT` and the Attention Token Rail, open `MOE TELEMETRY → Layer K`, and press **`3`** for the `16×8` 3D slab stack.
2. **Explore looped depth & Coda Lens:** Run `uv run neural-scope --demo-loop` (`DemoLoopMoEInferenceEngine`, simulating Inkling-2-Mini `24L × 3P = 48V`). Compare repeated visits `L06·P1`, `L06·P2`, and `L06·P3` along the rail, track `pass_expert_turnover` and `pass_residual_cosine` across passes, and switch `#coda-lens-select` between **`Full Coda`**, **`Block-Final`**, and **`Raw Layer`** to watch intermediate-pass guesses sharpen while `Raw Layer` exhibits higher `KL → Final`.

## Connections

- [[scaling-moe/mixture-of-experts-routing|Mixture-of-Experts (MoE) & Switch Routing]]
- [[scaling-moe/deepseek-mla-and-moe|DeepSeek-V2/V4: MLA & Fine-Grained MoE]]
- [[scaling-moe/quantization-and-nf4|4-Bit NF4 Quantization & Sparse Expert Dequantization]]
- [[scaling-moe/mhc-and-attention-residuals|Manifold Hyper-Connections (mHC) & Attention Residuals]]
- [[reasoning-loops/universal-and-looped-transformers|Universal & Looped Transformers (Latent Depth)]]
- [[reasoning-loops/ouro-huginn-mor-and-arloop|Ouro, Huginn, Mixture-of-Recursions, ARLoop & Hyperloop]]

## Primary Sources

- `ml-wiki/raw/neural-scope-codebase-reference.md` — `neural_scope/hooks.py`, `neural_scope/quant_moe.py`, `neural_scope/engine.py`, `neural_scope/cli.py`, `neural_scope/static/moe_viz.js`.
- `docs/moe-routing.md` — 2D/3D MoE routing matrix, entropy, Jaccard turnover, and hybrid Dense+MoE stacks.
- `ml-wiki/raw/transformer-moe-residuals-hybrids-papers-2021-2026.md` — `04_2021_Fedus_Switch_Transformers_MoE.pdf`, `04_2024_DeepSeekV2_MLA_and_DeepSeekMoE.pdf`, `05_2026_Kimi_Attention_Residuals.pdf`.
- `ml-wiki/raw/transformer-memory-diffusion-looped-papers-2018-2026.md` — `08_2018_Dehghani_Universal_Transformers.pdf`, `08_2025_Geiping_Huginn_Recurrent_Depth.pdf`, `08_2025_Zhu_Ouro_Looped_Language_Models.pdf`, `08_2026_ARLoop_Attention_Residuals_Looped.pdf`.
