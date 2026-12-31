---
tags: quantization, nf4, fp4, fp8, moe, bitsandbytes, neural-scope
---

# Quantization & NF4 for Sparse MoE

Sparse MoE cuts active FLOPs but still parks all `E` experts in VRAM, starving decode bandwidth. 4-bit NF4 and NVFP4 shrink weight memory `~4×` while preserving active-path fidelity.

## Core Principle

During batch-1 autoregressive decode, moving weights out of HBM dominates runtime (`~1–2 FLOPs/byte` vs. `~300–1,000 FLOPs/byte` ridge point). Storing each weight in `4` bits (`0.5` bytes) instead of `BF16` (`2` bytes) slashes both VRAM footprint and memory traffic by **`~4×`**—letting a `30B` MoE fit on a single workstation GPU.

**NF4 (4-bit NormalFloat, `bitsandbytes`)** avoids wasting scarce 4-bit buckets on empty distribution tails. Because trained neural weights cluster near zero in a bell curve, NF4 places `16` unevenly spaced *quantile levels (equal-probability-mass bin centers)* matched to a zero-mean normal distribution inside small blocks (`blocksize = 64`), storing one `absmax` scale per block. Enabling *double quantization (quantizing the block scale constants)* (`compress_statistics=True`) compresses those scale factors too, trimming per-parameter overhead down near `0.5` bytes/param.

In **`neural-scope`**, [`NF4Experts3D`](file:///home/antigravity/fpr1m3/neural-scope/neural_scope/quant_moe.py#L79-L246) applies this per expert rather than across a giant flattened tensor—packing each expert independently into `uint8` so forward passes *dequantize only the active Top-K experts* for each token (e.g., `8` of `128` in `Qwen3-30B-A3B` or `Inkling-2-Mini`).

## What Breaks (Failure Modes & Tradeoffs)

- **The `transformers >= 5.0` fused 3D MoE trap:** Modern `transformers` MoE classes (`Qwen3MoeExperts`, `Qwen2MoeExperts`, `GraniteMoeExperts`, `MixtralExperts`, `OlmoeExperts`, `DeepseekV3Experts`) store all experts inside fused 3D `nn.Parameter` tensors (`gate_up_proj` `[E, 2*d_ff, d]`, `down_proj` `[E, d, d_ff]`) instead of `nn.ModuleList` of `nn.Linear`. Stock `bitsandbytes` (`replace_with_bnb_linear`) only swaps `nn.Linear`, **silently leaving `~95%` of MoE parameters in 16-bit** (`~55 GB` instead of `~17 GB` for `Qwen/Qwen3-30B-A3B`!).
- **Memory-planning mismatch on load:** [`enable_bnb_4bit_fused_moe()`](file:///home/antigravity/fpr1m3/neural-scope/neural_scope/quant_moe.py#L275-L300) patches `Bnb4BitHfQuantizer` to swap 3D containers for `NF4Experts3D` on the `meta` device *before* weight loading so `accelerate` plans `device_map` using the real `0.5` byte/param footprint, quantizing one expert slice at a time (`~4–6 MB` temporary buffer per expert) and immediately deleting dequantized `w_gu` / `w_down` after each expert forward pass.
- **Activation precision edge cases:** Specialized gated activations like `Inkling2LoopSoftcappedSwiGLU` take two arguments `(gate, up)` and accumulate in `fp32` (`accumulate_fp32=True`) before casting back to `out_dtype`, guarding against overflow across looped passes.
- **Frontier hardware formats (2024–2026):** Beyond post-training NF4, frontier stacks run native low-precision Tensor Core kernels:
  - **FP8:** DeepSeek-V3 DualPipe FP8 training; FlashAttention-3 FP8 (`~1.2 PFLOPs/s` with Hadamard incoherent processing).
  - **NVFP4 / MXFP8:** Inkling 2 Mini (`26.4B` total) fits in **`~20 GB` NVFP4** locally on DGX Spark; DeepSeek-V4 runs **FP4 QAT** (*quantization-aware training, simulating rounding during training*) on routed experts plus mixed FP8/BF16 KV cache; FlashAttention-4 adds native NVFP4/FP8 block scaling on Blackwell.

## Minimal Concrete Example

Pack one MoE layer from a Qwen3-style model with `E = 128` experts, `d = 2048`, `d_ff = 768` (`top_k = 8`):

- `gate_up_proj` shape: `[128, 1536, 2048]` (`402.7M` params); `down_proj`: `[128, 2048, 768]` (`201.3M` params) → **`604.0M` params per layer**.
- **Unquantized BF16 (stock `bitsandbytes` bug):** `604.0M × 2 bytes = 1.21 GB/layer` (`~58 GB` across `48` layers!).
- **`NF4Experts3D` (`uint8` packed 2 nibbles/byte):** `604.0M × 0.5 bytes ≈ 0.30 GB/layer` (plus tiny double-quantized `absmax` scales in `_qstates`)—**`~4×` smaller**.
- **Active compute path per single token:** One-hot `expert_mask` identifies only the `8` hit experts (`expert_hit`), dequantizes just `8 / 128` (`6.25%`) of the layer's packed slices on the fly into `compute_dtype`, executes `F.linear`, frees temporary weights, and writes weighted outputs via `index_add_`.

## Connections

- [[scaling-moe/mixture-of-experts-routing|Mixture-of-Experts Routing]] — explains why sparse MoE cuts active FLOPs yet leaves all `E` expert matrices parked in VRAM.
- [[transformers/gqa-and-kv-cache|GQA & KV Cache]] — KV-cache shrinkage and weight quantization target the two halves of the HBM decode bottleneck.
- [[transformers/flash-attention-io-awareness|FlashAttention & IO Awareness]] — FP8/NVFP4 block scaling inside FA-3 and FA-4 mirrors block-scaled weight quantization on attention tiles.
- [[scaling-moe/deepseek-mla-and-moe|DeepSeek MLA & MoE]] — combines DualPipe FP8 (V3) and routed-expert FP4 QAT (V4) with sparse MoE scaling.
- [[bridge-to-code/observing-moe-and-loops-in-neural-scope|Observing MoE & Loops in Neural Scope]] — loads quantized `Qwen3-30B-A3B` and `Inkling-2-Mini` locally via `quant_moe.py` to inspect live routing and loops.

## Primary Sources

- Raw source card: `ml-wiki/raw/neural-scope-codebase-reference.md` and `ml-wiki/raw/transformer-moe-residuals-hybrids-papers-2021-2026.md`
- `neural-scope` implementation: [`neural_scope/quant_moe.py`](file:///home/antigravity/fpr1m3/neural-scope/neural_scope/quant_moe.py#L1-L300) (`NF4Experts3D`, `replace_fused_moe_experts_with_nf4`, `enable_bnb_4bit_fused_moe`)
- Companion specs: `transformer_guide_part1.md`, `transformer_specs.csv`, and `transformer_debates_tradeoffs.md` (Debate 10)
