---
tags: moe, routing, sparse, scaling, load-balancing
---

# Mixture-of-Experts Routing (2021–2026)

Dense Transformers burn FLOPs multiplying every token by every parameter, coupling knowledge capacity to compute cost. Sparse MoE places a learned router in front of `E` experts so each token activates only the top `k`.

## Core Principle

Decouple **total parameter memory** from **per-token compute** by swapping one giant dense FFN for `E` smaller specialist FFNs plus a lightweight *router (learned gating network selecting experts)*. Like a game's class-dispatch system or a distributed microservice load balancer, only the top `k` specialists (`k ≪ E`) execute on each token—scaling capacity to trillions of parameters while keeping active FLOPs flat.

Formally, the router scores every expert (`softmax(x W_r)` historically, `sigmoid` in DeepSeek-V3, `√(Softplus(·))` in DeepSeek-V4) and aggregates the top `k` outputs weighted by normalized gates `gᵢ`:

```text
y = ∑_{i ∈ TopK(scores + b)} gᵢ · Expertᵢ(x)
```

Routing evolved across three production generations:

- **Switch Transformers (Fedus, Zoph, Shazeer, 2021):** Simplified routing to `k = 1` (top-1), scaling Switch-C to `1.571T` params (`2,048` experts) with **`4×–7×` wall-clock pretraining speedup** over dense T5 baselines.
- **Mixtral 8×7B (2024):** Popularized open-weight decoder MoE (`k = 2` of `8`, `46.7B` total / `12.9B` active, `32K` context), matching Llama 2 `70B` at a fraction of inference FLOPs.
- **Fine-grained + Shared + Aux-loss-free (DeepSeekMoE / V3, 2024):** Splits coarse experts into many tiny specialists (e.g., `256` routed, top-`8` active) plus always-on *shared experts (unrouted baseline FFNs for common knowledge)*, balancing load with an out-of-band dynamic bias `bᵢ` added only to `TopK(sᵢ + bᵢ)` rather than to gate weights or the loss.

## What Breaks (Failure Modes & Tradeoffs)

- **Routing collapse (hot-sharding):** Without load balancing, the router starves most experts and sends nearly all tokens to a tiny subset, wasting VRAM and stalling distributed *all-to-all dispatch (cross-GPU token shuffling)*.
- **Auxiliary-loss interference:** Classic balance penalties (`α · ∑ fᵢ Pᵢ`) fight directly against cross-entropy gradients—like penalizing a load balancer by corrupting its response quality. DeepSeek-V3's dynamic bias `bᵢ` nudges overloaded experts down after each batch with **zero gradient pollution**.
- **VRAM vs. FLOP asymmetry:** Active FLOPs drop sharply, but **all `E` experts must still sit in GPU memory** (or offload across slow buses). At batch `B = 1` decode, HBM still holds `46.7B`–`1.6T` weights—driving 4-bit quantization (`NF4`, `NVFP4`).
- **2026 extensions:** DeepSeek-V4 adds deterministic **Hash-routed MoE** in early layers (plus Muon optimizer), while **Looped-MoE** (Inkling 2 Mini, Lee et al.) exploits *routing divergence (different loop passes pick different experts)* for synthetic depth diversity at zero extra weight memory.

| Model | Year | Routing (`k / E`) | Total / Active Params | Balancing / Innovation |
| :--- | :--- | :--- | :--- | :--- |
| Switch-C | 2021 | Top-`1` / `2048` | `1,571B` / — | Aux balance loss + selective `bfloat16` |
| Mixtral 8×7B | 2024 | Top-`2` / `8` | `46.7B` / `12.9B` | Open-weight decoder MoE, GQA-8 + SWA |
| DeepSeek-V3 | 2024 | Top-`8` / `256` + shared | `671B` / `37B` | Aux-loss-free bias `bᵢ` + DualPipe FP8 |
| DeepSeek-V4 Pro / Flash | 2026 | Fine-grained + Hash early | `1,600B / 49B`, `284B / 13B` | `√(Softplus)`, FP4 QAT, Muon |
| Inkling 2 Mini | 2026 | Top-`8` / `128` (looped `3×`) | `26.4B` / `3.4B–5.4B` | Routing divergence across middle passes |

## Minimal Concrete Example

Trace a batch of `N = 2` tokens entering a DeepSeek-style toy router with `E = 4` routed experts, `k = 2`, and current bias `b = [-0.20, 0.00, +0.15, 0.00]` (because expert 0 was overloaded last batch):

- Token raw sigmoid scores `s = [0.75, 0.60, 0.50, 0.20]`.
- **Selection scores `s + b`:** `[0.55, 0.60, 0.65, 0.20]` → selects **experts `{2, 1}`** instead of `{0, 1}`.
- **Gate weights use un-biased `s`:** `[0.50, 0.60]`, normalized to `[0.50/1.10, 0.60/1.10] ≈ [0.455, 0.545]`.
- Output: `x + 0.455 · Expert₂(x) + 0.545 · Expert₁(x) + SharedExpert(x)`.

Bias steered traffic off overloaded expert 0 while leaving the forward gate magnitudes and cross-entropy gradients completely clean.

## Connections

- [[deep-learning/scaling-laws-and-gpt3|Scaling Laws & GPT-3]] — dense scaling curves (`FLOPs ≈ 6·N·D`) whose compute ceiling sparse MoE breaks.
- [[scaling-moe/deepseek-mla-and-moe|DeepSeek MLA & MoE]] — pairs fine-grained aux-loss-free DeepSeekMoE with low-rank MLA compression.
- [[scaling-moe/quantization-and-nf4|Quantization & NF4]] — compresses dormant expert weights in VRAM (and dequantizes only active Top-K slices).
- [[reasoning-loops/ouro-huginn-mor-and-arloop|Ouro, Huginn, MoR & ARLoop]] — combines looping with MoE routing divergence (Inkling 2 Mini) to beat dense weight tying.
- [[bridge-to-code/observing-moe-and-loops-in-neural-scope|Observing MoE & Loops in Neural Scope]] — visualizes router entropy, turnover, and Top-K expert heatmaps live in `neural-scope`.

## Primary Sources

- Raw source card: `ml-wiki/raw/transformer-moe-residuals-hybrids-papers-2021-2026.md`
- Fedus, Zoph, Shazeer (2021), *Switch Transformers* (`04_2021_Fedus_Switch_Transformers_MoE.pdf`)
- DeepSeek-AI (2024), *DeepSeek-V2* (`04_2024_DeepSeekV2_MLA_and_DeepSeekMoE.pdf`) & *DeepSeek-V3*
- DeepSeek-AI (2026), *DeepSeek-V4* (`04_2026_DeepSeekV4_Million_Token_Context.pdf`)
- Companion specs: `transformer_guide_part1.md`, `transformer_specs.csv`, and `transformer_debates_tradeoffs.md` (Debate 9)
