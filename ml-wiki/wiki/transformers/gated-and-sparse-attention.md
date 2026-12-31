---
tags: transformers, gated-attention, sparse-attention, nsa, csa, long-context
---

# Gated & Sparse Attention (2025–2026)

Softmax must sum to 1.0 across every token, causing attention sinks and dense HBM reads. Gating lets heads output zero, while hardware-aligned sparse branches skip irrelevant blocks.

## Core Principle

Two 2025–2026 mechanisms remove softmax's forced dense tax without sacrificing exact recall:

1. **Gated Attention (Qiu et al., Qwen, NeurIPS 2025 Best Paper):** Places a query-dependent, head-specific *sigmoid gate (0-to-1 learned scalar valve)* right after scaled dot-product attention:

```text
Y' = Y ⊙ σ(X W_θ)
```

Think of giving every switchboard operator a mute button. Standard softmax forces weights to sum to `1.0`, so idle heads dump excess mass onto token 0 (*attention sink, garbage-collector first-token dump*). Letting a sparse gate (mean score `~0.11`) zero out irrelevant outputs **completely eliminates attention sinks**, restores nonlinearity across the otherwise low-rank `W_V W_O` linear product, stops training loss spikes, allows higher learning rates, and raises long-context RULER extrapolation by **`>10` points**.

2. **Native Sparse Attention / CSA+HCA (DeepSeek, 2025–2026):** Prior inference-only sparse tricks triggered scattered HBM reads that ran *slower* than dense FlashAttention. **NSA** (Yuan et al., 2025) aligns sparsity natively with GPU hardware via three trainable parallel branches gated together: (a) coarse block token compression, (b) block-level top-k selection shared across every head in a GQA group so Tensor Cores load contiguous SRAM tiles, and (c) a local sliding window. **DeepSeek-V4 (Apr 2026)** extends this into **CSA** (*Compressed Sparse Attention*: overlapping `m`-token KV compression + FP4 Lightning Indexer top-k + shared-KV MQA) paired with **HCA** (*Heavily Compressed Attention*, `m' >> m`), local SWA, and mixed FP8/BF16 KV storage.

## What Breaks (Failure Modes & Tradeoffs)

- **Forced-sum rigidity:** Without post-attention gating, attention heads cannot express "no relevant token exists," inflating token-0 activation outliers and amplifying training instability under high learning rates (observed across 15B MoE and 1.7B dense sweeps over `3.5T` tokens).
- **Random-access sparsity penalty:** Skipping individual tokens scatters memory addresses across HBM, destroying FlashAttention SRAM coalescing and throughput. Block-level selection shared per GQA group restores contiguous tile loads.
- **Scale & savings tradeoffs:**
  - **Qwen3-Next (`80B/3B`) & Qwen3.5 (`397B/17B`):** Pair sink-free Gated Attention with Gated DeltaNet in a `3:1` hybrid (`36:12` and `45:15` layers), cutting KV cache `75%` while retaining exact recall.
  - **DeepSeek-V4 (`1M` context):** CSA+HCA+SWA shrinks KV cache to **`10%` of DeepSeek-V3.2's KV** (`~2%` of BF16 GQA-8) and **`27%` of single-token FLOPs** at `1M` context; V4 Flash (`284B/13B`) reaches `10%` FLOPs and `7%` KV relative to V3.2.

## Minimal Concrete Example

Suppose a single attention head (`dₕ = 128`) attends to `T = 65,536` tokens on a query where nothing in the document is relevant:

- **Ungated softmax:** Outputs weights like `[0.88, 0.0001, ...]`—dumping `88%` onto token 0's value vector just to satisfy `∑ p = 1.0`.
- **Gated Attention:** Gate `σ(x W_θ)` drops near `0.0` (e.g., `0.02`), scaling `Y' = 0.02 · Y` so almost zero sink noise leaks into the residual stream.

On the memory side, compare reading `1M` tokens with NSA/CSA block selection (`block_size = 64`, `top_k = 16` blocks plus a `512`-token sliding window): instead of loading `1,048,576` raw KV entries, each GQA group loads only `16 × 64 + 512 = 1,536` contiguous local/selected tokens plus compact block summaries—cutting dynamic HBM reads by **over two orders of magnitude**.

## Connections

- [[transformers/flash-attention-io-awareness|FlashAttention & IO Awareness]] — explains why sparse attention must select GQA-shared contiguous blocks rather than scattered tokens.
- [[transformers/gqa-and-kv-cache|GQA & KV Cache]] — baseline cache-sharing layout that NSA and CSA+HCA build on to reach `1M`-token budgets.
- [[scaling-moe/deepseek-mla-and-moe|DeepSeek MLA & MoE]] — DeepSeek-V2/V3 predecessor whose `10×` smaller V4 KV successor is CSA+HCA.
- [[memory-loops/gated-delta-networks|Gated Delta Networks]] — pairs with sink-free Gated Attention inside Qwen3-Next and Qwen3.5 `3:1` hybrids.
- [[reasoning-loops/ouro-huginn-mor-and-arloop|Ouro, Huginn, MoR & ARLoop]] — uses selective gating and hybrid global-sparse + sliding-window KV (GLM-5.4 `1M` context).

## Primary Sources

- Raw source card: `ml-wiki/raw/transformer-core-attention-papers-2017-2026.md` and `ml-wiki/raw/transformer-moe-residuals-hybrids-papers-2021-2026.md`
- Qiu et al. / Qwen (2025), *Gated Attention for Large Language Models* (`03_2025_Qiu_Qwen_Gated_Attention.pdf`, NeurIPS 2025 Best Paper)
- Yuan et al. / DeepSeek (2025), *Native Sparse Attention* (`03_2025_Yuan_DeepSeek_Native_Sparse_Attention.pdf`)
- DeepSeek-AI (2026), *DeepSeek-V4* (`04_2026_DeepSeekV4_Million_Token_Context.pdf`)
- Companion specs: `transformer_guide_part1.md` and `transformer_specs.csv`
