---
tags: transformers, gqa, mqa, kv-cache, inference
---

# GQA & KV Cache (2019–2024)

Autoregressive decoding reads every past token's keys and values from HBM just to generate one new token. Sharing key-value heads across query groups shrinks the KV cache `4×–8×` while preserving multi-head quality.

## Core Principle

During **prefill** (parallel prompt ingestion), matrix multiplies keep Tensor Cores saturated (*compute-bound*). During **decode** (one token per step at batch `B = 1`), the GPU runs matrix-vector products—streaming all weights plus the full *KV cache (saved past keys and values)* from HBM to perform only `~1–2 FLOPs/byte`, far below Hopper/Blackwell's `~300–1,000 FLOPs/byte` *ridge point (compute-vs-bandwidth crossover ratio)*. Think of driving a cargo truck across town to deliver one postcard.

Because keys and values are duplicated independently across every query head in standard MHA (`H_kv = H_q`), sharing `K` and `V` heads directly slashes memory bytes and decode latency:

- **MQA (Multi-Query Attention, Shazeer 2019):** Keeps all `H_q` query heads but uses **1** shared `K` head and **1** shared `V` head (`H_kv = 1`). Used in PaLM (`540B`), cutting KV cache by `H_q ×` (e.g., `32×`).
- **GQA (Grouped-Query Attention, Ainslie et al., 2023):** Splits `H_q` query heads into `g` groups sharing one `(K, V)` pair per group (`1 < H_kv < H_q`), interpolating smoothly between MQA speed and MHA expressivity. Adopted as the 2023–2024 dense/MoE default (`g = 8` in Llama 2 70B, Mixtral 8×7B, Llama 3.1 405B).

During attention, `k` and `v` are broadcast (*virtually or inside a fused kernel*) by `repeats = H_q // H_kv` so Tensor Cores run against the full `H_q` query tensor without storing duplicate bytes in HBM.

## What Breaks (Failure Modes & Tradeoffs)

- **Standard MHA cache explosion:** At `32` layers, `d_model = 4096`, FP16 (`2` bytes), each token stores `2 (K+V) × 32 × 4096 × 2 = 524,288 bytes = 0.5 MiB/token`. One single `128K` conversation consumes **`64 GiB`** of KV cache—and **`512 GiB` at `1M` tokens**, dwarfing model weights.
- **MQA quality & sharding tax:** Forcing every query head onto one shared `(K, V)` slightly degrades representation quality and breaks clean *tensor parallelism (splitting layer heads across GPUs)* because the lone KV head must be replicated on every shard.
- **GQA hardware alignment:** Choosing `H_kv = 8` yields `4×–8×` KV reduction over MHA while sharding cleanly 1 KV head per GPU across standard 8-GPU nodes.
- **Still linear `O(T)` at 1M context:** Even GQA-8 grows linearly forever with context length. Breaking past `128K–1M` pushed labs toward low-rank latent compression (**MLA**, `93.3%` reduction), **3:1 linear hybrids** (`75%` reduction), and **CSA+HCA** (`~2%` of BF16 GQA-8).

| Attention Scheme | `H_kv` vs. `H_q` (32 heads) | KV Reduction vs. MHA | Notable Models |
| :--- | :--- | :--- | :--- |
| MHA | `32` | `1×` (baseline) | Transformer (2017), LLaMA-65B |
| GQA-8 | `8` (`4` queries/KV) | `4×` (`8×` if `H_q = 64`) | Llama 2 70B, Mixtral 8×7B, Llama 3.1 405B |
| MQA | `1` (`32` queries/KV) | `32×` | PaLM `540B` |
| DeepSeek MLA | `~2.25` equiv. latent | `~15×` (`93.3%` cut) | DeepSeek-V2, DeepSeek-V3 |

## Minimal Concrete Example

Compare KV cache bytes per token for one FP16 layer (`d_model = 4096`, `H_q = 32`, `dₕ = 128`, `2` bytes/element, both `K` and `V`):

- **MHA (`H_kv = 32`):** `2 × 32 × 128 × 2 = 16,384` bytes (`16 KiB`/token/layer) → `64 GiB` across 32 layers at `T = 128K`.
- **GQA-8 (`H_kv = 8`):** `2 × 8 × 128 × 2 = 4,096` bytes (`4 KiB`/token/layer) → `16 GiB` across 32 layers at `T = 128K` (**`4×` smaller**).
- **MQA (`H_kv = 1`):** `2 × 1 × 128 × 2 = 512` bytes (`0.5 KiB`/token/layer) → `2 GiB` across 32 layers at `T = 128K` (**`32×` smaller**).

Tensor view inside GQA-8 for `B = 1, T = 1` decode: `q` has shape `[1, 32, 1, 128]`, cached `k, v` stay compact at `[1, 8, T_past, 128]` in HBM, and each KV head serves `4` query heads.

## Connections

- [[transformers/flash-attention-io-awareness|FlashAttention & IO Awareness]] — removes `O(T²)` score-matrix traffic in prefill/training; GQA cuts `O(T)` KV traffic in decode.
- [[transformers/rope-positional-encoding|RoPE Positional Encoding]] — rotates keys before caching so stored GQA KV tensors never need positional updates.
- [[scaling-moe/deepseek-mla-and-moe|DeepSeek MLA & MoE]] — replaces head-sharing with low-rank joint latent compression (`c_KV`), recovering full-rank expressivity.
- [[transformers/gated-and-sparse-attention|Gated & Sparse Attention]] — aligns block-sparse selection to GQA groups (NSA) and compresses KV further to `1M` context (CSA+HCA).
- [[memory-loops/state-space-models-and-mamba2|State-Space Models & Mamba-2]] — eliminates growing KV cache on majority layers via fixed-size `O(1)` recurrent states.

## Primary Sources

- Raw source card: `ml-wiki/raw/transformer-core-attention-papers-2017-2026.md`
- Ainslie et al. (2023), *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints* (`03_2023_Ainslie_Grouped_Query_Attention.pdf`)
- Shazeer (2019), *Fast Transformer Decoding: One Write-Head is All You Need* (cited in `transformer_guide_part1.md`)
- Companion specs: `transformer_guide_part1.md`, `transformer_specs.csv`, and `transformer_debates_tradeoffs.md` (Debate 3)
