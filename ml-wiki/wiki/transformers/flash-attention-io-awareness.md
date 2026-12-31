---
tags: transformers, flash-attention, cuda, memory-hierarchy, kernels
---

# FlashAttention & IO Awareness (2022–2026)

Standard attention wastes 90%+ of runtime moving the `O(T²)` score matrix between slow HBM and fast SRAM. FlashAttention tiles inputs on-chip with online softmax for exact attention in linear memory.

## Core Principle

Speed in modern attention is limited by **memory traffic**, not arithmetic flops. Picture a chef (GPU *Tensor Cores, dense matrix-multiply hardware*) inside a tiny ultra-fast kitchen (*SRAM, fast on-chip scratchpad memory*, `~19+ TB/s`) forced to send giant trays of `T × T` scores down a slow freight elevator (*HBM, off-chip high-bandwidth GPU memory*, `~1.5–8 TB/s`) just to find a row maximum and normalize.

FlashAttention (Dao et al., 2022) keeps every block of `S = Q Kᵀ` and `P = softmax(S)` strictly inside SRAM, never writing the `O(T²)` matrices to HBM. It updates output blocks exactly in one streaming pass using *online softmax (running max and normalizer statistics)* `(m(x), ℓ(x))`:

```text
m_new   = max(m_old, rowmax(S_block))
P_tilde = exp(S_block − m_new)
ℓ_new   = exp(m_old − m_new) · ℓ_old + rowsum(P_tilde)
O_new   = (exp(m_old − m_new) · O_old · ℓ_old + P_tilde V_block) / ℓ_new
```

During backpropagation, FlashAttention avoids storing `S` and `P` by recomputing them on-chip from saved `(Q, K, V, O, logsumexp)`. Spending modest extra FLOPs inside SRAM eliminates massive slow HBM reads and writes—reducing attention activation memory from `O(T²)` down to `O(T)` with **zero approximation**.

## What Breaks (Failure Modes & Tradeoffs)

- **Naive kernel memory wall:** Standard PyTorch `softmax(Q Kᵀ / √dₖ) V` launches separate HBM round-trips for matmul, scale, mask, softmax, dropout, and `P V`, saturating bandwidth long before Tensor Cores work hard.
- **Hardware generation drift:** Each GPU generation shifted the internal bottleneck, forcing four major rewrites:
  - **FA-1 (2022):** Proved SRAM tiling + online softmax beat standard attention while staying mathematically exact.
  - **FA-2 (2023):** Parallelized across sequence length (not just batch and heads) and cut non-matmul FLOPs and shared-memory syncs, doubling GPU utilization.
  - **FA-3 (2024, Hopper H100):** Exploited *TMA (Tensor Memory Accelerator async DMA)* with warp specialization to overlap data loads and WGMMA compute, plus FP8 block quantization with Hadamard incoherent processing—hitting **`740 TFLOPs/s` FP16 (75% utilization)** and **`~1.2 PFLOPs/s` FP8**.
  - **FA-4 (Zadouri, Dao et al., Mar 2026, Blackwell B200/GB300):** Built entirely in **CuTe-DSL**. Because Blackwell doubled Tensor Core FLOPs relative to special-function exponential units (`MUFU`), `exp2` softmax became the new bottleneck! FA-4 adds software-emulated polynomial `exp` pipelines, asymmetric ping-pong scheduling across 2-CTA pairs sharing `K/V` buffers, conditional softmax rescaling, and native NVFP4/FP8 block-scaled support.
- **Remaining limit:** FlashAttention accelerates prefill and training (`O(T²)` FLOPs still run faster), but cannot eliminate the linear `O(T)` KV-cache read wall during batch-1 autoregressive decode.

## Minimal Concrete Example

Process one query row of length `T = 4` in two tiny SRAM tiles of size `2` (`K/V` blocks 1 and 2) instead of storing all 4 scores at once:

- **Tile 1 scores `S₁ = [1.0, 3.0]`:** `m₁ = 3.0`, `P̃₁ = [e⁻², 1.0] ≈ [0.135, 1.0]`, `ℓ₁ = 1.135`.
- **Tile 2 scores `S₂ = [5.0, 2.0]`:** `m_new = max(3.0, 5.0) = 5.0`. Rescale factor `exp(3.0 − 5.0) = e⁻² ≈ 0.135`.
- **Rescale & accumulate:** `P̃₂ = [1.0, e⁻³] ≈ [1.0, 0.050]`, `ℓ_new = 0.135 × 1.135 + 1.050 ≈ 1.203`.
- **Check exactness:** Exact unnormalized sum over `[1, 3, 5, 2]` with max `5` is `e⁻⁴ + e⁻² + 1 + e⁻³ ≈ 0.018 + 0.135 + 1.0 + 0.050 = 1.203`—bit-for-bit equivalent (up to float rounding) without keeping `S₁` in HBM.

## Connections

- [[transformers/attention-is-all-you-need|Attention Is All You Need]] — defines the exact `softmax(Q Kᵀ / √dₖ) V` math FlashAttention fuses without approximation.
- [[transformers/gqa-and-kv-cache|GQA & KV Cache]] — tackles the complementary single-token decode memory wall that tiling alone cannot fix.
- [[transformers/gated-and-sparse-attention|Gated & Sparse Attention]] — requires GQA-aligned contiguous blocks (NSA/CSA) so sparse selection still loads cleanly into FlashAttention SRAM tiles.
- [[scaling-moe/quantization-and-nf4|Quantization & NF4]] — connects FP8/NVFP4 block quantization inside FA-3/FA-4 to broader memory-bandwidth compression.

## Primary Sources

- Raw source card: `ml-wiki/raw/transformer-core-attention-papers-2017-2026.md`
- Dao et al. (2022), *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (`03_2022_Dao_FlashAttention.pdf`)
- Zadouri, Dao et al. (2026), *FlashAttention-4* (`03_2026_Zadouri_Dao_FlashAttention4.pdf`)
- Companion specs: `transformer_guide_part1.md` and `transformer_debates_tradeoffs.md` (Debate 2)
