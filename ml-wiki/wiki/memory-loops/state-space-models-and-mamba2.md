---
tags: ssm, mamba-2, linear-attention, state-space-duality, memory-loops
---

# State Space Models & Mamba-2 (SSD)

Standard softmax attention keeps a growing KV cache that explodes at million-token contexts. State-Space Models compress history into a fixed-size matrix state, enabling constant-memory decoding and linear-time prefill.

## Core Principle

Recurrent token-mixers replace the unbounded KV filing cabinet with a **fixed-size matrix state** `Sₜ ∈ ℝ^(dₖ × dᵥ)`. Instead of attending back over every past token `1..t`, each new token updates one compact running summary, giving `O(1)` per-token decode memory and `O(T)` prefill time. Think of it like a fixed-size network telemetry sketch or decaying ring buffer instead of storing every raw packet in an audit log forever.

Classic linear attention (`Sₜ = Sₜ₋₁ + vₜ kₜᵀ`, `oₜ = Sₜ qₜ`) simply added outer products forever, causing unbounded accumulation and muddy recall. State-Space Models (SSMs) fixed that drift by adding structured exponential forgetting:

- **Mamba-1 / S6 (2023):** Replaced fixed linear time-invariant dynamics with **input-selective parameters** `(Δₜ, Bₜ, Cₜ)` conditioned on each token `xₜ`. The model decides dynamically what to memorize and what filler to skip, executed via a hardware-aware *associative scan (parallel prefix-sum over sequences)*.
- **Mamba-2 / SSD (2024):** Proved **State-Space Duality (SSD)** — a scalar-gated selective SSM is mathematically identical to *1-semiseparable structured masked linear attention (lower-triangular product-decay attention mask)*:

```text
Recurrent form:  hₜ = aₜ hₜ₋₁ + Bₜ xₜ     with scalar gate aₜ ∈ (0, 1)
Matrix form:     Y  = (L ⊙ Q Kᵀ) V        where Lᵢⱼ = ∏_{k=j+1}^i aₖ  (for i ≥ j, else 0)
```

That duality lets Mamba-2 swap slow scalar scans for chunkwise **Tensor Core matrix multiplications**, unlocking **2×–8× faster training** and much larger hidden state sizes (`d_state = 64–128`).

## What Breaks (Failure Modes & Tradeoffs)

- **Uniform erasure wipes unrelated facts:** Scalar decay (`aₜ I`) shrinks the *entire* memory matrix at once. Dropping one stale fact forces every unrelated fact in the state to fade alongside it.
- **Lossy verbatim recall (needle-in-a-haystack):** A fixed-size matrix state `Sₜ` must compress history lossily. Pure SSMs struggle to retrieve an exact 12-digit UUID buried 400k tokens earlier—why production designs like **Nemotron 3 Super (2026)** pair **80 Mamba-2 SSD layers** with **8 exact GQA attention anchor layers** (`~10:1` ratio, `120B` total / `12B` active).
- **Scale and spec tradeoffs:**

| Model | Date | Physical Layers | Key Mechanism | Recall / Speed Profile |
| :---- | :--- | :-------------- | :------------ | :--------------------- |
| **Mamba-2.8B** | Dec 2023 | 64 | S6 selective scan (`O(N)`), Pre-RMSNorm / SiLU | Fast linear inference; smaller scan state |
| **Mamba-2 2.7B** | May 2024 | 64 | Scalar-gated SSD matmul blocks (`d_state = 64–128`) | `2×–8×` faster training than Mamba-1 |
| **Nemotron 3 Super** | 2026 | 88 (80 : 8) | Mamba-2 SSD + standard GQA (`120B / 12B`) | Maximal linear speed + exact anchor recall |

## Minimal Concrete Example

Take a 3-token sequence with scalar forget gates `a = [0.9, 0.5, 0.8]` (token 2 resets half the memory, e.g., entering a new function scope). Building the SSD decay mask `Lᵢⱼ = ∏_{k=j+1}^i aₖ`:

```text
      j=1    j=2    j=3
i=1 [ 1.00,  0.00,  0.00 ]   # token 1 sees only itself
i=2 [ 0.50,  1.00,  0.00 ]   # token 1 damped by a₂ = 0.50
i=3 [ 0.40,  0.80,  1.00 ]   # token 1 damped by a₂·a₃ = 0.40; token 2 by a₃ = 0.80
```

During prefill, GPUs multiply `L ⊙ (Q Kᵀ)` in Tensor Core tiles; during decode, they carry just one fixed matrix `Sₜ` instead of appending `K` and `V` forever. The catch is visible in row 3: because `a₂ = 0.50` is a single scalar, *every* feature from token 1 is halved—even facts you still needed.

## Connections

- [[transformers/attention-is-all-you-need|Attention Is All You Need (2017)]]
- [[transformers/gqa-and-kv-cache|Grouped-Query Attention (GQA) & KV Cache]]
- [[transformers/flash-attention-io-awareness|FlashAttention (1 to 4) & IO Awareness]]
- [[memory-loops/gated-delta-networks|Gated Delta Networks & Hybrid Attention]]
- [[memory-loops/titans-nested-learning-and-engram|Titans, Nested Learning (Hope) & Engram Memory]]

## Primary Sources

- Raw source card: `transformer-moe-residuals-hybrids-papers-2021-2026.md`
- `06_2024_Dao_Gu_Mamba2_Transformers_are_SSMs.pdf` — Tri Dao & Albert Gu (May 2024), *Transformers are SSMs*
- Mamba-1 / S6 (Gu & Dao, Dec 2023)
- Companion guide & dataset: `transformer_guide_part2.md`, `transformer_debates_tradeoffs.md`, `transformer_specs.csv`
