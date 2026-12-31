---
tags: gated-deltanet, kda, hybrid-attention, linear-attention, qwen3-5, kimi-linear
---

# Gated Delta Networks & Hybrid Attention

Uniform decay in Mamba-2 wipes unrelated facts whenever memory needs room. Gated DeltaNet combines targeted key erasure with global decay, powering 3:1 hybrid models that slash KV cache 75% without losing exact recall.

## Core Principle

To edit a key-value entry in fixed-size memory without damaging unrelated entries, project out only the old value aligned with the incoming key before writing the new one. **DeltaNet** framed each step as one online gradient-descent update minimizing `½ ‖S kₜ − vₜ‖²`, yielding a *Householder erasure (orthogonal projection wiping one key direction)* plus targeted write. Think of invalidating one stale DNS record by exact key instead of flushing the entire cache.

**Gated DeltaNet (Yang et al., ICLR 2025)** unifies Mamba-2's global adaptive forget gate `αₜ ∈ (0, 1)` with DeltaNet's targeted erasure rate `βₜ ∈ (0, 1)` (extending `βₜ` to `(0, 2)` creates negative eigenvalues enabling parity and state-tracking):

```text
Sₜ = Sₜ₋₁ (αₜ I − βₜ kₜ kₜᵀ) + βₜ vₜ kₜᵀ,     oₜ = Sₜ qₜ
```

Equivalent implementation form (with L2-normalized `q, k`): retrieve `v_old = Sₜ₋₁ kₜ`, compute the residual error `delta = βₜ (vₜ − αₜ v_old)`, and write `Sₜ = αₜ Sₜ₋₁ + delta · kₜᵀ`.

Two 2025–2026 refinements sharpened this rule further:

- **Kimi Delta Attention (KDA, Oct 2025):** Replaces scalar `αₜ` with a *channel-wise diagonal decay gate (independent forget rate per feature)* `Diag(αₜ)`, paired with NoPE and global MLA.
- **Gated DeltaNet-2 (NVIDIA, NeurIPS 2026):** Decouples the **erase key** from the **write key** so clearing a stale slot never interferes with writing a new association.

In production, frontier labs pair three fast linear layers ("erasable whiteboards") with every one exact softmax layer ("archival filing camera")—the **3:1 interleaved hybrid**.

## What Breaks (Failure Modes & Tradeoffs)

- **Lossy verbatim retrieval in pure linear stacks:** Even with surgical delta erasure, a finite matrix `Sₜ ∈ ℝ^(dₖ × dᵥ)` cannot hold arbitrary verbatim sequences across 400k tokens without compression loss.
- **Coupled erase/write interference:** Using one key `kₜ` for both deletion and insertion constrains updates when a new key differs slightly from the old entry (addressed by Gated DeltaNet-2).
- **Scalar gate bottleneck:** Scalar `αₜ` forces fast-changing syntax features and long-lived topic features to decay together (addressed by KDA's `Diag(αₜ)`).

| Frontier Hybrid Model | Date | Linear / SSM Majority | Exact Attention Anchor | Layer Ratio | Total / Active | Key Benchmark / Win |
| :-------------------- | :--- | :-------------------- | :--------------------- | :---------- | :------------- | :------------------ |
| **Qwen3-Next 80B-A3B** | Sep 2025 | Gated DeltaNet | Gated Attn (sink-free) | `3 : 1` (36 : 12) | `80B / 3B` | `262K` ctx; cuts KV cache `75%` |
| **Qwen3.5-397B-A17B** | Feb 2026 | Gated DeltaNet | Gated Attn (sink-free) | `3 : 1` (45 : 15) | `397B / 17B` | Frontier reasoning + fast decode |
| **Kimi Linear 48B-A3B** | Oct 2025 | KDA (`Diag(αₜ)`) | Global MLA | `3 : 1` | `48B / 3B` | `1M` ctx; 128K RULER `84.3` vs. `81.3` full MLA; `75%` less KV; `6.3×` faster TPOT at `1M` |
| **Nemotron 3 Super** | 2026 | Mamba-2 SSD | Standard GQA | `~10 : 1` (80 : 8) | `120B / 12B` | Maximal linear throughput |

## Minimal Concrete Example

Suppose a 2-key state row holds `S₀ = [10, 7]`, storing value `10` at orthogonal key `k = [1, 0]` and value `7` at unrelated key `k_perp = [0, 1]`. Now update `k = [1, 0]` to new value `v = 2`:

- **Scalar decay only (`a = 0.5`, Mamba-2 style):** `S₁ = 0.5 · [10, 7] = [5, 3.5]`. Unrelated value `7` gets cut in half as collateral damage, and `k` still misses `2`.
- **Gated DeltaNet (`α = 1.0, β = 1.0`):** `v_old = S₀ · k = 10`; `delta = (2 − 1.0 · 10) · 1.0 = −8`; `S₁ = [10, 7] + [−8, 0] = [2, 7]`. Exact overwrite at `k`, zero damage to `k_perp`.
- **With mild global shift (`α = 0.9, β = 1.0`):** `v_old = 10`; `delta = 2 − 9 = −7`; `S₁ = [9, 6.3] + [−7, 0] = [2, 6.3]`. New value lands exact while stale context decays gently.

## Connections

- [[memory-loops/state-space-models-and-mamba2|State Space Models & Mamba-2 (SSD)]]
- [[transformers/gated-and-sparse-attention|Gated Attention & Native Sparse Attention (NSA)]]
- [[scaling-moe/deepseek-mla-and-moe|DeepSeek-V2/V4: MLA & Fine-Grained MoE]]
- [[transformers/gqa-and-kv-cache|Grouped-Query Attention (GQA) & KV Cache]]
- [[memory-loops/titans-nested-learning-and-engram|Titans, Nested Learning (Hope) & Engram Memory]]

## Primary Sources

- Raw source card: `transformer-moe-residuals-hybrids-papers-2021-2026.md`
- `06_2024_Yang_Gated_Delta_Networks.pdf` — Yang et al. (2024 / ICLR 2025), *Gated Delta Networks*
- Kimi Linear / Kimi Delta Attention (Moonshot AI, Oct 2025); Gated DeltaNet-2 (NVIDIA, NeurIPS 2026)
- Companion guide & dataset: `transformer_guide_part2.md`, `transformer_debates_tradeoffs.md`, `transformer_specs.csv`
