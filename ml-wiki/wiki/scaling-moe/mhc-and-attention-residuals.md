---
tags: residuals, mhc, attnres, depth, sinkhorn-knopp, deepseek-v4
---

# mHC & Attention Residuals (2025–2026)

Single-stream residual sums add every layer at weight 1.0, diluting deep features as norms grow `O(√L)`. mHC and AttnRes rewire depth into bounded parallel lanes or selective attention.

## Core Principle

Adding every layer blindly into a single hallway (`hₗ = h₀ + ∑ fⱼ(Norm(h_{j-1}))`) creates acoustic glare: by layer 80, crisp early lexical signals drown under `O(√L)` accumulated roar (*Curse of Depth*). Two 2025–2026 designs replace that single rigid pipe:

1. **mHC — Manifold-Constrained Hyper-Connections (DeepSeek, Dec 2025 / Jan 2026):** Expands the residual highway from `ℝ^d` into `n_hc` parallel lanes (`Xₗ ∈ ℝ^(n_hc × d)`, typically `n_hc = 4`) updated via learned mixing matrices `X_{l+1} = Bₗ Xₗ + Cₗ Fₗ(Aₗ Xₗ)`. Instead of leaving `Bₗ` unconstrained, mHC projects `Bₗ` onto the *Birkhoff polytope (doubly-stochastic matrix manifold, rows/cols sum to 1)* using 20 iterations of **Sinkhorn-Knopp** starting from `M⁽⁰⁾ = exp(B̃ₗ)`. Think of four insulated express lanes meeting at strictly conservation-balanced roundabouts. Because doubly-stochastic matrices are closed under multiplication and satisfy `‖Bₗ‖₂ ≤ 1`, variance stays strictly bounded across hundreds of layers—and across recurrent loops (**Hyperloop**).

2. **Attention Residuals / AttnRes (Moonshot AI / Kimi, Mar 2026):** Asks why Transformers use content-based attention across *sequence tokens* yet blind uniform summation across *layer depth*. **Full AttnRes** lets sublayer `i` query all prior outputs `z₀..z_{i-1}` via a learned *pseudo-query (single fixed depth-lookup vector)* `qᵢ ∈ ℝ^d`:

```text
α_{i,j} = softmax_j(qᵢᵀ RMSNorm(zⱼ)),    hᵢ = ∑_{j=0}^{i-1} α_{i,j} zⱼ
```

To keep pipeline-parallel memory light, **Block AttnRes** groups consecutive sublayers into `N` coarse block sums (`bₙ = ∑ zⱼ`, typically `N ≈ 8`), attending over completed block summaries plus the current partial block—cutting depth-cache overhead from `O(L · d)` to `O(N · d)` while matching Full AttnRes (`~1.25×` equivalent compute efficiency).

## What Breaks (Failure Modes & Tradeoffs)

- **Unconstrained Hyper-Connections blow up:** ByteDance's raw Hyper-Connections boosted expressivity, but unconstrained `Bₗ` eigenvalues drifted from `1.0`, causing composite product explosion (`∏ Bₗ`) and catastrophic loss spikes at scale.
- **mHC systems overhead:** Running Sinkhorn-Knopp and 4-lane reads adds bandwidth pressure, cut to **`~6.7%` training overhead at `n_hc = 4`** via fused recomputation kernels and sigmoid-bounded `Aₗ = σ(Ã)`, `Cₗ = 2σ(C̃)`.
- **Full AttnRes cache wall:** Storing every prior layer output `z₀..z_{L-1}` costs `O(L · d)` activations across pipeline stages; Block AttnRes (`N ≈ 8`) or **sliding-window AttnRes** (`b₀` + last `W = 3` states in **ARLoop-1.2B**) fixes memory growth.
- **Where they landed:** mHC underpins **DeepSeek-V4** (`1.6T / 49B` Pro, `284B / 13B` Flash); AttnRes unlocked **ARLoop-1.2B** (beating Huginn-3.5B `63.1%` vs. `26.1%` on GSM8K at `0.5T` tokens) and **Inkling 2 Mini** (closed-init pass message gate, `79.2%` SWE-bench Verified).

## Minimal Concrete Example

Inspect a toy `n_hc = 2` mHC mixing step after Sinkhorn-Knopp projection:

- Raw unconstrained logits `B̃` exponentiate to positive `M⁽⁰⁾` with rows `(2.0, 1.0)` and `(1.0, 3.0)`.
- After 20 alternating column and row normalizations, Sinkhorn-Knopp converges to doubly-stochastic `Bₗ` with rows `(0.7101, 0.2899)` and `(0.2899, 0.7101)`.
- **Conservation check:** Row sums = `1.0`, column sums = `1.0`, spectral norm `‖Bₗ‖₂ = 1.0`, and eigenvalues are `{1.0, 0.4202}`. Multiply `Bₗ` across `100` layers (`Bₗ¹⁰⁰`): eigenvalues stay in `[~2.2×10⁻³⁸, 1.0]`—never exploding above `1.0`!

For Block AttnRes at depth `8` with `N = 3` completed blocks + partial sum (`4` tensors `[B, T, d]`): a single learned vector `q₈` (`[d]`) scores all 4 normalized summaries via `einsum("d,mbtd->mbt")`, letting layer 8 pull crisp lexical features straight from `h₀` (`b₀`) without shouting through layers `1–7`.

## Connections

- [[deep-learning/residual-networks|Residual Networks]] — introduced the single-stream identity skip `x + f(x)` that lasted a decade before mHC and AttnRes.
- [[transformers/pre-ln-and-training-stability|Pre-LN, RMSNorm & SwiGLU]] — documents the `O(√l)` Curse of Depth norm growth that directly motivated 2026 residual overhauls.
- [[scaling-moe/deepseek-mla-and-moe|DeepSeek MLA & MoE]] — integrates mHC across DeepSeek-V4's `1.6T` Pro and `284B` Flash backbones.
- [[reasoning-loops/ouro-huginn-mor-and-arloop|Ouro, Huginn, MoR & ARLoop]] — relies on sliding-window AttnRes (ARLoop) and closed-init AttnRes gates (Inkling 2 Mini) to stop self-interference across loops.

## Primary Sources

- Raw source card: `ml-wiki/raw/transformer-moe-residuals-hybrids-papers-2021-2026.md`
- DeepSeek-AI (2025), *mHC: Manifold-Constrained Hyper-Connections* (`05_2025_DeepSeek_mHC_Manifold_Hyper_Connections.pdf`)
- Moonshot AI / Kimi Team (2026), *Attention Residuals* (`05_2026_Kimi_Attention_Residuals.pdf`)
- Companion specs: `transformer_guide_part2.md`, `transformer_specs.csv`, and `transformer_debates_tradeoffs.md` (Debates 4 & 9)
