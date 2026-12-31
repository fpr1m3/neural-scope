---
tags: transformers, normalization, rmsnorm, swiglu, stability
---

# Pre-LN, RMSNorm & SwiGLU (2019–2023)

Deep Post-LN Transformers destabilize at startup because every norm rescales the main residual highway. Moving normalization onto the branch, dropping mean centering, and gating the FFN formed the modern dense block.

## Core Principle

A deep Transformer stays trainable early in optimization when gradients have an unobstructed identity highway from the loss back to token embeddings. Putting normalization *inside* each sublayer branch rather than *on* the trunk works like isolating circuit breakers on side streets so a surge on one block never resets the main power bus.

Between 2019 and 2023 (crystallized in PaLM 2022 and LLaMA-65B 2023), three tightly coupled upgrades replaced the 2017 Vaswani block:

- **Pre-LN (Xiong et al., 2020):** Shifts normalization from `hₗ₊₁ = LN(hₗ + f(hₗ))` (Post-LN) to `hₗ₊₁ = hₗ + f(LN(hₗ))`, keeping `∂h_L / ∂h₀ = I + ...` intact without fragile learning-rate warmup.
- **RMSNorm (Zhang & Sennrich, 2019):** Drops *mean centering (subtracting average feature value)* and bias `β`, computing `y = (x / √(mean(x²) + ε)) ⊙ γ`. Halving global reductions across `d_model` speeds normalization kernels by **7%–64%**.
- **SwiGLU (Shazeer, 2020):** Replaces the two-matrix ReLU FFN with a *gated linear unit (multiplicative signal valve)* using `SiLU(z) = z · σ(z)`:

```text
SwiGLU(x) = (SiLU(x W_gate) ⊙ (x W_up)) W_down
```

Because SwiGLU adds a third matrix, engineers shrink intermediate width `d_ff` from `4 d_model` to roughly `(8/3) d_model` (rounded to a multiple of `128` or `256`), matching parameter count and FLOPs while consistently lowering perplexity.

## What Breaks (Failure Modes & Tradeoffs)

- **Post-LN gradient imbalance:** Mean-field analysis (Xiong et al., 2020) shows expected Post-LN gradient norms blow up near the output layer relative to early layers, crashing training without carefully tuned warmup schedules.
- **Pre-LN "Curse of Depth" (dilution):** Unbounded unit-weight summation makes residual norms grow monotonically as `O(√l)` across layers. Because `RMSNorm(hₗ)` divides out that growing scale, deeper layers contribute progressively smaller *relative* updates and become nearly interchangeable.
- **Mean-centering overhead in LayerNorm:** In memory-bandwidth-bound layers, extra passes to compute mean `μ` waste HBM traffic for negligible accuracy gain.
- **Mitigation evolution:** Sandwich-LN (normalizing both input and output of a sublayer) appeared in Gemma, Huginn-3.5B, and Ouro-1.4B/2.6B; frontier 2026 stacks escalated to mHC and Attention Residuals to rewire the residual highway itself.

| Model | Year | Norm / Act / Pos | Residual Style | Scale |
| :--- | :--- | :--- | :--- | :--- |
| GPT-2 XL / GPT-3 | 2019–2020 | Pre-LN / GELU / Learned Abs PE | Identity Pre-LN | `1.5B` / `175B` |
| PaLM | 2022 | Pre-LN / SwiGLU / RoPE | Parallel Attn+FFN | `540B`, `118` layers |
| LLaMA-65B | 2023 | Pre-RMSNorm / SwiGLU / RoPE | Identity Pre-LN | `65.2B`, `80` layers |
| Huginn-3.5B / Ouro-2.6B | 2025 | Sandwich RMSNorm / SiLU or SwiGLU / RoPE | Sandwich + Loop | `132` / `192` eff. layers |

## Minimal Concrete Example

Compare FFN parameter counts at `d_model = 4096` (a single token vector `x` of shape `[1, 1, 4096]`):

- **ReLU FFN (`d_ff = 4 × 4096 = 16,384`):** 2 matrices (`W₁`, `W₂`) → `2 × 4096 × 16,384 = 134,217,728` params (`134.2M`).
- **SwiGLU FFN (`d_ff = round((8/3) × 4096) = 10,922 → 11,008`, multiple of 256):** 3 matrices (`W_gate`, `W_up`, `W_down`) → `3 × 4096 × 11,008 = 135,266,304` params (`135.3M`).

Parameter budget matches within `<1%`, while multiplicative gating lets `W_gate` suppress noisy dimensions dynamically. For norm scale growth on the residual trunk, if each unit-variance sublayer adds uncorrelated energy, norm climbs from `1` at layer 1 to `√64 = 8` at layer 64—so a fresh unit-norm update shifts direction by only `~1/8` (`12.5%`).

## Connections

- [[deep-learning/residual-networks|Residual Networks]] — introduced the additive skip connection `x + f(x)` that Pre-LN keeps free of normalization.
- [[transformers/attention-is-all-you-need|Attention Is All You Need]] — original Post-LN, LayerNorm, and ReLU block whose startup fragility Pre-LN fixed.
- [[transformers/rope-positional-encoding|RoPE Positional Encoding]] — the relative-position partner paired with Pre-RMSNorm and SwiGLU in the LLaMA block recipe.
- [[scaling-moe/mhc-and-attention-residuals|mHC & Attention Residuals]] — 2025–2026 residual overhauls built specifically to cure Pre-LN's `O(√l)` Curse of Depth.
- [[reasoning-loops/ouro-huginn-mor-and-arloop|Ouro, Huginn, MoR & ARLoop]] — looped models relying on Sandwich-LN and depth attention to stay stable across `96–192` effective layers.

## Primary Sources

- Raw source card: `ml-wiki/raw/transformer-core-attention-papers-2017-2026.md`
- Xiong et al. (2020), *On Layer Normalization in the Transformer Architecture* (`02_2020_Xiong_PreLN_LayerNorm_Transformer.pdf`)
- Zhang & Sennrich (2019), *Root Mean Square Layer Normalization* (cited in `transformer_guide_part1.md`)
- Shazeer (2020), *GLU Variants Improve Transformer* (`02_2020_Shazeer_GLU_Variants_SwiGLU.pdf`, cited in `transformer_guide_part1.md`)
- Companion specs: `transformer_specs.csv` and `transformer_debates_tradeoffs.md` (Debate 4)
