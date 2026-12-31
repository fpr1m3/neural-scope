---
tags: huginn, mor, ouro, hyperloop, arloop, inkling-2-mini, glm-5-4, looped-moe
---

# Ouro, Huginn, Mixture-of-Recursions, ARLoop & Hyperloop

Early looped Transformers drifted or stalled under dense weight tying. Modern designs pair Prelude-Core-Coda anchors, dynamic halting, Attention Residuals, and Looped-MoE—powering Inkling 2 Mini and GLM-5.4.

## Core Principle

Stable latent recursion decouples **entry/exit layers** from the **looped core** and replaces rigid additive residuals (`h + f(h)`) with **anchored, gated, or multi-stream cross-pass highways**. Think of passing a work-in-progress blueprint through a specialist workshop (`Core`) while pinning the original spec (`Prelude`) beside the workbench and calling distinct specialists (`MoE routing divergence`) on each pass.

Five architectural designs built that blueprint between 2025 and late 2026:

- **Huginn-3.5B (Geiping et al., Feb 2025):** Scaled a `(2, 4, 2)` *Prelude-Core-Coda (unique entry/exit flanking looped middle)* to `795B` tokens (`8` physical → `132` effective at mean `r̄ = 32`, `64+` test time; `h = 5280`, `55` heads). Prevents drift via **input-injected concatenation** `u⁽ᵗ⁾ = A · [s⁽ᵗ⁻¹⁾ ; e]` (`s⁽⁰⁾ ~ N(0, (2/5)·I)`), **Sandwich RMSNorm**, log-normal Poisson unroll with *Truncated BPTT (backpropagating only last `k` loops)* (`k = 8`), `mod-k` KV reuse, and zero-shot KL halting (`D_KL(p⁽ᵗ⁾ || p⁽ᵗ⁻¹⁾) < 5e-4`).
- **Mixture-of-Recursions / MoR (Bae et al., NeurIPS 2025):** Won with **Middle-Cycle** sharing and added **per-token dynamic depth routing** (`Expert-Choice` vs. causal `Token-Choice` with balancing loss) plus **recursion-wise selective KV caching** (early-exit tokens stop writing deeper KV slots).
- **Ouro 1.4B & 2.6B (Zhu et al., ByteDance Seed, Oct/Nov 2025):** Trained on `7.7T` tokens (`65,536` ctx). **Stage I** maximizes an entropy-regularized uniform ELBO across every exit depth `m ∈ {1..R}` (`∑ p_exit(m|x)·L_CE(y|s⁽ᵐ⁾) − β·H(p_exit)`); **Stage II** freezes weights and trains a halting gate triggering at `CDF(m | x) ≥ q`. Separate per-`(layer, pass)` KV slots stop multi-pass interference.
- **Hyperloop (Zeitoun et al., COLM 2026):** Wraps **mHC** (`4` parallel streams mixed via Sinkhorn-Knopp doubly stochastic `4×4` matrices) across the looped middle block—matching depth-matched baselines at **~50% fewer parameters** and holding accuracy under **4-bit PTQ**.
- **ARLoop-1.2B (Ohio State / Saarland, Nov 3, 2026):** Integrates **Sliding-Window Block AttnRes**—attending only over anchor `b₀` plus the last `W = 3` block states `{b_{t-3}, b_{t-2}, b_{t-1}, b₀}` to stop full-history AttnRes collapse for `R > 2`.

### Late-2026 Flagships: Inkling 2 Mini & GLM-5.4

Within 72 hours in November 2026, two releases proved **Looped-MoE** scales at both workstation and frontier sizes:

1. **Inkling 2 Mini (Thinking Machines Lab, Nov 20, 2026):** Purpose-built **26.4B total** sparse MoE (`8 of 128` experts, pruned from `8 of 384`, healed on `1T` distilled + `2.2T` RL tokens) packing **~20 GB** in **NVFP4** (middle MoE) + **MXFP8** (last 4 Coda layers). Topology: **`6` Prelude + `12` Middle looped `3×` (`36` eff.) + `6` Coda** (`24` physical → `48` effective). Active weights: **`3.4B` Pass 1** + `~1.0B` per extra pass = **`5.4B` unique active across 3 passes** (`12.6B` FLOP-equivalent). Key wins: middle-layer looping delivered **`1.51–1.91×` compute-equivalent gain** (vs. `1.24–1.36×` last-12, winning `27/28` evals), paired with **AttnRes + closed-init pass message gate** (`σ(w_msg · x + b_closed)` near `0`). Its variable-loop checkpoint (`TML-d24-varloop-research`) scales no-CoT horizon from `16s (1p) → 26s (2p) → 37s (3p) → 42s (5p) → 40s (10p)` and extrapolates to `10` passes on `N`-Hop graphs. Goodfire Research probes found **phase-specialized passes**: **Pass 1 drafts skeleton → Pass 2 repairs edge cases/types → Pass 3 verifies & resolves conflicts**.
2. **GLM-5.4 (Z.ai, Nov 23, 2026):** Upcycled an existing **750B MoE** (`GLM-5`) via continued pretraining—looping **`28` layers `2×`** to reach **2T–3T parameter intelligence** at **1M-token context**. Three systems tricks make it viable: **(1) Gated Progressive Updates** (conservative `g⁽¹⁾` in Pass 1, open `g⁽²⁾` on hard tokens in Pass 2), **(2) Hybrid Global-Sparse + Local-Sliding KV Cache** (Pass 1 global 1M sparse KV, Pass 2 local sliding window, nearly halving KV footprint), and **(3) Sparse Attention Index Reuse** (`0` extra index-selection cost on Pass 2). Cuts explicit CoT tokens **`10–14%`** on GPQA-Diamond & MMLU-Pro; reaches **`70–80 tok/s` peak** (`200 tok/s` off-peak).

## What Breaks (Failure Modes & Tradeoffs)

- **Naive full-history AttnRes collapses for `R > 2`:** High cosine similarity between consecutive loop states `s⁽ʳ⁾` and `s⁽ʳ⁻¹⁾` flattens full depth softmax—fixed by ARLoop's `W = 3` sliding window.
- **Knowledge capacity law:** Ouro's `Mano` diagnostics confirm looped models stay capped at **~2 bits/parameter** for raw fact memorization while excelling at multi-hop composition.
- **Opaque vs. phase-specialized states:** Logit/coda-lens probes (`2507.02199`) found Huginn-3.5B's intermediate states rarely spell human-readable CoT words; Inkling 2 Mini's Goodfire probes *did* expose distinct draft/repair/verify circuits, though latent thoughts still reduce raw text monitorability.
- **Latency & KV management:** Extra passes add linear step latency (and naive per-pass KV caches multiply memory), requiring MoR selective exit caches, `mod-k` sharing, or GLM-5.4's hybrid global/local KV reuse.

| Model | Date | Physical → Eff. Layers | Params (Total / Active) | Key Benchmark / Throughput |
| :---- | :--- | :--------------------- | :---------------------- | :------------------------- |
| **Huginn-3.5B** | Feb 2025 | `8 → 132` (`2 + 4×32 + 2`) | `3.5B / 3.5B` | `795B` tokens; zero-shot KL exit |
| **MoR-360M (Base)** | Jul 2025 | Middle-Cycle `N_R = 2` | `167M` non-emb vs. `315M` | NLL `2.7749` vs `2.7824`; `42.9%` vs `42.3%`; **`~2×` tok/s** |
| **Ouro-1.4B / 2.6B** | Oct 2025 | `24→96` / `48→192` (`R=4`) | `1.4B` / `2.6B` | Rivals `4B` / `8B–12B` dense (`7.7T` tokens) |
| **Nanbeige 4.2 3B** | Jul 2026 | `22 → 44` (`2×` full stack) | `3B / 3B` | Compact local 2-pass reasoning |
| **ARLoop-1.2B** | Nov 2026 | `24 → 72` (`R=3`) | `1.2B / 1.2B` | **`63.1%` vs `26.1%` GSM8K** vs Huginn-3.5B (`0.5T` tok) |
| **Inkling 2 Mini** | Nov 2026 | `24 → 48` (`6 + 12×3 + 6`) | `26.4B / 3.4B→5.4B` | **`79.2%` SWE-bench Verified**, `48.2%` DeepSWE v1.1; `68.0→48.6→37.8 tok/s` |
| **GLM-5.4** | Nov 2026 | `28` layers looped `2×` | `750B` MoE (`1M` ctx) | `10–14%` shorter CoT; `70–80` peak (`200` off-peak) tok/s |

## Minimal Concrete Example

Trace **Inkling 2 Mini** latency and active weights on an NVIDIA **DGX Spark** (`vLLM 0.35.0`, NVFP4 ~20 GB) across pass count `R`:

- **Pass 1 (`R = 1`, `3.4B` active):** `68.0 tok/s` (~`14.7 ms/tok`) — Prelude + Middle Pass 1 drafts code skeleton + Coda.
- **Pass 2 (`R = 2`, `~4.4B` unique active):** `48.6 tok/s` (~`20.6 ms/tok`, **`+5.9 ms`**) — Middle Pass 2 repairs edge cases/types via shifted MoE routing.
- **Pass 3 (`R = 3`, `5.4B` unique active):** `37.8 tok/s` (~`26.5 ms/tok`, **`+5.9 ms`**) — Middle Pass 3 verifies & resolves conflicts.

Inside `neural-scope`, you can inspect those exact Prelude → Loop → Coda visit schedules (`LoopSchedule`, `DemoLoopMoEInferenceEngine`) and compare `full_coda`, `block_final`, and `raw` Coda Lens projections plus per-pass MoE router turnover live.

## Connections

- [[reasoning-loops/universal-and-looped-transformers|Universal & Looped Transformers (Latent Depth)]]
- [[scaling-moe/mhc-and-attention-residuals|Manifold Hyper-Connections (mHC) & Attention Residuals]]
- [[scaling-moe/mixture-of-experts-routing|Mixture-of-Experts (MoE) & Switch Routing]]
- [[scaling-moe/quantization-and-nf4|4-Bit NF4 Quantization & Sparse Expert Dequantization]]
- [[reasoning-loops/react-and-agentic-ai|ReAct & Agentic AI Adaptation]]
- [[bridge-to-code/observing-moe-and-loops-in-neural-scope|Observing MoE & Loop Transformers in Neural Scope]]

## Primary Sources

- Raw source card: `transformer-memory-diffusion-looped-papers-2018-2026.md`
- `08_2025_Geiping_Huginn_Recurrent_Depth.pdf` — Geiping et al. (Feb 2025)
- `08_2025_Bae_Mixture_of_Recursions.pdf` — Bae et al. (NeurIPS 2025)
- `08_2025_Zhu_Ouro_Looped_Language_Models.pdf` — Zhu et al. / ByteDance Seed (Oct/Nov 2025)
- `08_2026_Zeitoun_Hyperloop_Transformers.pdf` — Zeitoun et al. (COLM 2026)
- `08_2026_ARLoop_Attention_Residuals_Looped.pdf` — ARLoop (Ohio State / Saarland, Nov 3, 2026)
- `08_2026_Looped_Transformers_Survey.pdf` — Le et al. (Nov 2026)
- Late-2026 releases: Inkling 2 Mini (Thinking Machines Lab, Nov 20, 2026) & Goodfire Research (Nov 2026); GLM-5.4 (Z.ai, Nov 23, 2026); Nanbeige 4.2 3B (Jul 2026)
- Companion guides & dataset: `transformer_guide_part3.md`, `transformer_debates_tradeoffs.md`, `transformer_specs.csv`
