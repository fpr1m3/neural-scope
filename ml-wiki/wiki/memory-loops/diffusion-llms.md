---
tags: diffusion-llm, llada, diffusiongemma, mercury-2, non-autoregressive, block-diffusion
---

# Diffusion LLMs (LLaDA & DiffusionGemma)

Autoregressive LLMs emit one token per forward pass, stalling GPUs on memory bandwidth and locking in early mistakes. Masked discrete diffusion denoises entire token blocks in parallel for 1,000–1,500 tok/s decoding.

## Core Principle

Replace left-to-right token emission with **iterative parallel unmasking** across a bidirectional canvas. Instead of a mechanical typewriter firing one full GPU pass per keystroke, a diffusion LLM develops an entire block like a Polaroid photo—locking high-confidence anchors first and refining uncertain tokens across `S ≪ T` denoising passes.

In *masked discrete diffusion (corrupting tokens to `<mask>` and predicting them)*, formalized at LLM scale by **LLaDA 8B (Feb 2025)**:

- **Forward corruption:** Independently replace each token in `x₀` with `<mask>` at probability `t ~ Uniform(0, 1)` to produce `xₜ`.
- **Bidirectional denoising:** A Transformer with **no causal mask** predicts every masked slot simultaneously, minimizing weighted cross-entropy `−(1/t) · ∑_{masked} log p_θ(x₀ⁱ | xₜ)`.
- **Generation loop:** Start from a block of `<mask>` tokens, run one forward pass predicting all positions in parallel, commit the highest-confidence subset (optionally re-masking uncertain tokens), and repeat across `S ≪ T` steps.

Because every token sees both left and right context during refinement, masked diffusion naturally handles any-order infilling, global planning, and bidirectional self-correction—mitigating the *reversal curse (failing to recall reversed "B is A" facts)*.

## What Breaks (Failure Modes & Tradeoffs)

- **Prefix KV caching & variable-length streaming:** Pure full-sequence bidirectional diffusion breaks standard causal prefix KV caching. **DiffusionGemma (Jul 2026)** resolves this with **block-256 causal-diffusion hybrids**—completed prefix blocks keep KV caches while the active 256-token block denoises in parallel (and the model retains a switch back to AR decoding).
- **Simultaneous commitment collisions:** Unmasking too many interdependent slots in one pass can create grammatical or logic clashes; confidence-thresholded scheduling and remasking trade step count `S` against coherence.
- **Training from scratch vs. AR conversion:** Pretraining LLaDA from scratch took **2.3T tokens**. DiffusionGemma proved you can instead fine-tune an existing AR MoE (**Gemma 4 MoE**) using **<10% of the AR pretraining token budget** (Stage 1 bidirectional denoising SFT → Stage 2 RL + sampler distillation).

| Diffusion LLM | Date | Backbone / Params | Strategy | Throughput / Key Spec |
| :------------ | :--- | :---------------- | :------- | :-------------------- |
| **LLaDA 8B** | Feb 2025 | `8B` (32 layers, `4096` ctx) | Full bidirectional masked diffusion from scratch | Trained on `2.3T` tokens; solves reversal curse |
| **DiffusionGemma** | Jul 2026 | Gemma 4 MoE (`25.2B / 3.8B` active) | Block-256 hybrid diffusion-AR (`<10%` AR budget) | `~20 tok/pass`; **`~1,500 tok/s`** on 1× H100 (vLLM) |
| **Mercury 2 & 2.5** | 2026 | Commercial reasoning diffusion LLM | Parallel-refinement reasoning | **`1,000+ tok/s`** (`>5×` faster than fast AR LLMs) |

## Minimal Concrete Example

Generate an 8-token Python header in **3 parallel denoising steps** instead of **8 sequential AR passes**:

```text
Step 0: [M]   [M]  [M] [M] [M] [M] [M] [M]
Step 1: def   [M]  (   [M]  ,  [M] )   :     # lock high-confidence syntax anchors
Step 2: def   add  (   a    ,  b   )   :     # fill coupled identifier slots in parallel
Step 3: def   add  (   a    ,  b   )   :     # verify / re-mask check — done in 3 passes
```

In this toy canvas, parallel unmasking trims forward passes from `8 → 3` (`2.7×`); at block-256 production scale, DiffusionGemma averages **~20 tokens per pass**, shifting decode from memory-bound token streaming toward compute-dense parallel matrix work.

## Connections

- [[deep-learning/diffusion-and-alphafold2|Diffusion Models & AlphaFold 2]]
- [[transformers/attention-is-all-you-need|Attention Is All You Need (2017)]]
- [[transformers/gqa-and-kv-cache|Grouped-Query Attention (GQA) & KV Cache]]
- [[reasoning-loops/universal-and-looped-transformers|Universal & Looped Transformers (Latent Depth)]]

## Primary Sources

- Raw source card: `transformer-memory-diffusion-looped-papers-2018-2026.md`
- `07_2025_Nie_LLaDA_Diffusion_LLM.pdf` — Nie et al. (Renmin / Ant Group, Feb 2025)
- `07_2026_DeepMind_DiffusionGemma.pdf` — Google DeepMind (Jul 2026)
- Mercury 2 & 2.5 — Inception Labs (2026)
- Companion guide & dataset: `transformer_guide_part2.md`, `transformer_debates_tradeoffs.md`, `transformer_specs.csv`
