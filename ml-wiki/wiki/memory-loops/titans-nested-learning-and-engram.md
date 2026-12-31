---
tags: titans, nested-learning, hope, engram, test-time-memory, conditional-lookup
---

# Titans, Nested Learning (Hope) & Engram Memory

Transformers blur static world trivia and dynamic runtime facts inside the same FFNs. Titans updates a deep MLP at test time via surprise gradients, while Engram offloads static N-grams to O(1) hash tables.

## Core Principle

Separate **dynamic contextual learning** from **static encyclopedic lookup** rather than forcing identical dense weights to do both. Two 2025–2026 research programs split this job from opposite directions:

1. **Dynamic Test-Time Optimization — Titans & Hope:** Replace shallow linear matrix states (`ℝ^(d×d)`) with a deep multi-layer MLP `Mₜ` whose weights update *during inference* via chunked mini-batch gradient descent. The gradient norm `‖∇ℓ‖` acts as a *surprise metric (error spike measuring unexpected tokens)*: routine tokens produce tiny gradients and leave memory alone, while unexpected facts trigger momentum-smoothed writes:

```text
ℓ(M; kₜ, vₜ) = ‖M(kₜ) − vₜ‖²
Sₜ = ηₜ Sₜ₋₁ − θₜ ∇ℓ(Mₜ₋₁; kₜ, vₜ)     # surprise momentum buffer
Mₜ = (1 − αₜ) Mₜ₋₁ + Sₜ                # forgetting + surprise update
```

   Chunked tensorization keeps training parallel while scaling past **2M tokens** across three wiring modes: **MAC** (Memory as Context), **MAG** (Memory as Gate), and **MAL** (Memory as Layer). **Nested Learning / Hope (NeurIPS 2025)** generalizes this view: architecture and optimizer are *nested optimization loops* running at different frequencies, pairing self-modifying delta-rule memory with a **Continuum Memory System (CMS)** of fast, medium, and slow MLP blocks.

2. **Static Conditional Lookup — DeepSeek Engram (Jan 2026):** Stop burning active GPU FLOPs reconstructing static entities and multi-token idioms. Insert deterministic `O(1)` multi-head hashed N-gram embedding tables (e.g., `~100B+` parameters in host CPU RAM, prefetchable asynchronously over PCIe):
   - **Tokenizer compression:** Collapse surface variants (`"DeepSeek-V4"`, `"deepseek v4"`) into canonical IDs.
   - **Multi-head N-gram hashing:** Compute `K` hash indices over 2-gram and 3-gram suffixes ending at token `t`.
   - **Context-aware gating:** Align retrieved vector `eₜ` with hidden state `hₜ` via `αₜ = σ(Norm(hₜ)ᵀ Norm(W_K eₜ) / √d)`.

Think of **Titans/Hope** as a field anomaly detector rewriting flashcards whenever an intrusion surprises its baseline, and **Engram** as a pre-indexed threat-intel lookup table in host RAM so neural cores stay focused on reasoning.

## What Breaks (Failure Modes & Tradeoffs)

- **Static capacity waste in pure neural memory:** Training MoE experts or online MLP gradients to memorize billions of static spellings and trivia wastes active compute—DeepSeek's empirical **U-shaped allocation law** finds the sweet spot splits sparse parameter budgets **~75–80% MoE conditional computation** vs. **~20–25% Engram lookup memory**.
- **No online adaptation in Engram:** Hash tables are frozen after training; they cannot store novel runtime overrides, shifting codebases, or out-of-distribution skills appearing mid-session.
- **Systems complexity & forgetting:** Titans requires chunked inner-loop optimization and careful decay tuning (`αₜ, ηₜ, θₜ`), while Engram relies on host-RAM capacity and PCIe async prefetching to hide lookup latency. Hope's multi-timescale CMS directly targets *catastrophic forgetting (new learning erasing older skills)* in continual learning.

## Minimal Concrete Example

Contrast two tokens entering a `100B`-sparse-budget model (`~78B` MoE compute + `~22B` Engram lookup, following the U-shaped law) paired with a Titans long-term block:

| Incoming Token Event | Engram (`O(1)` Hash Lookup) | Titans (`Mₜ` Surprise Gradient) |
| :------------------- | :-------------------------- | :------------------------------ |
| Familiar idiom: `"DeepSeek-V4"` | Canonicalizes surface form → `K` 2/3-gram hashes fetch static embedding `eₜ` → context gate `αₜ` passes it into residual | Prediction matches expectation → `‖∇ℓ‖ ≈ 0.02` → `Sₜ` barely moves; memory stays intact |
| Runtime override: `"port_override = 9443"` | Unknown binding → hash lookup adds no useful prior (`αₜ` gates down) | Large error spike → `‖∇ℓ‖ ≈ 4.8` → writes association into `Sₜ` and `Mₜ` for recall 1M tokens later |

Static trivia skips expensive reasoning layers, while genuinely surprising session state gets captured online.

## Connections

- [[memory-loops/gated-delta-networks|Gated Delta Networks & Hybrid Attention]]
- [[memory-loops/state-space-models-and-mamba2|State Space Models & Mamba-2 (SSD)]]
- [[scaling-moe/mixture-of-experts-routing|Mixture-of-Experts (MoE) & Switch Routing]]
- [[scaling-moe/deepseek-mla-and-moe|DeepSeek-V2/V4: MLA & Fine-Grained MoE]]
- [[reasoning-loops/ouro-huginn-mor-and-arloop|Ouro, Huginn, Mixture-of-Recursions, ARLoop & Hyperloop]]

## Primary Sources

- Raw source card: `transformer-memory-diffusion-looped-papers-2018-2026.md`
- `07_2024_Behrouz_Titans_Test_Time_Memory.pdf` — Ali Behrouz et al. (Google Research, 2024 / Jan 2025)
- `07_2025_Behrouz_Nested_Learning_Hope.pdf` — Ali Behrouz et al. (NeurIPS 2025)
- `07_2026_DeepSeek_Engram_Conditional_Memory.pdf` — DeepSeek-AI (Jan 2026)
- Companion guide & dataset: `transformer_guide_part2.md`, `transformer_debates_tradeoffs.md`, `transformer_specs.csv`
