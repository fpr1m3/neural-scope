---
tags: deepseek, mla, moe, kv-cache, matrix-absorption, muon
---

# DeepSeek MLA & MoE (2024–2026)

Standard GQA shrinks the KV cache by sharing heads, losing per-head detail. DeepSeek pairs low-rank Multi-Head Latent Attention (cutting KV 93.3% via matrix absorption) with fine-grained shared-plus-routed MoE.

## Core Principle

Instead of caching giant expanded key and value matrices for every head—or crudely discarding distinct heads like GQA—**MLA (Multi-Head Latent Attention)** caches a single tiny *compressed latent vector (shared low-rank bottleneck state)* `c_KV = hₜ W_DKV` per token. Think of storing a compact hologram seed in the warehouse and baking the decompression lens directly into the reader so you never have to unzip the file in memory.

Two algebraic identities make MLA fast at inference:

- **Matrix Absorption:** Instead of multiplying `c_KV` by `W_UK` and `W_UV` at every decode step to inflate full keys and values, inference pre-multiplies `W_UK` into `W_Q` (`W_Q' = W_Q W_UKᵀ`) and `W_UV` into `W_O`. Attention operates directly on `c_KV`, giving `128` heads full-rank expressivity at **`~2.25` heads equivalent KV bandwidth**.
- **Decoupled RoPE:** Inserting a position-dependent rotation `Rₘ` between `W_Q` and `W_UK` destroys matrix associativity (`W_Q Rₘᵀ Rₙ W_UK`). MLA splits each query and key into position-free compressed content (`nope`) plus a small shared `64`-dim rotary branch (`k_rope`).

On the FFN side, **DeepSeekMoE** splits FFNs into fine-grained routed experts (e.g., `256` routed, top-`8` active) alongside always-on **shared experts** that absorb universal grammar and common facts so routed experts specialize cleanly. DeepSeek-V3 replaced competing auxiliary balance losses with dynamic per-expert selection biases `bᵢ` (`TopK(sᵢ + bᵢ)`), paired with *Multi-Token Prediction (MTP, predicting multiple future tokens)*, FP8, and DualPipe training.

## What Breaks (Failure Modes & Tradeoffs)

- **Naive RoPE breaks absorption:** If RoPE rotates the full projected key `W_UK c_KV`, every past token requires regenerating `K` on the fly—erasing MLA's bandwidth win. Decoupled `k_rope` restores legal absorption while adding only `64` dims per token.
- **Scale & evolution (V2 → V3 → V4):**
  - **DeepSeek-V2 (May 2024):** `236B` total / `21B` active, `60` layers, `128K` context—achieved **`93.3%` KV cache reduction** vs. MHA while outperforming standard MHA.
  - **DeepSeek-V3 (Dec 2024):** `671B` total / `37B` active, `61` layers, `128K` context—added aux-loss-free balancing, MTP, and FP8 DualPipe.
  - **DeepSeek-V4 (Apr 2026):** Pro (`1.6T / 49B`) and Flash (`284B / 13B`) over `32T–33T` tokens replaced pure dense MLA with **CSA+HCA+SWA** (cutting 1M-context KV to `10%` of V3.2, `~2%` of BF16 GQA-8; Flash uses `10%` FLOPs / `7%` KV of V3.2), added **mHC** residuals, early **Hash-routed MoE**, `√(Softplus)` gating, clamped SwiGLU, FP4 QAT on routed experts, and the **Muon optimizer** (orthogonalizing 2D updates via Hybrid Newton-Schulz).
- **Prefill vs. decode absorption:** Matrix absorption shines during memory-bound decode (`B = 1`), whereas compute-bound long prefill can still materialize expanded `K, V` when Tensor Core efficiency wins.

## Minimal Concrete Example

Compare per-token KV storage dimensions at `H = 128` heads, `dₕ = 128` (one layer, before byte width):

- **Standard MHA (`K` + `V`):** `2 × 128 × 128 = 32,768` dims stored per token.
- **DeepSeek MLA (`c_KV` + shared `k_rope`):** `512 + 64 = 576` dims stored per token (**`56.9×` fewer raw dims**; ~`2.25` heads equivalent vs. MHA/GQA baselines).

During decode for one token query `q_nope` (`[1, 128, 1, 128]`), absorbing `W_UK` (`[128, 128, 512]`) yields `q' = q_nope W_UK` (`[1, 128, 1, 512]`), which dots straight against the cached `c_KV` (`[1, 1, T, 512]`)—never allocating `[1, 128, T, 128]` in HBM.

## Connections

- [[transformers/gqa-and-kv-cache|GQA & KV Cache]] — head-sharing baseline that MLA supersedes via low-rank joint latent compression.
- [[transformers/rope-positional-encoding|RoPE Positional Encoding]] — explains why positional rotations must be decoupled into a `64`-dim branch to preserve matrix absorption.
- [[scaling-moe/mixture-of-experts-routing|Mixture-of-Experts Routing]] — covers the Switch/Mixtral lineage and aux-loss-free bias mechanics used in DeepSeekMoE.
- [[transformers/gated-and-sparse-attention|Gated & Sparse Attention]] — details DeepSeek-V4's CSA+HCA successor pushing 1M-token KV down to `10%` of V3.2.
- [[scaling-moe/mhc-and-attention-residuals|mHC & Attention Residuals]] — DeepSeek-V4's doubly-stochastic multi-stream residual highway replacing single-stream Pre-LN.

## Primary Sources

- Raw source card: `ml-wiki/raw/transformer-moe-residuals-hybrids-papers-2021-2026.md`
- DeepSeek-AI (2024), *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model* (`04_2024_DeepSeekV2_MLA_and_DeepSeekMoE.pdf`)
- DeepSeek-AI (2024), *DeepSeek-V3* (cited in `transformer_guide_part1.md` and `transformer_specs.csv`)
- DeepSeek-AI (2026), *DeepSeek-V4* (`04_2026_DeepSeekV4_Million_Token_Context.pdf`)
- Companion specs: `transformer_guide_part1.md`, `transformer_specs.csv`, and `transformer_debates_tradeoffs.md` (Debate 3)
