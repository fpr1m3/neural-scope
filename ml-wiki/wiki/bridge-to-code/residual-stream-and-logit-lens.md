---
tags: interpretability, logit-lens, residual-stream, neural-scope, bridge-to-code
---

# Residual Stream & Live Logit Lens

Waiting for a transformer's final layer hides how next-token guesses evolve across depth. Projecting each layer's residual stream through final norm and `lm_head` exposes when the answer crystallizes.

## Core Principle

A decoder-only transformer treats the **residual stream** (shared additive vector bus across layers) as a running scratchpad: each attention and MLP block reads from it and adds an update back into the same coordinate space. Because every layer writes toward the final output basis, applying the model's final normalization layer and **unembedding head** (linear matrix mapping vectors to vocabulary) to an intermediate layer's state yields an early guess over the next token.

Tracking those layer-by-layer distributions with **entropy** (spread of probability across candidates) and **KL divergence** (distance between two probability distributions) relative to the final layer reveals two landmarks: whether the model is converging quickly on syntax or debating semantic alternatives late, and the exact **Crystallization Layer (`★ Lock`)** where the final argmax token first reaches rank `#1` and stays there. Architecture-specific output transforms—such as Granite's linear logit divisor or Gemma's **logit softcapping** (smooth tanh cap preventing extreme scores)—must be applied equally to every probed layer so probabilities stay comparable.

## How Neural Scope Implements It

- **Module discovery & projection (`neural_scope/hooks.py`):**
  - `find_final_norm()`, `find_lm_head()`, and `find_final_input()` locate the model's normalization module, output projection, and optional Attention Residuals mixing head during `TransformerHookBank.__init__()`.
  - `_make_layer_post_hook()` stores each logical visit's last-token hidden state in `self._res_buf[v]` (and Attention Residuals `block_states` in `self._block_states_buf[v]`).
  - `_project_hidden_to_logits()` runs `final_norm → lm_head`, then applies `text_config.logits_scaling` (division) and `text_config.final_logit_softcapping` (`tanh(logits / cap) * cap`).
  - `_apply_block_final_vec()` applies `final_input(block_states, partial_state)` before norm/unembedding on Attention Residuals models when `lens_mode != "raw"`.
- **Reverse-chunked GPU computation (`neural_scope/hooks.py` & `neural_scope/engine.py`):**
  - `TransformerHookBank._collect_logit_lens_gpu()` iterates layers in reverse chunks (`chunk_size=16`) so the final chunk defines `p_final`, `log_p_final`, and `target_id` first.
  - `PyTorchInferenceEngine._decode_step()` passes `final_logits=last_logits` and `coda_lens_mode=req_coda` into `self.hooks.collect()`, reusing the real forward pass's final logits without duplicating the last `lm_head` matmul.
  - Computes per-layer `topk_ids`, `topk_probs`, `target_probs`, `target_ranks`, normalized `entropy` (`[0, 1]`), `kl_to_final`, and `crystallize_layer` on-device, then performs one batched GPU→CPU transfer.
- **Interactive observatory (`neural_scope/static/logit_lens.js`, `index.html`):**
  - Rendered by `LogitLensRenderer` when toggling **Logit Lens (`L`)**.
  - **Layer Cascade** (`#lens-display-group`): Top-1..`#4` candidate tracks per layer, color-coded `RANK` column, dashed `★ L## LOCK` line, synchronized `p(target)` / `Entropy` / `KL` curves, cursor-anchored vertical zoom (`1.0×`–`6.0×`) locked 1:1 with the Layer Rail, and a compact hover loupe banner on tall stacks (rows `< 10.5px`).
  - **Token × Layer** matrix: Nostalgebraist-style timeline grid shaded by `#lens-metric-select` (`Prob + Lock`, `Entropy H`, `KL → Final`), with emerald crystallization frontier ticks, active token outline, soloed layer band, and amber divergence markers where sampling chose a runner-up.
  - Always-on **ambient sparkline** in `NEXT-TOKEN PROBS` (single-click to solo a layer; double-click to open Logit Lens) plus the `L## · Show Final` toggle pill.

## What Breaks (Failure Modes & Tradeoffs)

- **Early-layer basis mismatch:** Intermediate layers are not trained to pass directly into `final_norm` and `lm_head`; early rows often show high-entropy noise or syntactic placeholders before the representation aligns with the output basis.
- **Missing final norm fallback:** If `find_final_norm()` returns `None`, `TransformerHookBank.__init__()` logs a warning and projects raw unnormalized residual vectors into `lm_head`, distorting logit magnitudes and entropy calibration.
- **Attention Residuals & loop depth:** On architectures with `final_input` block mixing or looped cores, raw single-layer unembedding (`raw`) omits cross-block aggregation and post-loop coda layers. Switching `#coda-lens-select` (`full_coda`, `block_final`, `raw`) changes both readout fidelity and compute cost.
- **Sampled vs. argmax divergence:** Under `temperature > 0`, the generated token (`SMP`) can differ from the final argmax `target_id` (`MAX`). Logit Lens tracks `target_id` for `p(target)` and `RANK`, so UI badges (`SMP` / `MAX` and amber axis markers) are essential to avoid mistaking sampling noise for model uncertainty.
- **Chunked matmul overhead & rank display:** `chunk_size=16` bounds peak intermediate VRAM (~10 MB even at 152k–200k vocab), but running `lm_head` across all layers every token still adds FLOPs on CPU or memory-bound GPUs. In dense UI cells, target ranks beyond 999 display as `>999`.

## Minimal Concrete Example

Run `uv run neural-scope --demo` (or load a real dense/MoE model) and press **`L`** to enter **Logit Lens**:

1. Inspect **Layer Cascade** on a boilerplate continuation (e.g., punctuation or `" the"`): watch `p(target)` climb early and `★ L## LOCK` snap around `L12`–`L22` while `Entropy` drops.
2. Scrub to a semantic or code token: watch competing hypotheses hold `#1` through mid-layers before overturning into `target_id` late (`L32`–`L46`), with `KL → Final` dropping steeply only after the flip.
3. Switch to **Token × Layer**, change the metric dropdown from **`Prob + Lock`** to **`KL → Final`**, and click any `(token, layer)` cell to simultaneously scrub the timeline and solo that layer inside `NEXT-TOKEN PROBS` (`LAYER L## LOGIT LENS`).

## Connections

- [[deep-learning/residual-networks|Residual Networks (ResNet)]]
- [[transformers/pre-ln-and-training-stability|Pre-LN vs Post-LN & Training Stability]]
- [[scaling-moe/mhc-and-attention-residuals|Manifold Hyper-Connections (mHC) & Attention Residuals]]
- [[bridge-to-code/sparse-autoencoders-and-superposition|Sparse Autoencoders (SAEs) & Concept Steering]]
- [[bridge-to-code/observing-moe-and-loops-in-neural-scope|Observing MoE & Loop Transformers in Neural Scope]]

## Primary Sources

- `ml-wiki/raw/neural-scope-codebase-reference.md` — `neural_scope/hooks.py`, `neural_scope/engine.py`, `neural_scope/static/logit_lens.js`.
- `docs/logit-lens.md` — Live Logit Lens UI controls, Layer Cascade, and Token × Layer reference.
- `ml-wiki/raw/history-deep-learning-papers-2012-2026.md` — `05_2015_He_ResNet_Deep_Residual_Learning.pdf`.
- `ml-wiki/raw/transformer-core-attention-papers-2017-2026.md` — `02_2020_Xiong_PreLN_LayerNorm_Transformer.pdf`.
- `ml-wiki/raw/transformer-moe-residuals-hybrids-papers-2021-2026.md` — `05_2026_Kimi_Attention_Residuals.pdf`.
