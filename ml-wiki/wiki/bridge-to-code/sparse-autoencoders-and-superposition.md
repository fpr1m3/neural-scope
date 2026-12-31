---
tags: interpretability, sae, superposition, steering, neural-scope, bridge-to-code
---

# Sparse Autoencoders (SAEs) & Concept Steering

Individual transformer neurons pack unrelated concepts into shared directions. Sparse Autoencoders (SAEs) expand a layer's vector into an overcomplete sparse dictionary so features separate and steer cleanly.

## Core Principle

Transformers face **superposition** (packing more features than hidden dimensions), which makes raw neurons exhibit **polysemanticity** (one neuron firing for unrelated topics). A Sparse Autoencoder projects a dense layer vector $x$ into a much wider **overcomplete dictionary** (wider feature layer than hidden dimension), applies a sparsity gate so only a few dozen features fire per token, and reconstructs $\hat{x}$ back in residual space to isolate **monosemantic features** (directions responding to one clear concept).

Three sparsity gates are common: **JumpReLU** (gate zeroing pre-activations below learned threshold), **TopK / BatchTopK** (keeping only the $k$ strongest positive activations), and plain **ReLU** (zeroing negatives with L1 training penalties). Two live health gauges tell you whether the dictionary faithfully captures the hidden state: **L0 sparsity** (count of nonzero active features per token) and **FVE** (fraction of input variance reconstructed accurately). Once decomposed, causal concept steering simply adds, subtracts, or cancels a single decoder row $W_{\text{dec}}[f]$ inside the forward pass.

## How Neural Scope Implements It

- **Universal SAE engine & presets (`neural_scope/sae.py`):**
  - `SAESpec` validates `hf`, `local`, `toy`, and `demo` sources and auto-infers `layer` when `layer = -1` from `config.json` (`hf_hook_point_in`, `hook_name`) or filename patterns (`layer_13_...`).
  - `SAE_PRESETS` bundles compatibility-sorted presets: **Gemma Scope 2** (`google/gemma-scope-2-1b-it` L7/L13/L22, `google/gemma-scope-2-4b-it` L17), **Gemma Scope 1** (`google/gemma-scope-2b-pt-res` L20), and an instant **In-Memory Toy SAE** (`topk`, `d_sae=1024`).
  - `SparseAutoencoder` registers `w_enc`, `b_enc`, `w_dec`, `b_dec`, and optional `threshold` buffers; `encode()` implements `jumprelu`, `topk`, and `relu`; `decode()` maps sparse acts back to `d_model`; `analyze_token()` returns `l0`, `fve`, `recon_cos`, and ranked `top_features`.
  - `DEMO_SAE_CONCEPTS` and `DemoSAEAnalyzer` provide a zero-download simulated 16k JumpReLU SAE with 16 curated semantic concepts in `--demo` and `--demo-moe`.
  - `SAESteerEntry` and `SAESteeringManager` (`set_feature()`, `remove_feature()`, `clear()`, `snapshot()`, `summary()`) manage thread-safe causal directives (`boost`, `suppress`, `ablate`). `SparseAutoencoder.compute_steering_delta()` sums `±strength * w_dec[f]` for `boost`/`suppress`, or runs `encode()` on the fly and subtracts `-cur_val * w_dec[f]` for `ablate`.
  - `NeuronpediaLabelCache` asynchronously fetches and caches human-readable concept descriptions and URLs; `load_sae_from_spec()` detects `[d_model, d_sae]` vs. transposed tensor layouts without reloading the LLM.
- **Forward-hook integration (`neural_scope/hooks.py`):**
  - `TransformerHookBank.set_sae()`, `set_sae_steering()`, and `clear_sae()` hot-plug or detach SAEs on the live model.
  - `_apply_sae_steering_tensor()` checks `sae.hook_target == target and sae.layer == layer_idx`, computes `delta`, and adds it onto the last token slice (`out[0, -1, :]` or `out[-1, :]`).
  - `collect()` calls `self._sae.analyze_token(...)` using `self._mlp_buf` or `self._res_buf` at `self._sae.layer`.
- **APIs & UI (`neural_scope/server.py`, `neural_scope/static/sae_viz.js`, `index.html`):**
  - REST endpoints `GET /api/sae`, `POST /api/sae/load`, `POST /api/sae/unload`, and WebSocket commands `list_sae`, `load_sae`, `unload_sae`, `steer_sae`, plus asynchronous `sae_labels` broadcasts.
  - `SAERenderer` drives **SAE Features (`S`)** with **Active Concepts** (`concepts`) and **Concept Timeline** (`timeline`, Token × Feature heatmap), alongside the **`SAE ▾`** zero-reload hot-plug modal and **`SAE CONCEPTS & STEERING`** inspector (`L0 Active`, `Recon FVE`, `Steer α` slider `10`–`500`, `+ Boost`, `− Suppress`, `0 Ablate`, `NP ↗` links, and click-to-pin syncing with `LIVE OUTPUT` and `ATTENTION ARCS`).

## What Breaks (Failure Modes & Tradeoffs)

- **Reconstruction error ("dark matter"):** Even well-trained JumpReLU SAEs leave small residuals unmodeled (Gemma Scope 2 typically reaches `98%–99.3%` `FVE` and `0.99+` `recon_cos`). If `FVE` drops sharply on a custom checkpoint or out-of-distribution prompt, missing variance means downstream behavior may depend on unrepresented directions.
- **Residual polysemanticity & feature splitting:** Finite dictionary width (`d_sae = 16,384`) cannot eliminate every superposition overlap; concepts can split across correlated features or mix at low activation thresholds. The **Toy SAE** uses random orthogonal vectors—great for testing pipeline wiring and steering, meaningless for semantic labels.
- **Unnormalized `Steer α` magnitude:** Unlike the Neuron Brush (which scales by layer `σ`), `compute_steering_delta()` adds `±strength * w_dec[f]` in raw residual units. Large-norm streams like `google/gemma-3-1b-it` L13 have typical feature peaks around `100–300` (needing `α = 150–400`), while tiny models saturate around `α = 10–80`.
- **Last-token-only causal hook:** `_apply_sae_steering_tensor()` perturbs only the current decode position (`[0, -1, :]` / `[-1, :]`). Past tokens already cached in KV attention remain unsteered.
- **Target/label mismatches:** Attaching an SAE with the wrong `hook_target` (`mlp` vs. `residual`) silently skips steering in `_apply_sae_steering_tensor()`, and missing/mismatched Neuronpedia slugs (`--sae-np-model`, `--sae-np-source`) leave concepts unlabeled.

## Minimal Concrete Example

Launch Gemma 3 1B-IT with Gemma Scope 2 L13 (or use zero-download `--demo` / `--tiny-test --sae toy --sae-layer 3`):

```bash
uv run neural-scope \
  --model google/gemma-3-1b-it \
  --sae google/gemma-scope-2-1b-it \
  --sae-file resid_post/layer_13_width_16k_l0_medium/params.safetensors
```

Press **`S`** to open **SAE Features**, verify `L0`, `FVE`, and `Cos` in the header strip (`L13 · 16,384F · JUMPRELU`), and click a firing concept (for example, `#512` *Python code syntax & data structures* in Demo mode) to pin it across `LIVE OUTPUT` and `ATTENTION ARCS`. Set `Steer α` to `150`, click **`+ Boost`** (or **`0 Ablate`** to encode the token and subtract `-cur_val * w_dec[f]`), and generate the next tokens to observe the causal shift directly.

## Connections

- [[bridge-to-code/residual-stream-and-logit-lens|Residual Stream & Live Logit Lens]]
- [[bridge-to-code/cortical-topology-and-activation-steering|Cortical Neuron Topology & Activation Steering]]
- [[deep-learning/residual-networks|Residual Networks (ResNet)]]
- [[transformers/attention-is-all-you-need|Attention Is All You Need (2017)]]
- [[deep-learning/scaling-laws-and-gpt3|Scaling Laws & Few-Shot LLMs (GPT-3)]]

## Primary Sources

- `ml-wiki/raw/neural-scope-codebase-reference.md` — `neural_scope/sae.py`, `neural_scope/hooks.py`, `neural_scope/server.py`, `neural_scope/static/sae_viz.js`.
- `docs/sae-features.md` — Supported SAE architectures, Gemma Scope presets, causal concept steering, and REST/WebSocket API.
- `ml-wiki/raw/transformer-core-attention-papers-2017-2026.md` — `01_2017_Vaswani_Attention_Is_All_You_Need.pdf` (architectural context; Gemma Scope & Neuronpedia checkpoints are configured directly in `neural_scope/sae.py` without separate Drive PDFs).
