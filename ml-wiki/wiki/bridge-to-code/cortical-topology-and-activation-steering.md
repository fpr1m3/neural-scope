---
tags: interpretability, topology, procrustes, steering, neural-scope, bridge-to-code
---

# Cortical Neuron Topology & Activation Steering

Raw neuron indices scatter co-firing features into visual static, while outlier channels drown out token changes. Bijective cortical sorting, EMA Delta Z-scores, and lock-free steering reveal and perturb live circuits.

## Core Principle

Three principles turn hundreds of thousands of raw activations into a legible, steerable instrument:

1. **Permutation symmetry enables cortical sorting:** Hidden neuron order never alters a transformer's math, so a bijective index map (`display_slot → canonical_neuron_idx`) can group similar neurons into 2D islands without touching a single activation value. Using **Procrustes alignment** (orthogonal rotation aligning subspaces across layers) keeps matching feature columns vertically aligned down the network.
2. **Per-neuron baselines strip massive-activation outliers:** Transformer **SwiGLU** (gated MLP elementwise product `SiLU(gate) * up`) and residual channels contain static outlier columns firing strongly on almost every token. Tracking an **EMA** (exponential moving average decaying older tokens) mean and variance per neuron turns raw values into **Delta Z-scores**—collapsing constant columns to dark zero so token-specific deviations stand out.
3. **Steering requires honest baselines and lock-free reads:** Live causal interventions—additive `excite`/`suppress` scaled in layer standard deviations (`σ`) or **zero ablation** (clamping targeted neuron activations to zero)—must swap safely into running forward hooks and freeze EMA updates on steered neurons so a sustained boost does not normalize itself away.

## How Neural Scope Implements It

- **Bijective cortical sorting (`neural_scope/topology.py`):**
  - `SLAB_COLS = 128`, `_fast_top2_svd()` (randomized power iteration, `n_iter=4`), `_align_subspace_2d()` (2×2 orthogonal Procrustes via SVD of `u_cur.T @ u_ref`), and `compute_2d_cortical_order()` (outer PC1 sort, inner PC2 sort per 128-wide slab row).
  - `compute_model_weight_topology()`: for dense `mlp`, concatenates L2-normalized `down_proj` output columns with optional `up_proj` input columns (`_find_up_proj()`), Procrustes-aligns across depth, and remaps through `loop_schedule.visit_map` on looped models. For `residual` and MoE `mlp`, builds a shared map across layers from up to 4,096 sampled embedding/`lm_head` rows (falling back to `q_proj`/`o_proj`). `_extract_linear_weight_fp32()` dequantizes bitsandbytes `Params4bit` weights when available.
  - `compute_coactivation_topology()` clusters live captured session frames `(T, L, N)` unpacked from `uint8` (`(arr - 128.0) / 127.0`), aligned across layers.
- **EMA Delta Z-scores & hook steering (`neural_scope/hooks.py`):**
  - `TransformerHookBank.collect()` maintains on-device `fp32` `_ema_mean` and `_ema_var` (`ema_decay=0.92`, warmup `0.75` for `step <= 4`). `delta` mode applies `tanh(z_scores / 3.0)`; `raw` mode applies `tanh(asinh(raw / layer_scale) / 2.2)`. Values quantize to signed `uint8` (`128 = 0.0`).
  - Freezes `_ema_mean` and `_ema_var` updates on all steered indices (`spec.all_idx`) and excludes steered neurons during step-0 EMA initialization.
  - `_apply_steering_tensor()` scales `excite`/`suppress` by `sqrt(ema_var)` (falling back to `layer_std` or `0.25`) and clamps `ablate_idx` strictly to `0`.
- **Thread-safe steering & binary WebGL2 rendering (`steering.py`, `protocol.py`, `webgl_neurons.js`):**
  - `SteeringManager` (`paint()`, `set_entries()`, `clear()`, `snapshot()`, `summary()`) compiles immutable `SteeringSnapshot` / `LayerSteeringSpec` arrays (`VALID_TARGETS = ("mlp", "residual")`, `VALID_MODES = ("excite", "suppress", "ablate", "erase")`, `MAX_STRENGTH = 20.0`) read lock-free by PyTorch hooks. `apply_steering_numpy()` mirrors this in demo/art engines with an optional simulated `propagate_ripple`.
  - `ActivationFrame` and `pack_frame()` (`MAGIC = 0x5043534E`, `"NSCP"`) stream `uint8` grids into `NeuronWebGLRenderer` (`SLAB_COLS = 128`, `FS_3D` instanced slabs, `texPrev` phosphor decay), which uses **signed peak-preserving supersampling** (up to 14 taps per pixel) so sparse outlier spikes never average away when zoomed out.
  - UI controls (`neural_scope/static/index.html`, `app.js`, `server.py`): `Index` / `Weights` / `Co-Act` (`GET /api/topology`, WS `topology`), `Delta Z` / `Raw`, `Gain`/`Gate`/`Trail`, `2D Matrix` / `3D Stack` (`3`), and **Steer Brush (`B`)** (`+ Excite`, `− Suppress`, `0 Ablate`, `Erase`, `Size` `1–24`, `Power` `0.5σ–8.0σ`, WS `steer`).

## What Breaks (Failure Modes & Tradeoffs)

- **`Delta Z` vs. `Raw` blind spots:** `Delta Z` strips static massive-activation columns cleanly to obsidian, which is great for token dynamics—but hides persistent structural channels (such as attention-sink carriers). Switch to `Raw` whenever baseline scale shifts matter.
- **`uint8` clipping & co-activation fidelity:** Packing `tanh(z / 3.0)` or `tanh(asinh(...)/2.2)` into 1 byte (`0..255`) compresses extreme tails visually, and `compute_coactivation_topology()` reads those quantized `uint8` frames (returning identity if fewer than 2 tokens exist).
- **Demo ripple vs. true causal propagation:** `apply_steering_numpy()` injects a synthetic decaying wave (`0.46 ** dl`) for visual feedback in `--demo`/`--art`. Real causal effects require PyTorch hooks (`_apply_steering_tensor()`), which modify all sequence positions in the active tensor (`[:, :, idx_t]`), unlike SAE steering (last token only).
- **Quantized weight fallback:** If `_extract_linear_weight_fp32()` cannot unpack a 4-bit matrix, `compute_model_weight_topology()` silently falls back to canonical `Index` order. In `Weights` mode, dense MLP layers each have their own permutation, though hover HUD, top-neuron beacons, and the brush always map back to authentic canonical IDs.
- **Baseline drift if unfrozen:** Without freezing `_ema_mean` and `_ema_var` on steered neurons inside `collect()`, sustained `+3σ` excitation would pull the running average upward until the intervention vanished from `Delta Z`.

## Minimal Concrete Example

Run `uv run neural-scope --demo` (simulated `Qwen3-4B`, `36L × 9,728N` SwiGLU neurons):

1. Toggle **`Raw` → `Delta Z`** in the toolbar to watch constant vertical massive-activation stripes collapse to dark obsidian while token-specific positive (`+σ`, amber) and negative (`−σ`, cyan) clusters emerge.
2. Click **`Weights`**, then press **`3`** (`3D Stack`) to fold each layer into a Procrustes-aligned `128 × 76` translucent glass slab (`9,728 / 128 = 76` rows).
3. Solo a layer on the Layer Rail, press **`B`** (**Steer Brush**), choose **`+ Excite`** (`Size = 4`, `Power = 3.0σ`), and paint onto the popped-out slab. Watch **`Brush · {N}`** increment, hover to confirm `L## · Neuron #orig [Map #slot]`, and note that the yellow **`Steered: {N}N`** pill keeps track until **`Clear All`**.

## Connections

- [[bridge-to-code/residual-stream-and-logit-lens|Residual Stream & Live Logit Lens]]
- [[bridge-to-code/sparse-autoencoders-and-superposition|Sparse Autoencoders (SAEs) & Concept Steering]]
- [[deep-learning/residual-networks|Residual Networks (ResNet)]]
- [[transformers/pre-ln-and-training-stability|Pre-LN vs Post-LN & Training Stability]]
- [[scaling-moe/quantization-and-nf4|4-Bit NF4 Quantization & Sparse Expert Dequantization]]

## Primary Sources

- `ml-wiki/raw/neural-scope-codebase-reference.md` — `neural_scope/topology.py`, `neural_scope/steering.py`, `neural_scope/hooks.py`, `neural_scope/protocol.py`, `neural_scope/static/webgl_neurons.js`.
- `docs/neuron-matrix.md` — WebGL2 Neuron Matrix, Delta Z vs. Raw, cortical sorting, and Steering Brush reference.
- `ml-wiki/raw/history-deep-learning-papers-2012-2026.md` — `05_2015_He_ResNet_Deep_Residual_Learning.pdf`.
- `ml-wiki/raw/transformer-core-attention-papers-2017-2026.md` — `02_2020_Xiong_PreLN_LayerNorm_Transformer.pdf`.
