# Neural Scope

**Real-time GPU-accelerated Mixture-of-Experts (MoE) routing, neuron activation, and attention arc observatory for local LLMs.**

Watch live **MoE Expert Routing Matrices (`48L × 128E` Top-8)**, **3D MoE Expert Stack**, **SwiGLU MLP neurons**, and **multi-head attention arcs** fire in real time on **NVIDIA GPUs (RTX 4090 / CUDA)**, **Apple Silicon (M5 MacBook Pro / MPS)**, or **CPU**.

---

## Features

- **Automatic Dense & MoE Detection:** Auto-detects dense transformers (`Qwen3`, `Qwen2.5`, `Llama`, `Gemma`, `Mistral`, `Phi`, `GPT-2`) and Mixture-of-Experts transformers (`Qwen3-MoE`, `Qwen2-MoE`, `Granite-MoE`, `OLMoE`, `Mixtral`, `DeepSeek-MoE`—including hybrid dense+MoE stacks and shared experts) across both `transformers` 4.51+ and 5.x.
- **Built-In 4-bit NF4 Quantization for Fused 3D MoEs (`transformers` v5+):** Includes a drop-in [`NF4Experts3D`](neural_scope/quant_moe.py) quantizer that packs fused 3D expert tensors (`gate_up_proj`, `down_proj`) per expert into bitsandbytes 4-bit NF4 and dequantizes *only* the active Top-K experts per token—enabling **`Qwen/Qwen3-30B-A3B`** (~16.2 GB VRAM) to run comfortably on a single 24 GB RTX 4090.
- **Live Expert Routing Matrix & Cumulative Session Heatmap:** Visualize all `48L × 128E` (or `24L × 32E`) experts where dormant experts stay dark and Top-K active experts glow proportional to routing weight. Toggle between **Current Token Routing** and **Cumulative Session Heatmap** to watch expert specialization emerge across `<think>` reasoning, code, math, and prose.
- **3D MoE Expert Stack:** Interactive drag-to-orbit 3D stack of layer slabs displaying each layer's 2D expert grid and active Top-K or session-heatmap expert nodes along the residual stream.
- **MoE Telemetry Inspector & Clickable Expert Filtering:** Live per-layer router entropy, Jaccard expert turnover (`% changed vs. prev token`), hottest session experts, per-layer Top-K weight bars, and **click-to-pin any Expert `(L, E)`** to highlight every token in `LIVE OUTPUT` and the Attention Token Rail that routed through it.
- **Full-Network WebGL2 Neuron Matrix (2D & 3D Stack):** Streams every layer's SwiGLU MLP / MoE MLP output or residual stream over a zero-copy binary WebSocket (`uint8` `R8` GPU texture) with GPU-side EMA **Delta Z-score** vs. **Raw** mode and smooth **3D Auto-Orbit** (`O`).
- **Cortical / Topographic Neuron Sorting (`Index` / `Weights` / `Co-Act`):** Exploits transformer permutation symmetry to organize scattered neurons into coherent 2D/3D cortical islands—using deterministic Procrustes-aligned model **Weight Geometry** (`down_proj`/`up_proj` or residual embedding PCA) or live session **Co-Activation** clustering—while preserving exact canonical neuron IDs on hover, beacon jump, and steering.
- **Interactive Steering Brush (`B` — Excite `+`, Suppress `−`, Zero-Ablate `0`):** Paint causal activation interventions directly onto the 2D Neuron Matrix or a soloed 3D layer slab (with exact analytic 3D ray-plane casting and cortical-map translation). On real PyTorch models, forward hooks inject/ablate those exact neurons (freezing EMA baselines on steered indices) so perturbations ripple through downstream layers, bend Attention Arcs, shift Logit Lens crystallization, and alter generated text in real time.
- **3D Volumetric Hologram & MoE Constellation Art Studio (`--art`):** Zero-download procedural 3D studio turning the `32L × 128×64` WebGL2 3D Stack into a true volumetric hologram display (`Torus Knot`, `Double Helix`, `Spiral Galaxy`, `Quantum Ripples`, `Turing Coral`, `Supernova`, plus custom prompt-seeded harmonic sculptures) synchronized with `32L × 16×8` 3D MoE Particle Constellations.
- **Live Attention Arcs:** HiDPI Canvas2D Bézier arcs synced with layer selection, a clickable **per-head sharpness strip**, and a one-click **Hide BOS Sink** toggle.
- **Live Logit Lens (Layer Cascade & Token × Layer Matrix):** Projects each layer's captured residual stream through the model's final `norm` + `lm_head` in chunked GPU passes to watch the next token crystallize layer-by-layer—with Top-4 candidates, target rank & probability curves, router-aligned entropy/KL depth charts, a classic nostalgebraist **Token × Layer** heatmap, and an always-on ambient sparkline in `NEXT-TOKEN PROBS` that syncs when soloing any layer.
- **Sparse Autoencoder (SAE) Features & Concept-Level Causal Steering (`S` / `SAE ▾`):** Hot-plug **Gemma Scope 2** (JumpReLU `.safetensors`), **Gemma Scope** (`.npz`), SAELens/community ReLU/TopK checkpoints, or an instant **Toy SAE** onto a live LLM without reloading model weights. Streams per-token active concepts (`L0`, reconstruction `FVE`, cosine similarity), **Active Concepts** bars, a **Token × Concept Timeline** heatmap, async live **Neuronpedia** human descriptions (`NP ↗`), click-to-pin concept highlighting across `LIVE OUTPUT` & Attention Arcs, and one-click **Concept-Level Causal Steering** (`Steer α` 10–500 + `+ Boost`, `− Suppress`, `0 Ablate`) injecting `±α · W_dec[f]` directly into the residual stream.
- **Time-Travel Scrubber & Cadence Throttle:** Throttle streams across `Max`, `24`, `12`, `6`, `4` (default), or `1.5` tok/s, pause/step token-by-token, or scrub backward across 256 frames (updating current routing, cumulative session heatmaps, Logit Lens trajectories, and SAE views to the exact scrubbed token).
- **Zero Frontend Build Step:** Pure ES modules + WebGL2 + Canvas2D served straight from FastAPI.

---

## User Manual

For a complete, illustrated guide to every UI control, mouse gesture, keyboard shortcut, and interpretability metric across MoE, Dense, SAE, and 3D Art Studio modes, see the **[Neural Scope User Manual](docs/README.md)**:

- **[Observatory Overview & Transport Controls](docs/README.md)** — Full UI anatomy, Top Telemetry Bar (`Models ▾` & `SAE ▾`), Prompt & Transport controls, Timeline Scrubber, and Keyboard Shortcuts
- **[MoE Expert Routing & 3D Expert Stack](docs/moe-routing.md)** — 2D Routing Matrix, Session Heatmap, 3D Expert Stack (`3` / `O`), Click-to-Pin filtering, Router Entropy & Turnover
- **[WebGL2 Neuron Activation Matrix](docs/neuron-matrix.md)** — `MLP SwiGLU` / `MoE MLP` & `Residual`, 2D & 3D Stack, Cortical Sorting (`Weights`/`Co-Act`), Interactive Steering Brush (`B`), `Delta Z` vs. `Raw`, `Gain` / `Gate` / `Trail`, Colormaps
- **[Live Logit Lens](docs/logit-lens.md)** — `Layer Cascade`, `Token × Layer` Matrix, `Prob + Lock` / `Entropy H` / `KL → Final`, Crystallization Layer (`★ Lock`)
- **[SAE Features & Concept Steering](docs/sae-features.md)** — Hot-plugging Gemma Scope 2 / Gemma Scope / TopK / ReLU / Toy SAEs, `Active Concepts` & `Concept Timeline`, live Neuronpedia labels, click-to-pin, and `Steer α` causal concept steering
- **[Live Attention Arcs](docs/attention-arcs.md)** — Head Sharpness Strip, `Hide BOS / Start Sink`, `Min W`, Span Color Coding, Interactive Token Rail
- **[Right Inspector Column & Practical Workflows](docs/inspector-and-workflows.md)** — `LIVE OUTPUT`, `NEXT-TOKEN PROBS`, `TOP FIRING NEURONS`, `MOE TELEMETRY`, `SAE CONCEPTS & STEERING`, and 7 step-by-step workflows
- **[Model Switcher, Colab GPU, Dev Proxy & API](docs/colab-and-models.md)** — Runtime model hot-swapping (`M`), Google Colab GPU notebook, `--proxy` split dev server, `--art` 3D Studio, and REST/WebSocket API reference

---

## Tested Models & Hardware Profiles

All 12 built-in presets are one click away inside the **Models ▾** (`M`) switcher with automatic VRAM fit badges:

| Model | Architecture | Dimensions | Recommended Command | Approx. Footprint |
|---|---|---|---|---|
| `Qwen/Qwen3-30B-A3B` | `qwen3_moe` (MoE) | 48L · 128E (Top-8) · 32Q/4KV | `--model Qwen/Qwen3-30B-A3B --load-in-4bit` | ~16.2 GB VRAM (RTX 4090 / Colab L4) |
| `Qwen/Qwen3-8B` | `qwen3` (Dense) | 36L · 12,288N · 32Q/8KV | `--model Qwen/Qwen3-8B --load-in-4bit` | ~6.0 GB VRAM (4-bit CUDA) / ~15.3 GB bf16 |
| `allenai/OLMoE-1B-7B-0125-Instruct` | `olmoe` (MoE) | 16L · 64E (Top-8) · 16Q/16KV | `--model allenai/OLMoE-1B-7B-0125-Instruct --load-in-4bit` | ~4.8 GB VRAM (Colab T4 / L4 / 4090) |
| `ibm-granite/granite-3.1-1b-a400m-instruct` | `granitemoe` (MoE) | 24L · 32E (Top-8) · 16Q/8KV | `--model ibm-granite/granite-3.1-1b-a400m-instruct --dtype bf16` | ~2.6 GB RAM/VRAM (CPU / MPS / CUDA) |
| `google/gemma-3-1b-it` + Gemma Scope 2 | `gemma3` + JumpReLU SAE | 26L · 16k SAE (L13) · 4Q/1KV | `--model google/gemma-3-1b-it --sae google/gemma-scope-2-1b-it --sae-file resid_post/layer_13_width_16k_l0_medium/params.safetensors` | ~2.4 GB VRAM (`HF_TOKEN` required) |
| `google/gemma-2-2b-it` + Gemma Scope 1 | `gemma2` + JumpReLU SAE | 26L · 16k SAE (L20) · 8Q/4KV | `--model google/gemma-2-2b-it --sae google/gemma-scope-2b-pt-res --sae-file layer_20/width_16k/average_l0_71/params.npz` | ~5.5 GB VRAM (`HF_TOKEN` required) |
| `Qwen/Qwen3-4B-Instruct-2507` | `qwen3` (Dense) | 36L · 9,728N · 32Q/8KV | `--model Qwen/Qwen3-4B-Instruct-2507` | ~8.1 GB RAM/VRAM (M5 Mac / RTX 4090) |
| Simulated `Qwen3-30B-A3B` | MoE + Demo SAE | 48L · 128E (Top-8) · 32Q/4KV | `--demo-moe` | Zero download |
| Simulated `Qwen3-4B` | Dense + Demo SAE | 36L · 9,728N · 32Q/8KV | `--demo` | Zero download |
| 3D Hologram & Constellation Studio | Procedural Art | 32L · 128×64V · 128E (Top-8) | `--art` | Zero download |

---

## Quickstart

### 1. Clone & install (RTX 4090 / M5 MacBook Pro / CPU)

Using [`uv`](https://docs.astral.sh/uv/) (recommended):

```bash
git clone https://github.com/fpr1m3/neural-scope.git
cd neural-scope
uv sync
```

*(On Linux and Windows, `bitsandbytes>=0.46.1` for `--load-in-4bit` is installed automatically by `uv sync` and skipped on macOS. On an NVIDIA GPU host, make sure PyTorch is installed with CUDA support—e.g. `uv pip install torch --index-url https://download.pytorch.org/whl/cu126` if `torch.cuda.is_available()` is false.)*

Or with standard `pip`:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

### 2. Run `Qwen/Qwen3-30B-A3B` MoE on RTX 4090 (4-bit NF4, ~16.2 GB VRAM)

On the RTX 4090 machine:
```bash
uv run neural-scope --model Qwen/Qwen3-30B-A3B --load-in-4bit --host 0.0.0.0 --port 8765
```

View from your MacBook Pro over LAN (`http://<4090-lan-ip>:8765`) or forward over SSH:
```bash
ssh -L 8765:127.0.0.1:8765 user@your-4090-host
# Open http://localhost:8765 on your Mac
```

### 3. Run a Compact Real MoE on CPU or Apple Silicon (Granite 3.1 1B-A400M)

`ibm-granite/granite-3.1-1b-a400m-instruct` (1.3B total / 400M active, 24L × 32E Top-8) runs live on CPU or MPS (~2.6 GB in `bf16`):

```bash
uv run neural-scope --model ibm-granite/granite-3.1-1b-a400m-instruct --dtype bf16
```

### 4. Run Dense `Qwen3-4B` (auto-detects CUDA on 4090 or MPS on M5 Mac)

```bash
uv run neural-scope --model Qwen/Qwen3-4B-Instruct-2507
```

### 5. Instant Zero-Download Demos, 3D Art Studio & In-Memory PyTorch Verification

- **3D Volumetric Hologram & 3D MoE Particle Constellation Art Studio:**
  ```bash
  uv run neural-scope --art
  # Or start directly on a scene: --art-scene double_helix | spiral_galaxy | quantum_ripples | turing_coral | supernova
  ```
- **Full-scale 48L × 128E Top-8 simulated `Qwen3-30B-A3B` MoE demo:**
  ```bash
  uv run neural-scope --demo-moe
  ```
- **Full-scale 36L × 9,728N simulated dense `Qwen3-4B` demo:**
  ```bash
  uv run neural-scope --demo
  ```
- **In-memory tiny real PyTorch `Qwen3MoeForCausalLM` (`6L × 16E` Top-4):**
  ```bash
  uv run neural-scope --tiny-moe-test
  ```
- **In-memory tiny real PyTorch dense `Qwen3ForCausalLM` (`6L × 384N`):**
  ```bash
  uv run neural-scope --tiny-test
  ```

### 6. Run with Google Colab as a Remote GPU Backend (with Split Dev Proxy & Live Model Switching)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fpr1m3/neural-scope/blob/main/notebooks/colab_backend.ipynb)

Use **[`notebooks/colab_backend.ipynb`](notebooks/colab_backend.ipynb)** to run the PyTorch GPU inference backend on Google Colab (**Free T4 16 GB**, **Pro L4 24 GB**, or **A100 40/80 GB**) while serving live local UI edits through `--proxy`:

1. Open [`notebooks/colab_backend.ipynb`](notebooks/colab_backend.ipynb) in Colab (GPU runtime), pick a starter model, and run Cells 1–3. It starts `neural-scope` and prints a private end-to-end encrypted `tailcat` address (or optional Cloudflare Quick Tunnel URL).
2. Forward the Colab backend and launch the local split dev proxy:
   ```bash
   tailcat forward <tc-addr> 8766:8765
   uv run neural-scope --proxy http://127.0.0.1:8766 --port 8765
   ```
3. Open `http://localhost:8765`. Frontend edits in `neural_scope/static/` reload immediately while the LLM stays warm in Colab GPU VRAM, and you can hot-swap across Dense, MoE, 4-bit, and Demo/Art models directly from the **Models ▾** switcher (`M`) or `POST /api/models/load`, and hot-plug Sparse Autoencoders from **SAE ▾** without restarting the Colab runtime.

---

## CLI Reference

| Flag | Default | Description |
|---|---|---|
| `--model` | `Qwen/Qwen3-4B-Instruct-2507` | Hugging Face model ID or local checkpoint path |
| `--device` | `auto` | Compute backend: `auto` (CUDA → MPS → CPU), `cuda`, `mps`, `cpu` |
| `--dtype` | `auto` | Precision: `auto` (`bf16` on CUDA/MPS, `fp32` on CPU), `bf16`, `fp16`, `fp32` |
| `--load-in-4bit` | `false` | 4-bit NF4 double quantization via `bitsandbytes` (CUDA; includes fused 3D MoE support on `transformers` v5+) |
| `--sae` | `None` | Attach a Sparse Autoencoder on startup: Hugging Face repo (e.g. `google/gemma-scope-2-1b-it`), local `.safetensors`/`.npz`/`.pt` file or directory, `toy`, or `demo` |
| `--sae-file` | `""` | Path inside the Hugging Face SAE repo (e.g. `resid_post/layer_13_width_16k_l0_medium/params.safetensors`) |
| `--sae-layer` | `-1` | Target transformer layer index for `--sae` (`-1` auto-infers from SAE config/filename or uses the middle layer) |
| `--sae-np-model` | `None` | Optional Neuronpedia model slug for live feature explanations (e.g. `gemma-3-1b-it`) |
| `--sae-np-source` | `None` | Optional Neuronpedia source slug (e.g. `13-gemmascope-2-res-16k`) |
| `--art` | `false` | Launch 3D Volumetric Hologram (`32L × 128×64`) & 3D MoE Particle Constellation (`32L × 128E`) Art Studio |
| `--art-scene` | `torus_knot` | Default scene for `--art` (`torus_knot`, `double_helix`, `spiral_galaxy`, `quantum_ripples`, `turing_coral`, `supernova`) |
| `--demo-moe` | `false` | Simulated `Qwen3-30B-A3B` (`48L × 128E` Top-8) stream with zero model download |
| `--demo` | `false` | Simulated dense `Qwen3-4B` (`36L × 9,728N`) stream with zero model download |
| `--tiny-moe-test` | `false` | In-memory real `Qwen3MoeForCausalLM` (`6L × 16E` Top-4) for fast verification |
| `--tiny-test` | `false` | In-memory real dense `Qwen3ForCausalLM` (`6L × 384N`) for fast verification |
| `--proxy` | `None` | Split dev proxy: serve local `neural_scope/static/` UI while forwarding `/api/*` and `/ws` to a remote GPU backend URL |
| `--token` | `$NEURAL_SCOPE_TOKEN` | Optional shared API token protecting `/api/*` + `/ws` on the backend or authenticating `--proxy` |
| `--no-model-switch` | `false` | Disable runtime model/SAE hot-swapping (`/api/models/load`, `/api/sae/load`, and WebSocket equivalents) |
| `--host` | `127.0.0.1` | Bind address (use `0.0.0.0` for LAN access) |
| `--port` | `8765` | HTTP + WebSocket port |

---

## Keyboard Shortcuts

| Key | Action |
|---|---|
| `Space` | Pause / Resume generation |
| `←` / `→` | Scrub backward / forward through token history |
| `↑` / `↓` | Solo previous / next transformer layer (synced across MoE / Neurons & Attention) |
| `3` | Toggle 2D Matrix ↔ 3D MoE Expert Stack / 3D Layer Stack |
| `O` | Toggle smooth **3D Auto-Orbit** rotation (while in 3D Stack mode) |
| `B` | Toggle **Interactive Steering Brush** (`+ Excite` / `− Suppress` / `0 Ablate` / `Erase`) |
| `L` | Toggle Live Logit Lens (Layer Cascade / Token × Layer Matrix) |
| `S` | Toggle **SAE Features** observatory (Active Concepts / Concept Timeline) |
| `M` | Open / close **Model Switcher & Backend** modal |
| `Escape` | Close an open **SAE Plug-In** or **Model Switcher** modal |
| `R` | Reset zoom, pan, layer selection, and pinned expert / SAE concept |

---

## Architecture & Under the Hood

1. **Zero-Stall PyTorch Hooks, Causal Steering, SAE & Logit Lens (`neural_scope/hooks.py`, `neural_scope/steering.py`, `neural_scope/sae.py`):**
   - **MoE models:** Hooks each MoE layer's router (`mlp.gate` / `block_sparse_moe.router`), the active MoE block output, and each decoder layer's residual output (plus optional shared experts when present). Computes softmax probabilities, sorted Top-K indices/weights, normalized per-layer router entropy $H_l \in [0, 1]$, Jaccard expert turnover vs. the previous token, and cumulative session expert counts **on-device in one batched `.cpu()` transfer per token**—without copying or materializing full expert weights.
   - **Dense models:** Pre-hooks `mlp.down_proj` (exact post-SwiGLU activations `SiLU(gate(x)) * up(x)`) plus residual stream outputs with GPU-side EMA Delta Z-score normalization.
   - **Causal Activation Steering:** Forward hooks apply lock-free compiled `SteeringSnapshot` interventions (`±strength × σ` additive excitation/suppression or exact `0.0` ablation) directly into `down_proj` inputs, MoE FFN outputs, or residual streams while freezing EMA baselines on steered neurons to prevent baseline drift.
   - **Sparse Autoencoder (SAE) Encoding & Concept Steering (`neural_scope/sae.py`):** Supports `JumpReLU` (Gemma Scope 2 `.safetensors` & Gemma Scope `.npz`), `TopK`, and `ReLU` SAEs with automatic weight orientation and layer inference. Runs on-device during `hooks.collect()` for `L0`, fraction of variance explained (`FVE`), cosine reconstruction fidelity, and top active features—while injecting live concept steering deltas (`±α · W_dec[f]` or `-act · W_dec[f]` ablation) inside the hooked layer's forward pass and streaming cached Neuronpedia explanations asynchronously over WebSocket.
   - **Cortical Topology (`neural_scope/topology.py`):** Computes bijective `128 × rows` 2D-slab permutations via deterministic randomized PCA + `2×2` orthogonal Procrustes cross-layer alignment from model weights (`down_proj`/`up_proj` or residual vocabulary embeddings) or live streamed session co-activations, remapped zero-copy on upload while preserving canonical neuron IDs everywhere.
   - **Live Logit Lens:** Projects every layer's captured residual stream through the model's final norm (`model.norm` / `transformer.ln_f`) and output head (`lm_head` / `get_output_embeddings()`, respecting Granite `logits_scaling` and Gemma `final_logit_softcapping`) in reverse chunks (`chunk_size=16`) to compute per-layer Top-5 probabilities, target token rank, crystallization layer, entropy, and KL divergence to the final layer in a single batched `.cpu()` transfer.
2. **4-bit NF4 Fused 3D MoE Quantizer (`neural_scope/quant_moe.py`):**
   - In `transformers` v5+, MoE blocks store all experts as fused 3D `nn.Parameter` tensors (`gate_up_proj`, `down_proj`), which stock `bitsandbytes` (`replace_with_bnb_linear`) skips.
   - `enable_bnb_4bit_fused_moe()` swaps fused 3D expert blocks on `meta` device with `NF4Experts3D`, reports `0.5` bytes/param during `device_map` planning, quantizes each layer's experts on the fly as shards load (supporting both fused 3D and legacy per-expert `experts.{e}.gate/up/down_proj` Hugging Face checkpoints), and dequantizes only the active Top-K experts during forward.
   - On single-GPU CUDA hosts, `--load-in-4bit` pins directly to the active GPU with `dtype=bfloat16` for embeddings/head/norms, avoiding unnecessary `fp32` inflation and false CPU offload.
3. **Eager Attention Capture (`neural_scope/engine.py`):**
   - Loads models with `attn_implementation="eager"` and KV caching (`use_cache=True, output_attentions=True`), slicing only the latest token's `[layers, heads, seq_len]` attention weights on GPU and releasing `outputs` immediately after each step.
4. **Binary WebSocket Protocol (`neural_scope/protocol.py` & `neural_scope/static/protocol.js`):**
   - Each token streams as a single little-endian `NSCP` binary frame decoded zero-copy in JS:
     ```text
     [0..4)     uint32   magic ("NSCP" = 0x5043534E)
     [4..8)     uint32   header_len
     [8..+H)    UTF-8    JSON metadata (step, token, layer_stats, top_logits, top_neurons, optional moe, optional logit_lens, optional steering, optional sae)
     [..+N)     uint8[]  neurons_u8   [n_layers, n_neurons]  (128 = 0.0 signed)
     [..+A)     uint8[]  attention_u8 [n_layers, n_heads, attn_len]
     [..+R)     uint8[]  router_u8    [n_layers, n_experts]  (optional, MoE models only)
     ```

---

## Development & Tests

Run the full test suite (covers dense `Qwen3ForCausalLM`, pure & hybrid `Qwen3MoeForCausalLM`, Live Logit Lens exact projection verification, cortical weight & co-activation topology, causal PyTorch activation steering, Sparse Autoencoder JumpReLU/TopK/ReLU loading & concept steering, 3D Art Studio scenes, fused & legacy per-expert 4-bit NF4 MoE loading, binary protocol round-trip, and FastAPI WebSocket streaming):

```bash
uv run --extra dev pytest -v
```

### Roadmap
- [x] Real-time Dense MLP & Residual WebGL2 Matrix (2D & 3D Stack)
- [x] Live Attention Arcs with Head Sharpness Strip & BOS Sink Toggle
- [x] Real-time MoE Routing Matrix, Session Heatmap, 3D MoE Expert Stack & Clickable Expert Inspection
- [x] 4-bit NF4 Quantization for Fused 3D MoE Models on `transformers` v5+
- [x] **Live Logit Lens:** Project each layer's captured residual stream through `norm` + `lm_head` to watch the predicted token crystallize layer-by-layer (Layer Cascade + Token × Layer Matrix + ambient sparkline).
- [x] **Cortical / Topographic Sorting & Interactive Activation Steering:** Weight-geometry & live co-activation 2D/3D brain maps + live Excite / Suppress / Zero-Ablate brush hooks.
- [x] **3D Hologram & MoE Constellation Art Studio (`--art`):** Real-time 3D volumetric voxel sculptures and synchronized 3D MoE particle constellations.
- [x] **Google Colab GPU Backend, Split Dev Proxy (`--proxy`) & Live Model Hot-Swapping (`Models ▾`):** Private `tailcat` / `cloudflared` GPU backend kit with VRAM-safe runtime model switching across 12 curated presets.
- [x] **Sparse Autoencoder (SAE) Features:** Hot-plug JumpReLU/TopK/ReLU SAEs (Gemma Scope 2, Gemma Scope, SAELens, Toy SAE) with live Neuronpedia concept labels, Active Concepts & Token × Concept Timeline views, click-to-pin highlighting, and concept-level causal steering.
