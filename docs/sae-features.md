# Sparse Autoencoder (SAE) Features & Concept Steering

> **Applies to:** Any real PyTorch transformer (Dense or MoE) with a matching or Toy SAE attached, plus `--demo` and `--demo-moe` (which ship with a built-in simulated 16k JumpReLU Demo SAE). Toggle anytime with the **`SAE Features`** source button or by pressing **`S`**.

Individual transformer neurons are often polysemantic—firing on multiple unrelated topics—whereas a **Sparse Autoencoder (SAE)** decomposes a layer's residual stream (or MLP activations) into a sparse, overcomplete dictionary of human-interpretable **monosemantic concepts** (for example, 16,384 features on **Gemma Scope 2** where only ~50–80 fire per token).

Neural Scope lets you **hot-plug** SAEs onto a live LLM without reloading base weights, stream per-token active concepts (`L0`, reconstruction `FVE`, cosine similarity), pull live **Neuronpedia** feature descriptions asynchronously, **click-to-pin** any concept across `LIVE OUTPUT` and `ATTENTION ARCS`, and perform **concept-level causal steering** (`+ Boost`, `− Suppress`, `0 Ablate`) directly inside the forward pass.

---

## Live SAE Active Concepts (`google/gemma-3-1b-it` + Gemma Scope 2 L13)

![Live Gemma Scope 2 SAE Active Concepts and Causal Steering](images/sae-active-concepts-gemma3.png)

### Supported Architectures & Checkpoint Formats

| Architecture / Mode | Activation Rule | Formats Supported | Typical Use Case |
|---|---|---|---|
| **JumpReLU** (`jumprelu`) | $f(x) = \text{pre} \cdot \mathbb{1}[\text{pre} > \theta]$ | Gemma Scope 2 `.safetensors` + `config.json`; Gemma Scope 1 `.npz` | Real **Gemma 3** (`google/gemma-scope-2-1b-it`, `4b-it`) and **Gemma 2** (`google/gemma-scope-2b-pt-res`) SAEs |
| **TopK / BatchTopK** (`topk`) | Keep top-$k$ positive pre-activations | SAELens `sae_weights.safetensors` + `cfg.json`, EleutherAI `sparsify`, `.pt`/`.pth`/`.bin` | Community sparse autoencoders on Llama, Qwen, GPT-2 |
| **ReLU** (`relu`) | $\text{ReLU}(x W_{\text{enc}} + b_{\text{enc}})$ | `.safetensors`, `.npz`, `.pt`, or local checkpoint directory | Classic L1-sparse SAEs and custom checkpoints |
| **Toy SAE** (`toy`) | Random unit-norm orthogonal TopK dictionary | Generated instantly in memory (zero download) | End-to-end SAE pipeline & causal steering verification on *any* model |
| **Demo SAE** (`demo`) | 16k simulated JumpReLU SAE with 16 semantic concepts | Built into `--demo` (L18) and `--demo-moe` (L24) | Zero-download exploration of the SAE observatory |

Neural Scope automatically detects encoder/decoder tensor orientations (`[d_model, d_sae]` vs. transposed `[d_sae, d_model]`) and auto-infers the hooked layer index from `config.json` (`hf_hook_point_in`, `hook_name`) or the filename (`layer_13_...`) whenever `layer = -1`.

---

## Hot-Plugging an SAE (`SAE ▾` Modal & CLI Flags)

### From the UI (`SAE ▾` / `SAE · L##`)

Click **`SAE ▾`** in the top bar (or click anywhere on the empty SAE canvas) to open the **Sparse Autoencoder (SAE) Plug-In** modal:

- **Compatibility-Sorted Presets:** Lists 6 built-in presets—**Gemma Scope 2** (`1B L13 / L7 / L22`, `4B L17`), **Gemma Scope 1** (`2B L20`), and **In-Memory Toy SAE**—with automatic compatibility pills (`Match ✓`, `Needs Base`, or `Any Model`) sorted for your currently loaded LLM.
- **Zero-Reload Hot-Plug:** Clicking a preset downloads (first run only) and attaches the SAE directly onto the active GPU/CPU model without reloading the LLM weights or losing your session. Once attached, the top bar button turns emerald (`SAE · L13`) and the view switches cleanly to `SAE Features`.
- **Custom Hugging Face / Local Loader:** Load any Hugging Face SAE repo + file path (or a local path starting with `/`, `./`, or `~`), optional target `Layer` (blank = auto-infer), and optional **Neuronpedia** `model` / `source` slugs for live concept labels.
- **Detach SAE:** Click **`Detach SAE`** inside the modal to unhook the SAE and immediately release its VRAM/RAM.

### From the Command Line

Attach an SAE right at startup:

```bash
# Gemma 3 1B-IT + Gemma Scope 2 Layer 13 (16k JumpReLU, ~2.4 GB VRAM total; requires HF_TOKEN)
uv run neural-scope \
  --model google/gemma-3-1b-it \
  --sae google/gemma-scope-2-1b-it \
  --sae-file resid_post/layer_13_width_16k_l0_medium/params.safetensors

# Instant Toy SAE on any local or tiny test model (zero download)
uv run neural-scope --tiny-test --sae toy --sae-layer 3

# Custom local .safetensors / .npz checkpoint with Neuronpedia labels
uv run neural-scope \
  --model google/gemma-2-2b-it \
  --sae /path/to/params.npz \
  --sae-layer 20 \
  --sae-np-model gemma-2-2b \
  --sae-np-source 20-gemmascope-res-16k
```

---

## Primary Observatory: Active Concepts & Concept Timeline

Press **`S`** (or click **`SAE Features`**) to switch the primary canvas into the SAE observatory. Non-SAE toolbar controls (`2D/3D`, `Orbit`, `Colormap`, `Gain`, `Gate`, `Trail`, Cortical Sorting, `Brush`) automatically hide to maximize canvas height, while the **Layer Rail** remains visible with a glowing marker on the hooked SAE layer (`[SAE HOOKED]`).

### 1. Active Concepts View
- **Header Strip:** Displays hooked layer, dictionary width, architecture (`L13 · 16,384F · JUMPRELU`), and live single-token telemetry:
  - **`L0`**: Number of active features with activation $> 0$ on the current token.
  - **`FVE`** *(Fraction of Variance Explained)*: $1 - \|x - \hat{x}\|_2^2 / \|x - \bar{x}\|_2^2$ — on Gemma Scope 2, typically **98%–99.3%**.
  - **`Cos`**: Cosine similarity between the true residual vector $x$ and the SAE reconstruction $\hat{x}$ (typically **0.99+**).
- **Ranked Concept Bars:** Shows the highest-firing features for the current/scrubbed token with `#id`, live human-readable description (streamed asynchronously from **Neuronpedia**, local label map, or Demo SAE), cyan-to-amber activation bar, and exact numeric score.
- **Steering Indicators:** Steered features display an inline `[+α]`, `[−α]`, or `[0 ABL]` prefix and a colored row border (emerald for Boost, amber for Suppress, crimson for Ablate).
- **Click any bar** to pin/unpin that concept across `LIVE OUTPUT` and `ATTENTION ARCS`.

### 2. Concept Timeline View (`Token × Concept`)

Click **`Concept Timeline`** in the toolbar to view a **Token × Feature** activation matrix across the streamed session:

![SAE Concept Timeline Token by Feature Heatmap](images/sae-concept-timeline.png)

- **Rows:** Top session concepts ranked by cumulative activation (pinned concept is always kept visible at the top).
- **Columns:** Streamed tokens left-to-right, with the currently scrubbed token outlined in cyan.
- **Click any cell** to simultaneously **scrub the timeline** to that token column and **pin** that concept across the observatory.

---

## `SAE CONCEPTS & STEERING` Inspector & Causal Concept Steering

When `SAE Features` is active, the bottom-right inspector switches to **`SAE CONCEPTS & STEERING`**:

| Element | Function & Details |
|---|---|
| **`L0 Active` & `Recon FVE` Gauges** | Live horizontal bar gauges showing active feature sparsity (`l0 / d_sae`) and reconstruction variance explained (`%`) for the active token. |
| **`Steer α` Slider (`10`–`500`)** | Sets the vector injection magnitude $\alpha$ (step `10`, default `150`) for `+ Boost` and `− Suppress`. Moving the slider **live-updates** any already-active boost/suppress directives immediately. *(Tip: Large-norm residual streams like Gemma 3 1B L13 have typical feature activations around `100–300`, so `α = 150–400` produces clear causal shifts; smaller/tiny models respond strongly around `α = 10–80`.)* |
| **`SAE Steer (N)` Strip + `Clear`** | Appears whenever one or more concepts are steered (`SAE Steer (1): +#1503`), synced with the `STEERED (nF)` subtitle badge. Click **`Clear`** to remove all concept steering directives at once. |
| **Concept Cards (Top 12)** | Lists each active concept's `#id`, activation value, and human-readable label. Click the header or label to **pin/unpin** the concept. |
| **`+ Boost` / `− Suppress` / `0 Ablate`** | Single-click causal steering toggles injected directly into the hooked layer's forward pass on every subsequent step:<br>• **`+ Boost`** *(emerald)*: Adds $+\alpha \cdot W_{\text{dec}}[f]$ to the hidden state.<br>• **`− Suppress`** *(amber)*: Subtracts $-\alpha \cdot W_{\text{dec}}[f]$ from the hidden state.<br>• **`0 Ablate`** *(crimson)*: Encodes the token on the fly and subtracts $-\text{act}_f \cdot W_{\text{dec}}[f]$, clamping that exact concept direction to zero.<br>Click an active button again to remove that concept's steering entry. |
| **`NP ↗` Link** | Appears automatically whenever a **Neuronpedia** mapping exists (e.g., Gemma Scope 1 & 2 presets or custom `--sae-np-model`/`--sae-np-source`), opening that exact feature's dashboard and max-activating examples on Neuronpedia in a new tab. |

> **Neuron Brush vs. SAE Concept Steering:** Use the [Steering Brush (`B`)](neuron-matrix.md#interactive-steering-brush-b) to intervene on raw MLP/Residual neurons across any layer; use **SAE Concept Steering** to inject or ablate clean, semantically labeled decoder directions (`W_dec[f]`) at the SAE's hooked layer. Both can even be combined in the same session.

---

## REST & WebSocket SAE API

| Interface | Endpoint / Command | Purpose |
|---|---|---|
| **REST** | `GET /api/sae` | Returns active SAE metadata, model dimensions, and compatibility-sorted `SAE_PRESETS` |
| **REST** | `POST /api/sae/load` | Hot-plugs an SAE (`{"source": "hf"|"local"|"toy"|"demo", "repo_id": "...", "filename": "...", "layer": -1, ...}`) without reloading the LLM |
| **REST** | `POST /api/sae/unload` | Detaches the active SAE and flushes device memory |
| **WebSocket** | `{"type": "list_sae"}` | Replies with `{"type": "sae_catalog", ...}` |
| **WebSocket** | `{"type": "load_sae", ...}` | Non-blocking hot-plug; broadcasts `sae_loading` (`loading` → `ready`/`error`), updated `model_info`, and `sae_catalog` |
| **WebSocket** | `{"type": "unload_sae"}` | Detaches active SAE, clears SAE steering, and broadcasts updated `model_info` + `sae_catalog` |
| **WebSocket** | `{"type": "steer_sae", "op": "set"|"remove"|"clear", ...}` | Updates live concept steering (`feature_id`, `mode`, `strength`, `label`) and replies with `{"type": "sae_steering_state", "summary": {"active_count": N, "entries": [...]}}` |
| **WebSocket** | `{"type": "sae_labels", "labels": {...}}` *(server → client)* | Streams newly fetched cached Neuronpedia descriptions and URLs asynchronously as tokens arrive |

---

**Previous:** [← Live Logit Lens](logit-lens.md) · **Next:** [Live Attention Arcs →](attention-arcs.md)
