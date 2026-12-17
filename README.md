# Neural Scope

**Real-time GPU-accelerated neuron activation & attention arc observatory for local LLMs.**

Watch all **350,208 SwiGLU MLP neurons** and **32-head attention arcs** of a local 4B model (like `Qwen/Qwen3-4B-Instruct-2507`) fire live at interactive frame rates on **Apple Silicon (M5 MacBook Pro / MPS)** or **NVIDIA GPUs (RTX 4090 / CUDA)**.

---

## Features

- **Full-Network WebGL2 Neuron Matrix (2D & 3D Stack):** Streams every layer's gated MLP activations (`down_proj` pre-hook) or residual stream over a zero-copy binary WebSocket (`uint8` `R8` GPU texture) with peak-preserving GLSL supersampling so sparse outlier neurons stay visible even when zoomed out.
- **Delta Z-Score vs. Raw Mode:** Maintains a per-neuron exponential moving average (EMA) on the GPU to strip out static "massive activation" columns and reveal token-specific bursts.
- **Live Attention Arcs:** Draws glowing Bézier arcs from each generated token back to attended prompt/context tokens with layer/head soloing, a clickable **32-head sharpness strip**, and a one-click **Hide BOS Sink** toggle.
- **Time-Travel Scrubber & Cadence Throttle:** Slow down a 60+ tok/s stream to 4 tok/s, pause/step token-by-token, or scrub backward across the entire generation history at 60 FPS.
- **Zero Frontend Build Step:** Pure ES modules + WebGL2 + Canvas2D served straight from FastAPI.

---

## Quickstart

### 1. Clone & install (works on both M5 MacBook Pro & RTX 4090)

Using [`uv`](https://docs.astral.sh/uv/) (recommended):

```bash
git clone https://github.com/fpr1m3/neural-scope.git
cd neural-scope
uv sync
```

*(On Linux/Windows with an RTX 4090, make sure PyTorch is installed with CUDA support—e.g. `uv pip install torch --index-url https://download.pytorch.org/whl/cu126` if `torch.cuda.is_available()` is false.)*

Or with standard `pip`:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

### 2. Run on Qwen3-4B (auto-detects CUDA on 4090 or MPS on M5 Mac)

```bash
uv run neural-scope --model Qwen/Qwen3-4B-Instruct-2507
```

Then open **http://localhost:8765** in your browser.

> **Memory footprint:** `Qwen/Qwen3-4B-Instruct-2507` in `bfloat16` takes ~8.1 GB RAM/VRAM—comfortable on both an M5 MacBook Pro (unified memory) and an RTX 4090 (24 GB VRAM). For larger models on CUDA, add `--load-in-4bit` (after `uv sync --extra quant`).

### 3. Run on RTX 4090 and view from your MacBook Pro

On the RTX 4090 machine:
```bash
uv run neural-scope --model Qwen/Qwen3-4B-Instruct-2507 --host 0.0.0.0 --port 8765
```
Then either open `http://<4090-lan-ip>:8765` on your MacBook Pro, or forward over SSH:
```bash
ssh -L 8765:127.0.0.1:8765 user@your-4090-host
# Open http://localhost:8765 on your Mac
```

### 4. Instant Zero-Download Demo & Tiny PyTorch Modes

- **Full-scale 36L × 9,728N simulated Qwen3-4B demo (zero download):**
  ```bash
  uv run neural-scope --demo
  ```
- **In-memory tiny real PyTorch `Qwen3ForCausalLM` (tests real hooks & eager attention):**
  ```bash
  uv run neural-scope --tiny-test
  ```

---

## Keyboard Shortcuts

| Key | Action |
|---|---|
| `Space` | Pause / Resume generation |
| `←` / `→` | Scrub backward / forward through token history |
| `↑` / `↓` | Solo previous / next transformer layer (synced across Neurons & Attention) |
| `3` | Toggle 2D Matrix ↔ 3D Stacked Layer perspective |
| `R` | Reset zoom, pan, and layer selection |

---

## How It Works Under the Hood

1. **Zero-Stall PyTorch Hooks (`neural_scope/hooks.py`):** Attaches lightweight `forward_pre_hook`s to each layer's `mlp.down_proj` (capturing exact post-SwiGLU gated neuron activations `SiLU(gate(x)) * up(x)`) plus post-hooks on each decoder layer for the residual stream. Hooks keep references on-device and perform **one single `.cpu()` transfer per token** after GPU-side EMA normalization and `uint8` quantization.
2. **Eager Attention Capture (`neural_scope/engine.py`):** Loads the model with `attn_implementation="eager"` and KV caching (`use_cache=True, output_attentions=True`), extracting the newly generated token's `[layers, heads, seq_len]` attention weights on GPU and quantizing to `uint8`.
3. **Binary WebSocket Protocol (`neural_scope/protocol.py`):** Streams each token as a single binary frame (`~350–650 KB`) decoded zero-copy in JS into a WebGL2 `R8` texture (`gl.texSubImage2D`).

### Roadmap (Pre-wired in the hook bank)
- [ ] **Live Logit Lens:** Project each layer's captured residual stream through `norm` + `lm_head` to watch the predicted word crystallize layer-by-layer.
- [ ] **Sparse Autoencoder (SAE) Concepts:** Plug-in SAE encoder to highlight human-readable features alongside raw neurons.
