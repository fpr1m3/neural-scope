# Neural Scope

**Real-time GPU-accelerated neuron activation, Mixture-of-Experts (MoE) routing, and attention arc observatory for local LLMs.**

Watch live **MoE Expert Routing Matrices (`48L × 128E` Top-8)**, **3D Expert Circuit Pathways**, **SwiGLU MLP neurons**, and **multi-head attention arcs** fire in real time on **NVIDIA GPUs (RTX 4090 / CUDA)**, **Apple Silicon (M5 MacBook Pro / MPS)**, or **CPU** (with compact MoEs like `ibm-granite/granite-3.1-1b-a400m-instruct`).

---

## Features

- **Automatic Dense & MoE Detection:** Auto-detects dense SwiGLU/MLP transformers (`Qwen3`, `Llama`, `Gemma`, `Mistral`, `Phi`, `GPT-2`) and Mixture-of-Experts transformers (`Qwen3-MoE`, `Qwen2-MoE`, `Granite-MoE`, `OLMoE`, `Mixtral`, `DeepSeek-MoE`, including hybrid dense+MoE layers and shared experts) across `transformers` 4.51+ and 5.x.
- **Live Expert Routing Matrix & Cumulative Session Heatmap:** Visualize all `48L × 128E` (or `24L × 32E`) experts where dormant experts stay dark and Top-K active experts glow proportional to routing weight. Toggle between **Current Token Routing** and **Cumulative Session Heatmap** to watch expert specialization emerge across `<think>` reasoning, code, math, and prose.
- **3D Expert Circuit Pathways:** Interactive drag-to-orbit 3D stack of layer slabs with luminous edges connecting Top-K active experts from Layer `L → L+1`.
- **MoE Telemetry Inspector & Clickable Expert Filtering:** Live per-layer router entropy, Jaccard expert turnover rate (`% changed vs. prev token`), hottest session experts, per-layer Top-K weight breakdown, and **click-to-pin any Expert `(L, E)`** to highlight every token in the transcript and attention rail that routed through it.
- **Full-Network WebGL2 Neuron Matrix (2D & 3D Stack):** Streams every layer's SwiGLU MLP / MoE MLP output or residual stream over a zero-copy binary WebSocket (`uint8` `R8` GPU texture) with Delta Z-score vs. Raw mode.
- **Live Attention Arcs:** Draws glowing Bézier arcs synced with layer selection, a clickable **head sharpness strip**, and a one-click **Hide BOS Sink** toggle.
- **Time-Travel Scrubber & Cadence Throttle:** Throttle streams to 1.5–12 tok/s, pause/step token-by-token, or scrub backward across 256 frames (updating both current routing and cumulative session heatmaps to the exact scrubbed token).
- **Zero Frontend Build Step:** Pure ES modules + WebGL2 + Canvas2D served straight from FastAPI.

---

## Quickstart

### 1. Clone & install (RTX 4090 / M5 MacBook Pro / CPU)

Using [`uv`](https://docs.astral.sh/uv/) (recommended):

```bash
git clone https://github.com/fpr1m3/neural-scope.git
cd neural-scope
uv sync
```

For 4-bit quantization on CUDA (needed for `Qwen/Qwen3-30B-A3B` on a 24 GB RTX 4090):

```bash
uv sync --extra quant
```

*(On Linux/Windows with an RTX 4090, make sure PyTorch has CUDA enabled—e.g. `uv pip install torch --index-url https://download.pytorch.org/whl/cu126` if `torch.cuda.is_available()` is false.)*

### 2. Run on Qwen3-30B-A3B MoE (RTX 4090, 4-bit NF4, ~17–18 GB VRAM)

On the RTX 4090 machine:
```bash
uv run neural-scope --model Qwen/Qwen3-30B-A3B --load-in-4bit --host 0.0.0.0 --port 8765
```

Then open `http://<4090-lan-ip>:8765` on your MacBook Pro, or forward over SSH:
```bash
ssh -L 8765:127.0.0.1:8765 user@your-4090-host
# Open http://localhost:8765 on your Mac
```

### 3. Run a Small Real MoE on CPU or M5 Mac (Granite 3.1 1B-A400M)

`ibm-granite/granite-3.1-1b-a400m-instruct` (1.3B total / 400M active, 24 layers × 32 experts, Top-8) runs fast on CPU or MPS (~2.6 GB in `bf16`):

```bash
uv run neural-scope --model ibm-granite/granite-3.1-1b-a400m-instruct --dtype bf16
```

### 4. Run Dense Qwen3-4B (auto-detects CUDA on 4090 or MPS on M5 Mac)

```bash
uv run neural-scope --model Qwen/Qwen3-4B-Instruct-2507
```

### 5. Instant Zero-Download Demos & In-Memory PyTorch Verification

- **Full-scale 48L × 128E Top-8 simulated `Qwen3-30B-A3B` MoE demo (zero download):**
  ```bash
  uv run neural-scope --demo-moe
  ```
- **Full-scale 36L × 9,728N simulated dense `Qwen3-4B` demo (zero download):**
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

---

## Keyboard Shortcuts

| Key | Action |
|---|---|
| `Space` | Pause / Resume generation |
| `←` / `→` | Scrub backward / forward through token history |
| `↑` / `↓` | Solo previous / next transformer layer (synced across MoE / Neurons & Attention) |
| `3` | Toggle 2D Matrix ↔ 3D Expert Circuits / 3D Layer Stack |
| `R` | Reset zoom, pan, layer selection, and pinned expert |

---

## How It Works Under the Hood

1. **Zero-Stall PyTorch Hooks (`neural_scope/hooks.py`):**
   - **MoE models:** Hooks each MoE layer's router (`mlp.gate` / `block_sparse_moe.router`), the active MoE block output, and each decoder layer's residual output. Computes softmax probabilities, Top-K indices/weights, normalized per-layer router entropy, Jaccard expert turnover vs. the previous token, and cumulative session expert counts **on-device in one batched `.cpu()` transfer per token**—without copying or materializing full expert weights.
   - **Dense models:** Pre-hooks `mlp.down_proj` (exact post-SwiGLU activations `SiLU(gate(x)) * up(x)`) plus residual stream outputs with GPU-side EMA Delta Z-score normalization.
2. **Eager Attention Capture (`neural_scope/engine.py`):** Loads models with `attn_implementation="eager"` and KV caching (`use_cache=True, output_attentions=True`), slicing only the latest token's `[layers, heads, seq_len]` attention weights on GPU and releasing intermediate tensors immediately to protect 24 GB VRAM budgets.
3. **Binary WebSocket Protocol (`neural_scope/protocol.py`):** Streams each token as a single `NSCP` binary frame (`neurons_u8` + `attention_u8` + optional `router_u8`) decoded zero-copy in the browser (`protocol.js`).
