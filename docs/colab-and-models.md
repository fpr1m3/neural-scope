# Model Switcher, Colab GPU Backend, Dev Proxy & API

Neural Scope separates the **PyTorch inference backend** from the **static WebGL2/Canvas2D observatory UI**, allowing you to hot-swap LLMs at runtime from the browser, run heavy GPUs (T4 / L4 / A100) on **Google Colab**, and iterate on local UI changes instantaneously over a `--proxy` split dev server.

---

## Model Switcher & Backend Modal (`Models ▾` / `M`)

Click **`Models ▾`** (or click the **Model Badge** in the top bar, or press **`M`**) to open the **Model Switcher & Backend** modal. Press **`Escape`** anytime to close it.

### Hardware & Proxy Readout
The modal header displays your live backend hardware:
- **CUDA GPU:** GPU model name + live free / total VRAM (e.g., `NVIDIA L4 · 19.6 GB free / 22.0 GB`).
- **Apple Silicon / CPU:** `Apple Silicon (MPS)` or `CPU Host`.
- **Remote Proxy Tag:** When connected via `--proxy`, appends `· Remote (http://127.0.0.1:8766)` so you always know which GPU host is backing the UI.

### Curated Model Presets & VRAM Fit Badges

Neural Scope ships with **12 curated presets** across Dense, MoE, Gemma Scope SAE-ready, 4-bit NF4, and zero-download modes. On CUDA hosts, each preset automatically computes a VRAM fit badge (`vram_gb + 1.0 GB headroom <= total VRAM`):

| Preset | Model ID / Mode | Architecture | Precision | Approx. VRAM |
|---|---|---|---|---|
| **Granite 3.1 1B-A400M** | `ibm-granite/granite-3.1-1b-a400m-instruct` | MoE (24L · 32E Top-8) | `bf16` | ~2.6 GB |
| **Gemma 3 1B-IT** *(Gemma Scope 2)* | `google/gemma-3-1b-it` | Dense (26L · 16k SAE ready) | `bf16` | ~2.2 GB |
| **Gemma 2 2B-IT** *(Gemma Scope 1)* | `google/gemma-2-2b-it` | Dense (26L · 16k SAE ready) | `bf16` | ~5.2 GB |
| **Qwen3-4B-Instruct** | `Qwen/Qwen3-4B-Instruct-2507` | Dense (36L · 9,728N) | `bf16` | ~8.1 GB |
| **OLMoE-1B-7B** | `allenai/OLMoE-1B-7B-0125-Instruct` | MoE (16L · 64E Top-8) | 4-bit NF4 | ~4.8 GB |
| **Qwen3-8B** | `Qwen/Qwen3-8B` | Dense (36L · 12,288N) | 4-bit NF4 | ~6.0 GB |
| **Qwen3-30B-A3B** | `Qwen/Qwen3-30B-A3B` | MoE (48L · 128E Top-8) | 4-bit NF4 | ~16.2 GB |
| **Demo MoE (`--demo-moe`)** | Simulated `Qwen3-30B-A3B` | MoE + Demo SAE (48L · 128E) | `uint8` | Zero DL |
| **Demo Dense (`--demo`)** | Simulated `Qwen3-4B` | Dense + Demo SAE (36L · 9,728N) | `uint8` | Zero DL |
| **3D Art Studio (`--art`)** | Procedural 3D Volumetric SDF | 3D Hologram + MoE Constellations | `uint8` | Zero DL |
| **Tiny PyTorch MoE** | In-memory `Qwen3MoeForCausalLM` | Real PyTorch MoE (6L · 16E Top-4) | `fp32` | Zero DL |
| **Tiny PyTorch Dense** | In-memory `Qwen3ForCausalLM` | Real PyTorch Dense (6L · 384N) | `fp32` | Zero DL |

### Custom Hugging Face Models & Safe VRAM Cleanup
- Enter any Hugging Face model ID (or local path) in the **Custom Hugging Face Model** form, choose `Dtype` (`auto`, `bf16`, `fp16`, `fp32`), and optionally check **`4-bit NF4`** (CUDA only).
- During a hot-swap, `EngineManager` cancels active streams, detaches all PyTorch & Accelerate hooks, clears quantized `NF4Experts3D` state dicts and attached SAEs, runs `gc.collect()` + `torch.cuda.empty_cache()`, and streams the new weights directly onto the active CUDA device (`device_map={"": current_device()}`) before broadcasting `model_info` to all connected clients.
- Pass **`--no-model-switch`** on shared or locked-down servers to disable both runtime model hot-swapping and runtime SAE hot-plugging (returns HTTP `403`).

---

## Google Colab GPU Backend (`notebooks/colab_backend.ipynb`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fpr1m3/neural-scope/blob/main/notebooks/colab_backend.ipynb)

Run PyTorch GPU inference on **Colab Free T4 (16 GB)**, **Colab Pro L4 (24 GB)**, or **A100 (40/80 GB)** while interacting with Neural Scope from your local browser or coding environment:

1. **Cell 1 — Install:** Clones/pulls `fpr1m3/neural-scope`, installs dependencies (`bitsandbytes`, `fastapi`, `uvicorn`, `httpx`, `websockets`, `safetensors`), and installs a checksum-verified `tailcat` binary.
2. **Cell 2 — Configure:**
   - Pick any starter `MODEL_PRESET` (including `google/gemma-3-1b-it`, `google/gemma-2-2b-it`, `ibm-granite/granite-3.1-1b-a400m-instruct`, `Qwen/Qwen3-8B`, `Qwen/Qwen3-30B-A3B`) or enter `CUSTOM_MODEL_ID`.
   - **Gated Models (`HF_TOKEN`):** For gated Hugging Face repos like **Gemma 3**, **Gemma 2**, **Gemma Scope 2**, or **Llama**, save your Hugging Face token as a Colab Secret named **`HF_TOKEN`** (sidebar 🔑 key icon, toggle *Notebook access* ON). Cell 2 automatically exports it to `os.environ["HF_TOKEN"]`.
   - **Persistent Cache (`USE_DRIVE_CACHE`):** Optionally mounts Google Drive for persistent `HF_HOME` model caching and writes `colab-endpoint.json`.
   - **Tunnel Mode (`TUNNEL_MODE`):**
     - `tailcat` *(recommended)*: Private, end-to-end encrypted WireGuard peer-to-peer tunnel with zero public URL exposure.
     - `cloudflared`: Public HTTPS Cloudflare Quick Tunnel (auto-generates a 24-byte `API_TOKEN` whenever `API_TOKEN` is left blank).
     - `both`: Launches both tunnels simultaneously.
3. **Cell 3 — Launch Backend & Tunnel:** Starts `neural-scope --device cuda` with unbuffered logs, waits for `/api/health`, reports VRAM usage, and prints ready-to-paste `tailcat forward` and `--proxy` commands.
4. **Cell 4 — Utilities:** Inspects live hardware/VRAM, active model, and active SAE status, and provides copy-paste snippets for hot-swapping models (`POST /api/models/load`) or hot-plugging SAEs (`POST /api/sae/load`) straight from Colab.

---

## Split Dev Proxy (`--proxy`)

When developing frontend visualizations or connecting to a remote Colab / RTX 4090 GPU, use the split dev proxy so local edits to `neural_scope/static/` take effect on refresh without restarting or reloading the remote GPU model:

```bash
# Terminal 1: Forward the private Colab tailcat address to local port 8766
tailcat forward <tc-addr> 8766:8765

# Terminal 2: Serve local static UI on :8765 while proxying /api/* and /ws to :8766
uv run neural-scope --proxy http://127.0.0.1:8766 --port 8765
```

- **Zero-Cache Local Static Assets:** Serves `/` and `/static/*` from your local workspace with `Cache-Control: no-store, max-age=0`.
- **Full API & Binary WebSocket Forwarding:** Proxies `/api/*` with a 1800-second read timeout (so multi-GB Hugging Face downloads never time out) and forwards binary `NSCP` WebSocket frames with low-latency backpressure (`max_queue=4`).
- **Token Auth (`--token` / `$NEURAL_SCOPE_TOKEN`):** Protects `/api/*` and `/ws` via `X-Neural-Scope-Token`, `Authorization: Bearer <token>`, or `?token=<token>` (also forwarded automatically when passing `--token` to `--proxy`).
- **Proxy Health Check:** `GET /api/proxy-status` returns proxy status alongside upstream `/api/health`.

---

## 3D Volumetric Hologram & Constellation Art Studio (`--art`)

Launch the procedural 3D visual showcase with zero model download (`--art` or select **`3D Art Studio`** in `Models ▾`):

```bash
uv run neural-scope --art
# Optional starting scene:
uv run neural-scope --art --art-scene double_helix
```

- **6 Built-In Scenes (Quick Presets):** `Torus Knot`, `Double Helix`, `Spiral Galaxy`, `Quantum Ripples`, `Turing Coral`, and `Supernova` (plus custom prompt-seeded harmonic sculptures).
- **Auto-Configured UI:** Opens in **3D Stack** (`32L × 128×64` volumetric voxels in `3D Hologram` mode + `32L × 16×8` `MoE Constellations` mode), enables smooth **Auto-Orbit** (`O`), sets cadence to `24 t/s`, trail to `0.65`, and streams 320 frames per generation.

---

## Complete REST & WebSocket API Reference

### REST Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Status, `loading` flag, `model_id`, `mode`, `has_sae`, and `allow_model_switch` |
| `GET` | `/api/info` | Full active model metadata (`n_layers`, `mlp_dim`, `hidden_dim`, MoE specs, `has_sae`, `sae`) |
| `GET` | `/api/models` | Active model, GPU/VRAM hardware telemetry, and VRAM-fit-annotated `MODEL_PRESETS` |
| `POST` | `/api/models/load` | Runtime hot-swap to another HF/Demo/Art/Tiny model (`mode`, `model_id`, `dtype`, `load_in_4bit`, `art_scene`) |
| `GET` | `/api/sae` | Active SAE metadata and compatibility-sorted `SAE_PRESETS` |
| `POST` | `/api/sae/load` | Hot-plug a Hugging Face, local, Toy, or Demo SAE onto the live model |
| `POST` | `/api/sae/unload` | Detach the active SAE and flush VRAM/RAM |
| `GET` | `/api/topology?source=mlp\|residual` | Compute deterministic weight-geometry cortical permutation |
| `GET` | `/api/proxy-status` | *(Proxy mode only)* Reports proxy upstream URL and upstream `/api/health` |

### WebSocket Commands (`/ws`)

| Client Command (`type`) | Behavior |
|---|---|
| `ping` | Replies `pong` (25s heartbeat) |
| `generate` | Starts token streaming (`prompt`, `max_new_tokens`, `source`, `norm_mode`, `logit_lens`, `max_tps`, sampling params) |
| `stop` / `pause` / `resume` / `step` | Live generation transport controls |
| `config` | Live mid-stream updates to `source` (`mlp`, `residual`, `experts`, `logit_lens`, `sae`), `norm_mode`, `logit_lens`, or `max_tps` |
| `topology` | Requests `weights` or live session `coact` cortical permutation |
| `steer` | Applies `paint`, `set`, or `clear` neuron-level steering brush entries (`mlp` / `residual` / `all`) |
| `list_models` / `load_model` | Queries `models_catalog` or triggers non-blocking runtime model hot-swap (broadcasts `model_loading` + `model_info`) |
| `list_sae` / `load_sae` / `unload_sae` | Queries `sae_catalog` or hot-plugs/detaches an SAE (broadcasts `sae_loading` + `model_info` + `sae_catalog`) |
| `steer_sae` | Sets, removes, or clears SAE concept-level steering directives (`boost`, `suppress`, `ablate`) |

---

**Previous:** [← Right Inspector Column & Practical Workflows](inspector-and-workflows.md) · **Back to:** [Observatory Overview ↑](README.md)
