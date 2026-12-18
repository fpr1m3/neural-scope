# Neural Scope User Manual

Welcome to the **Neural Scope** operator and interpretability manual. This guide documents every control, visualization mode, mouse gesture, keyboard shortcut, and telemetry metric across **Mixture-of-Experts (MoE)**, **Dense**, **Sparse Autoencoder (SAE)**, and **3D Art Studio** modes.

---

## Manual Contents

| Guide | What It Covers |
|---|---|
| **[Observatory Overview & Transport Controls](README.md)** *(this page)* | Full UI layout, Top Telemetry Bar (`Models ▾` & `SAE ▾`), Prompt & Transport controls, Timeline Scrubber, Keyboard Shortcuts, and Mode Adaptation |
| **[MoE Expert Routing & 3D Expert Stack](moe-routing.md)** | 2D Expert Routing Matrix, Current Token vs. Session Heatmap, 3D MoE Expert Stack (`3` / `O`), Click-to-Pin filtering, Router Entropy & Jaccard Turnover, and Hybrid Dense+MoE layers |
| **[WebGL2 Neuron Activation Matrix](neuron-matrix.md)** | `MLP SwiGLU` / `MoE MLP` & `Residual` streams, 2D Matrix & 3D Layer Stack, Cortical Sorting (`Weights`/`Co-Act`), Interactive Steering Brush (`B`), `Delta Z` vs. `Raw`, `Gain` / `Gate` / `Trail`, and Colormaps |
| **[Live Logit Lens](logit-lens.md)** | Layer Cascade, Token × Layer Matrix, `Prob + Lock` / `Entropy H` / `KL → Final` shading, Crystallization Layer (`★ Lock`), and synced layer-by-layer probability inspection |
| **[SAE Features & Concept Steering](sae-features.md)** | Hot-plugging Gemma Scope 2 / Gemma Scope / TopK / ReLU / Toy SAEs (`SAE ▾`), Active Concepts & Concept Timeline (`S`), live Neuronpedia labels, click-to-pin highlighting, and concept-level causal steering (`Steer α`) |
| **[Live Attention Arcs](attention-arcs.md)** | Multi-head Bézier attention arcs, Interactive Head Sharpness Strip, `Hide BOS / Start Sink` masking, `Min W` filtering, span color coding, and the Interactive Token Rail |
| **[Right Inspector Column & Practical Workflows](inspector-and-workflows.md)** | `LIVE OUTPUT`, `NEXT-TOKEN PROBS`, `TOP FIRING NEURONS`, `MOE TELEMETRY`, `SAE CONCEPTS & STEERING`, cross-panel synchronization rules, and 7 step-by-step interpretability recipes |
| **[Model Switcher, Colab GPU, Dev Proxy & API](colab-and-models.md)** | Live runtime model hot-swapping (`Models ▾` / `M`), Google Colab GPU notebook (`tailcat` / `cloudflared` / `HF_TOKEN`), `--proxy` split dev server, `--art` 3D Studio, and full REST/WebSocket API reference |

---

## Observatory Layout

Neural Scope is organized into a live telemetry header, a transport/time-travel bar, a two-panel visualization column on the left, and a synchronized inspector column on the right.

![Neural Scope Full Observatory Layout](images/overview-layout.png)

| Callout | Zone | Purpose |
|---|---|---|
| **1** | **Top Telemetry Bar** | Displays the clickable model architecture badge, **`Models ▾`** switcher (`M`), **`SAE ▾`** / **`SAE · L##`** plug-in button, streaming throughput, per-token latency, active neuron/expert/voxel count, MoE routing summary, frame counter, and WebSocket connection state. |
| **2** | **Prompt & Transport Bar** | Enter prompts, launch built-in presets, start/stop/pause/step generation, throttle token cadence (`4 t/s` default), and scrub backward through up to **256 captured frames**. |
| **3** | **Primary Observatory** | Switches seamlessly between **[MoE Experts](moe-routing.md)** (2D/3D), **[MLP / Residual Neuron Matrix](neuron-matrix.md)** (2D/3D + Cortical Sorting + Steering Brush), **[Live Logit Lens](logit-lens.md)** (Layer Cascade / Token × Layer), **[SAE Features](sae-features.md)** (Active Concepts / Concept Timeline), and **[3D Art Studio](colab-and-models.md#3d-volumetric-hologram--constellation-art-studio---art)**. Includes the clickable vertical **Layer Rail** on the left edge. |
| **4** | **Attention Arcs** | HiDPI Canvas2D **[Attention Arcs](attention-arcs.md)** synced to the active token, soloed layer, and pinned MoE expert or SAE concept, with an interactive Head Sharpness Strip, BOS sink toggle, and scrollable Token Rail. |
| **5** | **Live Output** | Streaming transcript of generated tokens with `<think>` reasoning block styling, click-to-scrub inspection, and gold highlighting for pinned MoE experts or pinned SAE concepts. |
| **6** | **Next-Token Probs** | Top-5 token probability bars (for the Final layer or any soloed intermediate layer via Logit Lens), `SMP`/`MAX` sampling badges, and an always-on ambient Logit Lens sparkline. |
| **7** | **Adaptive Telemetry Inspector** | Adapts automatically to your active view and model: **[SAE CONCEPTS & STEERING](sae-features.md#sae-concepts--steering-inspector--causal-concept-steering)** when viewing `SAE Features`, **[MOE TELEMETRY](moe-routing.md#session-heatmap--per-layer-top-k-telemetry)** (`Hot`, `Layer K`, `Neurons` tabs + Entropy/Turnover gauges) on MoE models, or **[TOP FIRING NEURONS](neuron-matrix.md)** on dense models. |
| **8** | **Active Modules Bar** | Status strip confirming all 7 active instrumentation modules: `MLP + Residual`, `MoE Routing`, `Attention Arcs`, `Logit Lens`, `Cortical Map`, `Steering`, and `SAE Features`. |

---

## Top Telemetry Bar & Prompt / Transport Controls

![Top Telemetry Bar and Prompt / Transport Controls](images/topbar-transport-controls.png)

### Top Telemetry Bar (Callouts 1–4)

| Callout | Control / Readout | Description |
|---|---|---|
| **1** | **Model Badge, `Models ▾` (`M`) & `SAE ▾`** | **Model Badge** *(clickable)* shows model ID, layer count (`L`), expert count & Top-K (`E`, `+S` for shared experts), attention heads (`H`), and active compute device (`CUDA`, `MPS`, `CPU`, or simulator). Click the badge or **`Models ▾`** (`M`) to open the **[Model Switcher & Backend](colab-and-models.md#model-switcher--backend-modal-models---m)** modal for live hot-swapping & GPU/VRAM inspection. Click **`SAE ▾`** (turns emerald **`SAE · L##`** when attached) to open the **[SAE Plug-In](sae-features.md#hot-plugging-an-sae-sae--modal--cli-flags)** modal without reloading the LLM. |
| **2** | **Speed · Latency · Active** | **`SPEED`**: Real-time generation cadence in tokens/sec (`t/s`). **`LATENCY`**: Forward-pass + telemetry capture time per step (`ms`). **`NEURONS LIVE` / `ACTIVE EXPERTS` / `HOLOGRAM VOXELS`**: Total live MLP neurons (`n_layers × mlp_dim`) on dense models, `Top-K / n_experts` on MoE models, or volumetric voxel count in `--art` mode. |
| **3** | **MoE Entropy · Drift** *(MoE only)* | Compact readout of current normalized router entropy `H` (`0.00` = razor-sharp selection, `1.00` = uniform) and Jaccard expert turnover `Δ` (`%` of Top-K experts that changed vs. the previous token). Reflects the soloed layer when a layer is selected, or the network mean otherwise. |
| **4** | **Token Counter & Connection Pill** | **`TOKEN`**: Currently inspected frame index out of total captured frames (`view / total`, up to 256-frame ring buffer). **Connection Pill**: `Connected` / `Ready` (teal), `Streaming` (pulsing cyan), `Loading…` (model hot-swap), `Stopping…` (immediate stop acknowledgment), `Paused`, `Disconnected` (auto-reconnects every 1.5s), or `Error`. |

### Prompt & Transport Bar (Callouts 5–10)

| Callout | Control | Behavior & Details |
|---|---|---|
| **5** | **Prompt Input** | Text field for your prompt. Press `Enter` (or click **Generate**) to start a new session. While focused in any `INPUT`, `TEXTAREA`, or `SELECT`, global keyboard shortcuts are suspended (except `Escape`, which closes open modals). |
| **6** | **Quick Presets** | One-click prompts tailored to the loaded model type that fill the input and immediately start streaming:<br>• **MoE models**: `Think + Code`, `Math Proof`, `Story`<br>• **Dense models**: `Induction`, `Code`, `Metaphor`<br>• **3D Art Studio (`--art`)**: `Torus Knot`, `Double Helix`, `Spiral Galaxy`, `Quantum Ripples`, `Turing Coral`, `Supernova` |
| **7** | **Generate / Stop** | **Generate** starts a new generation run (up to 128 new tokens for LLMs, or 320 frames in `--art` mode), clearing previous frames, pinned experts/SAE concepts, trails, and live `Co-Act` topology (disabled while a model is loading). **Stop** immediately suppresses incoming frames and halts generation while preserving all captured frames for timeline inspection. |
| **8** | **Pause / Resume & Step** | **Pause / Resume** (`Space`) freezes or resumes the inference loop mid-generation without losing KV cache state. **Step** advances generation by **exactly 1 token** while paused—ideal for single-frame dissection. |
| **9** | **Cadence** | Throttles the token streaming rate (`Max`, `24 t/s`, `12 t/s`, `6 t/s`, **`4 t/s` default**, `1.5 t/s`; `--art` defaults to `24 t/s`) so you can visually follow activation waves, expert switches, and SAE concepts in real time. Can be changed live mid-stream. |
| **10** | **Timeline Scrubber & LIVE** | Drag the **Timeline** slider (or use `←` / `→`) to time-travel across the last **256 captured frames**. Scrubbing disengages `LIVE` follow mode and updates every panel—current routing, cumulative MoE session heatmap up to that exact token, neuron matrix, attention arcs, Logit Lens, and SAE Active Concepts / Concept Timeline—with phosphor trails cleared so stale frames never bleed in. Click **LIVE** to snap back to the latest token and resume auto-following. |

---

## Keyboard Shortcuts

Keyboard shortcuts work globally whenever focus is not inside an `INPUT`, `TEXTAREA`, or `SELECT` (except `Escape`, which always closes open modals).

| Key | Action |
|---|---|
| `Space` | Pause / Resume active generation |
| `←` / `→` | Scrub backward / forward one frame in the 256-frame history buffer |
| `↑` / `↓` | Solo the previous / next transformer layer (wraps around `L00` ↔ `L{N-1}`, synced across Primary Observatory, Attention Arcs, Logit Lens, and Right Inspector) |
| `3` | Toggle **2D Matrix** ↔ **3D Stack** (active in `MoE Experts`, `MLP`, and `Residual` views; inactive in `Logit Lens` and `SAE Features`) |
| `O` | Toggle smooth **3D Auto-Orbit** rotation while in 3D Stack mode |
| `B` | Toggle **Interactive Steering Brush** (`+ Excite`, `− Suppress`, `0 Ablate`, `Erase`) in Neuron Matrix view |
| `L` | Toggle **Live Logit Lens** on/off (returns to your previously active source when toggled off) |
| `S` | Toggle **SAE Features** observatory (`Active Concepts` / `Concept Timeline`) on/off |
| `M` | Open / close the **Model Switcher & Backend** modal |
| `Escape` | Close an open **SAE Plug-In** or **Model Switcher** modal |
| `R` | **Reset**: clears zoom/pan/3D orbit, un-solos the selected layer, clears any pinned expert or pinned SAE concept, and clears neuron highlight beacons |

---

## Dense vs. MoE vs. Art Studio UI Adaptation

Neural Scope automatically detects the architecture of any Hugging Face model (or demo/art simulator) and configures the interface accordingly:

| UI Area | MoE Mode (`--demo-moe`, Qwen3-MoE, Granite-MoE, OLMoE, Mixtral, DeepSeek) | Dense Mode (`--demo`, Gemma 3/2, Qwen3, Llama, Mistral, Phi) | 3D Art Studio (`--art`) |
|---|---|---|---|
| **Default Primary Source** | `MoE Experts` (+ `MoE MLP`, `Residual`, `Logit Lens`, `SAE Features`) | `MLP SwiGLU` (+ `Residual`, `Logit Lens`, `SAE Features`) | `3D Hologram` (+ `MoE Constellations`, `Residual`, `Logit Lens`, `SAE Features`) |
| **Default Camera & Speed** | 2D Matrix · `4 t/s` | 2D Matrix · `4 t/s` | **3D Stack + Auto-Orbit** · `24 t/s` · trail `0.65` |
| **Top Bar Telemetry** | `ACTIVE EXPERTS` + `MOE ENTROPY · DRIFT` | `NEURONS LIVE` (`n_layers × mlp_dim`) | `HOLOGRAM VOXELS` + `MOE ENTROPY · DRIFT` |
| **Quick Presets** | `Think + Code`, `Math Proof`, `Story` | `Induction`, `Code`, `Metaphor` | 6 procedural 3D sculpture scenes |
| **Bottom-Right Inspector** | `MOE TELEMETRY` (or `SAE CONCEPTS & STEERING` when `SAE Features` is active) | `TOP FIRING NEURONS` (or `SAE CONCEPTS & STEERING` when `SAE Features` is active) | `MOE TELEMETRY` (or `SAE CONCEPTS & STEERING`) |

---

**Next:** Explore [MoE Expert Routing & 3D Expert Stack →](moe-routing.md)
