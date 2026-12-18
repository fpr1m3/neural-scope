# Neural Scope User Manual

Welcome to the **Neural Scope** operator and interpretability manual. This guide documents every control, visualization mode, mouse gesture, keyboard shortcut, and telemetry metric across both **Mixture-of-Experts (MoE)** and **Dense** transformer models.

---

## Manual Contents

| Guide | What It Covers |
|---|---|
| **[Observatory Overview & Transport Controls](README.md)** *(this page)* | Full UI layout, Top Telemetry Bar, Prompt & Transport controls, Timeline Scrubber, Keyboard Shortcuts, and Dense vs. MoE mode differences |
| **[MoE Expert Routing & 3D Expert Stack](moe-routing.md)** | 2D Expert Routing Matrix, Current Token vs. Session Heatmap, 3D MoE Expert Stack, Click-to-Pin filtering, Router Entropy & Jaccard Turnover, and Hybrid Dense+MoE layers |
| **[WebGL2 Neuron Activation Matrix](neuron-matrix.md)** | `MLP SwiGLU` / `MoE MLP` & `Residual` streams, 2D Matrix & 3D Layer Stack, `Delta Z` vs. `Raw` normalization, `Gain` / `Gate` / `Trail` controls, and Colormaps |
| **[Live Logit Lens](logit-lens.md)** | Layer Cascade, Token × Layer Matrix, `Prob + Lock` / `Entropy H` / `KL → Final` shading, Crystallization Layer (`★ Lock`), and synced layer-by-layer probability inspection |
| **[Live Attention Arcs](attention-arcs.md)** | Multi-head Bézier attention arcs, Interactive Head Sharpness Strip, `Hide BOS / Start Sink` masking, `Min W` filtering, span color coding, and the Interactive Token Rail |
| **[Right Inspector Column & Practical Workflows](inspector-and-workflows.md)** | `LIVE OUTPUT`, `NEXT-TOKEN PROBS`, `TOP FIRING NEURONS`, `MOE TELEMETRY`, cross-panel synchronization rules, and 5 step-by-step interpretability recipes |

---

## Observatory Layout

Neural Scope is organized into a live telemetry header, a transport/time-travel bar, a two-panel visualization column on the left, and a synchronized inspector column on the right.

![Neural Scope Full Observatory Layout](images/overview-layout.png)

| Callout | Zone | Purpose |
|---|---|---|
| **1** | **Top Telemetry Bar** | Displays the loaded model architecture badge, streaming throughput, per-token latency, active neuron/expert count, MoE routing summary, frame counter, and WebSocket connection state. |
| **2** | **Prompt & Transport Bar** | Enter prompts, launch built-in presets, start/stop/pause/step generation, throttle token cadence, and scrub backward through up to **256 captured frames**. |
| **3** | **Primary Observatory** | Switches seamlessly between **[MoE Experts](moe-routing.md)** (2D/3D), **[MLP / Residual Neuron Matrix](neuron-matrix.md)** (2D/3D), and **[Live Logit Lens](logit-lens.md)** (Layer Cascade / Token × Layer). Includes the clickable vertical **Layer Rail** on the left edge. |
| **4** | **Attention Arcs** | HiDPI Canvas2D **[Attention Arcs](attention-arcs.md)** synced to the active token and soloed layer, with an interactive Head Sharpness Strip, BOS sink toggle, and scrollable Token Rail. |
| **5** | **Live Output** | Streaming transcript of generated tokens with `<think>` reasoning block styling, click-to-scrub inspection, and gold highlighting for pinned MoE experts. |
| **6** | **Next-Token Probs** | Top-5 token probability bars (for the Final layer or any soloed intermediate layer via Logit Lens), `SMP`/`MAX` sampling badges, and an always-on ambient Logit Lens sparkline. |
| **7** | **MoE / Neuron Inspector** | Adapts automatically to the model architecture: **[MOE TELEMETRY](moe-routing.md#moe-telemetry-inspector)** (`Hot`, `Layer K`, `Neurons` tabs + Entropy/Turnover gauges) on MoE models, or **[TOP FIRING NEURONS](neuron-matrix.md#top-firing-neurons-inspector)** on dense models. |
| **8** | **Active Modules Bar** | Status strip indicating active instrumentation modules (`MLP + Residual`, `MoE Routing`, `Attention Arcs`, `Logit Lens`) and upcoming `SAE · Next` overlay support. |

---

## Top Telemetry Bar & Prompt / Transport Controls

![Top Telemetry Bar and Prompt / Transport Controls](images/topbar-transport-controls.png)

### Top Telemetry Bar (Callouts 1–4)

| Callout | Control / Readout | Description |
|---|---|---|
| **1** | **Model & Architecture Badge** | Shows the model ID, layer count (`L`), expert count & Top-K (`E`, `+S` if a shared expert is present), attention head count (`H`), and active compute device (`CUDA`, `MPS`, `CPU`, or simulator). |
| **2** | **Speed · Latency · Active** | **`SPEED`**: Real-time generation cadence in tokens/sec (`t/s`). **`LATENCY`**: Forward-pass + telemetry capture time per step (`ms`). **`NEURONS LIVE` / `ACTIVE EXPERTS`**: Total live MLP neurons (`n_layers × mlp_dim`) on dense models, or `Top-K / n_experts` on MoE models. |
| **3** | **MoE Entropy · Drift** *(MoE only)* | Compact readout of current normalized router entropy `H` (`0.00` = razor-sharp selection, `1.00` = uniform) and Jaccard expert turnover `Δ` (`%` of Top-K experts that changed vs. the previous token). Reflects the soloed layer when a layer is selected, or the network mean otherwise. |
| **4** | **Token Counter & Connection Pill** | **`TOKEN`**: Currently inspected frame index out of total captured frames (`view / total`, up to 256-frame ring buffer). **Connection Pill**: `Connected` / `Ready` (teal), `Streaming` (pulsing cyan), `Paused`, `Disconnected` (auto-reconnects every 1.5s), or `Error`. |

### Prompt & Transport Bar (Callouts 5–10)

| Callout | Control | Behavior & Details |
|---|---|---|
| **5** | **Prompt Input** | Text field for your prompt. Press `Enter` (or click **Generate**) to start a new session. While focused in the prompt input, global keyboard shortcuts are suspended so you can type freely. |
| **6** | **Quick Presets** | One-click prompts tailored to the loaded model type that fill the input and immediately start streaming:<br>• **MoE models**: `Think + Code`, `Math Proof`, `Story`<br>• **Dense models**: `Induction`, `Code`, `Metaphor` |
| **7** | **Generate / Stop** | **Generate** starts a new generation run (up to 128 new tokens by default), clearing previous frames and resetting trails/pinned experts. **Stop** immediately halts active generation while preserving all captured frames for timeline inspection. |
| **8** | **Pause / Resume & Step** | **Pause / Resume** (`Space`) freezes or resumes the inference loop mid-generation without losing KV cache state. **Step** advances generation by **exactly 1 token** while paused—ideal for single-frame dissection. |
| **9** | **Cadence** | Throttles the token streaming rate (`Max`, `24 t/s`, `12 t/s` default, `4 t/s`, `1.5 t/s`) so you can visually follow activation waves and expert switches in real time. Can be changed live mid-stream. |
| **10** | **Timeline Scrubber & LIVE** | Drag the **Timeline** slider (or use `←` / `→`) to time-travel across the last **256 captured frames**. Scrubbing disengages `LIVE` follow mode and updates every panel—current routing, cumulative MoE session heatmap up to that exact token, neuron matrix, attention arcs, and Logit Lens—with phosphor trails cleared so stale frames never bleed in. Click **LIVE** to snap back to the latest token and resume auto-following. |

---

## Keyboard Shortcuts

Keyboard shortcuts work globally whenever the cursor is not inside the Prompt Input box.

| Key | Action |
|---|---|
| `Space` | Pause / Resume active generation |
| `←` / `→` | Scrub backward / forward one frame in the 256-frame history buffer |
| `↑` / `↓` | Solo the previous / next transformer layer (wraps around `L00` ↔ `L{N-1}`, synced across Primary Observatory, Attention Arcs, Logit Lens, and Right Inspector) |
| `3` | Toggle **2D Matrix** ↔ **3D Stack** (active in `MoE Experts`, `MLP`, and `Residual` views) |
| `O` | Toggle smooth **3D Auto-Orbit** rotation while in 3D Stack mode |
| `B` | Toggle **Interactive Steering Brush** (`+ Excite`, `− Suppress`, `0 Ablate`, `Erase`) in Neuron Matrix view |
| `L` | Toggle **Live Logit Lens** on/off (returns to your previously active non-lens source when toggled off) |
| `R` | **Reset**: clears zoom/pan/3D orbit, un-solos the selected layer, clears any pinned expert, and clears neuron highlight beacons |

---

## Dense vs. MoE UI Adaptation

Neural Scope automatically detects the architecture of any Hugging Face model (or demo simulator) and configures the interface accordingly:

| UI Area | MoE Mode (`--demo-moe`, Qwen3-MoE, Granite-MoE, Mixtral, DeepSeek) | Dense Mode (`--demo`, Qwen3, Llama, Gemma, Mistral, Phi) |
|---|---|---|
| **Default Primary Source** | `MoE Experts` (with `MoE MLP`, `Residual`, `Logit Lens` also available) | `MLP SwiGLU` (with `Residual`, `Logit Lens` also available) |
| **Top Bar Telemetry** | Shows `ACTIVE EXPERTS` and `MOE ENTROPY · DRIFT` | Shows `NEURONS LIVE` (`n_layers × mlp_dim`) |
| **Quick Presets** | `Think + Code`, `Math Proof`, `Story` | `Induction`, `Code`, `Metaphor` |
| **Bottom-Right Inspector** | `MOE TELEMETRY` (Entropy/Turnover gauges + `Hot` / `Layer K` / `Neurons` tabs + Pinned Expert bar) | `TOP FIRING NEURONS` (Top-10 highest-magnitude spikes, click to locate) |

---

**Next:** Explore [MoE Expert Routing & 3D Expert Stack →](moe-routing.md)
