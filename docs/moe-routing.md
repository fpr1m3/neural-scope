# MoE Expert Routing & 3D Expert Stack

> **Applies to:** Mixture-of-Experts models (`--demo-moe`, `--tiny-moe-test`, `Qwen/Qwen3-30B-A3B`, `ibm-granite/granite-3.1-1b-a400m-instruct`, `allenai/OLMoE-1B-7B-0125-Instruct`, `Mixtral`, `DeepSeek-MoE`, including hybrid Dense+MoE stacks and models with shared experts), plus `--art` (`MoE Constellations`).

Neural Scope hooks every MoE layer's router gate (`mlp.gate` / `block_sparse_moe.router`) directly on GPU and streams exact Top-K expert indices, routing weights, normalized router entropy, Jaccard expert turnover, and compressed full-expert probability maps (`router_u8`) on every token.

---

## How Sparse Top-K MoE Routing Works

In each MoE transformer layer, the router projects the incoming residual vector $x$ across all $E$ experts, applies softmax, and routes the token exclusively to the **Top-K** experts (for example, 8 out of 128 experts in `Qwen3-30B-A3B`). Dormant experts are skipped, while active experts contribute proportionally to their routing weights $w_1 \dots w_K$ before being added back into the residual stream.

![Mixture-of-Experts Sparse Top-K Routing Concept](images/concept-moe-routing.jpg)

---

## 2D MoE Expert Routing Matrix & Controls

In **2D Matrix** mode, each **row** is a transformer layer (`L00` at top to `L{N-1}` at bottom) and each **column** is an expert (`E0` through `E{E-1}`). Dormant experts stay dark obsidian with faint sub-threshold probability haze; Top-K active experts glow according to their routing weight relative to that layer's peak weight.

![MoE Expert Routing Matrix 2D Controls and Click-to-Pin Filtering](images/moe-routing-2d-controls.png)

### Control Reference (Callouts 1–13)

| Callout | Control | Function & Tips |
|---|---|---|
| **1** | **2D Matrix / 3D Stack** (`3`) | Toggles between the flat `L × E` routing matrix and the interactive perspective **[3D MoE Expert Stack](#3d-moe-expert-stack)**. In 3D mode, an **Orbit** button (`O`) also appears for smooth 3D Auto-Orbit. |
| **2** | **Source Switcher** | Switches the primary canvas between:<br>• **MoE Experts**: Router selection & session specialization.<br>• **MoE MLP**: Active MoE block output neurons (switches to the [WebGL2 Neuron Matrix](neuron-matrix.md)).<br>• **Residual**: Post-layer residual stream activations.<br>• **Logit Lens** (`L`): Per-layer token crystallization ([Live Logit Lens](logit-lens.md)).<br>• **SAE Features** (`S`): Attached Sparse Autoencoder concepts & causal concept steering ([SAE Features](sae-features.md)). |
| **3** | **Current Token / Session Heatmap** | **Current Token**: Live Top-K active experts for the active frame, with faint router-probability haze and decaying phosphor trails from prior tokens.<br>**Session Heatmap**: Cumulative selection frequency across every token up to the currently scrubbed timeline frame, with current-token Top-K experts outlined in cyan. |
| **4** | **Colormap** | Applies one of four palettes to both 2D and 3D MoE views: `Cyan / Amber` (default), `Inferno`, `Biolum`, or `Thermal`. |
| **5** | **Gain & Trail** | **`Gain`** (`0.5`–`3.0`, default `1.35`): Adjusts contrast/brightness of active routing weights and heatmap frequencies.<br>**`Trail`** (`0.0`–`0.85`, default `0.55`): Controls the phosphor decay length of recently active experts across sequential tokens (automatically cleared when scrubbing non-sequentially). |
| **6** | **Reset** (`R`) | Resets 2D zoom/pan, 3D camera orbit, soloed layer selection, and any pinned expert or pinned SAE concept. |
| **7** | **Layer Rail** | One bar per layer aligned 1:1 with matrix rows. In `MoE Experts` mode, bar width represents **router sharpness** (`1 - 0.85 × H_l`: wider bars = sharper, more confident routing). Hover any row for exact `Entropy`, `Drift`, and `Top-1` expert; **click any row** (or press `↑`/`↓`) to solo that layer across all panels. In hybrid models, non-MoE dense layers appear dimmed with `0%` fill and a `Dense MLP` tooltip. |
| **8** | **Hover HUD & Color Scale** | Displays mouse-gesture hints at rest. Hovering any MoE cell reports exact coordinates, active rank, routing weight `w`, raw softmax probability `p`, and session hit frequency (`Session count/total (%)`). The right badge shows the active scale (`0.0 → Top-1` in Current Token mode; `0 → Hot` in Session Heatmap mode). |
| **9** | **Pinned Expert Beacon** | Clicking any expert cell `(L, E)` in the matrix (or any row in `MOE TELEMETRY`) pins that expert with a crisp **gold beacon frame**. Clicking the same expert again unpins it. |
| **10** | **Gold Token Hits in Live Output** | When an expert is pinned, every generated token in `LIVE OUTPUT` that routed through `(L, E)` is immediately highlighted in gold, and the panel hint displays the total hit count (e.g., `Highlighted: L19·E33 (31 hits)`). |
| **11** | **MoE Telemetry Tabs** | Switches the bottom-right inspector between `Hot` (most frequently routed session experts), `Layer K` (exact Top-K routing weights for the soloed layer), and `Neurons` (top firing MLP/residual neuron spikes). |
| **12** | **Pinned Banner & Clear** | Displays the pinned expert ID and hit ratio (`L19·E033 · 31/91 tok (34%)`). Click **Clear** (or press `R`) to release the pin. |
| **13** | **Synced Hits on Attention Token Rail** | Every token chip on the Attention Token Rail that activated the pinned expert also receives a gold highlight border, letting you correlate routing specialization directly with attention arcs. |

---

## Session Heatmap & Per-Layer Top-K Telemetry

Switching to **Session Heatmap** reveals how experts specialize into vertical bands and clusters across regimes (such as `<think>` reasoning, prose, math, and Python code).

![MoE Session Heatmap and Per-Layer Top-K Telemetry](images/moe-heatmap-layerk.png)

| Callout | Feature | What to Look For |
|---|---|---|
| **1** | **Session Heatmap Mode** | Colors each `(L, E)` cell by how frequently that expert was selected from token `0` up to the currently viewed timeline frame. Scrubbing backward recomputes the cumulative counts up to the exact scrubbed token. |
| **2** | **Current-Token Cyan Outlines** | Even while inspecting cumulative frequencies, the **current token's Top-K experts** are overlaid with crisp cyan cell outlines so you can see whether the active token is hitting established session specialists or branching into fresh experts. |
| **3** | **Cumulative Scale (`0 → Hot`)** | Normalized against the hottest expert count in the session (modulated by the `Gain` slider). Dormant experts that have never fired stay muted dark slate. |
| **4** | **Synced Layer Logit Lens** | Soloing layer `L19` on the Layer Rail simultaneously updates the right-hand probability panel to `LAYER L19 LOGIT LENS`, showing what the model predicts immediately after that MoE layer. |
| **5** | **Layer K Tab** | Switches `MOE TELEMETRY` to list all **Top-K routed experts** for the soloed layer (or the first MoE layer if none is soloed), ranked from highest to lowest routing weight. |
| **6** | **Entropy & Turnover Gauges** | Live horizontal gauges for the soloed layer (or network mean when no layer is soloed). See [How to Read MoE Metrics](#how-to-read-moe-metrics) below. |
| **7** | **Top-K Routing Weight Bars** | Displays each active expert's weight—formatted as a percentage (`39.4%`) for softmax-normalized routers, or as a 3-decimal scalar (`1.240`) for models using a non-unit `routed_scaling_factor`. Click any row to pin and auto-zoom (`2.5×`) straight to that expert. |

---

## 3D MoE Expert Stack

Press **`3`** or click **3D Stack** to fold each layer's 1D expert row into a 2D spatial grid on a translucent horizontal slab (`16×8` for 128 experts, `8×8` for 64, `8×4` for 32, `4×4` for 16) stacked along a dashed central residual-stream spine.

![3D MoE Expert Stack](images/moe-3d-expert-stack.png)

| Callout | Element | Behavior |
|---|---|---|
| **1** | **3D Stack Toggle (`3`)** | Switches cleanly between 2D and 3D while preserving your soloed layer, pinned expert, colormap, and Current Token / Session Heatmap mode. |
| **2** | **Popped-Out Soloed Layer Slab** | When a layer is soloed via the Layer Rail (or `↑`/`↓`), its slab slides forward along the depth axis with a bright cyan frame while non-selected slabs gently dim. In hybrid Dense+MoE models, dense layers render with dashed slate outlines and a `·D` label suffix. |
| **3** | **Gold 3D Pinned Beacon** | Any pinned expert renders with a persistent glowing gold halo ring—even if that expert is dormant on the current token or while in Session Heatmap mode. |
| **4** | **Active Top-K Nodes** | Node radius and brightness scale with routing weight (or cumulative frequency in Session Heatmap mode), with subtle bloom halos on the top 2 dominant experts per layer. |
| **5** | **3D Camera Controls** | **Drag** horizontally/vertically to orbit (`yaw`/`pitch`), **Scroll** to zoom camera distance (`1.75`–`5.5`), press **`O`** (or click **Orbit**) for smooth 3D Auto-Orbit, **Click Layer Rail** to pop out any layer slab, and **Double-click** the canvas (or press `R`) to reset the camera. |

---

## Canvas Mouse Gestures Summary

| Mode | Action | Result |
|---|---|---|
| **2D Matrix** | **Scroll Wheel** | Zoom horizontally around the cursor (`1.0×` to `12.0×`) |
| **2D Matrix** | **Click + Drag** | Pan horizontally across experts when zoomed in |
| **2D Matrix** | **Hover** | Live cell crosshair + full `(L, E)` telemetry readout in the bottom-left HUD |
| **2D Matrix** | **Click Expert Cell** | Pin/unpin `(L, E)`, sync its layer, and highlight every matching token in `LIVE OUTPUT` & the Attention Token Rail |
| **2D Matrix** | **Double-Click** | Reset 2D zoom & pan |
| **3D Stack** | **Click + Drag** | Orbit camera (`yaw` and `pitch`) |
| **3D Stack** | **Scroll Wheel** | Zoom camera closer/farther |
| **3D Stack** | **Orbit (`O`)** | Toggle smooth automatic 3D camera rotation (pauses while dragging) |
| **3D Stack** | **Double-Click** | Reset 3D camera orbit & distance |

---

## How to Read MoE Metrics

- **Normalized Router Entropy ($H_l \in [0, 1]$):** Computed as $-\sum_e p_e \log(p_e) / \log(E)$ over the router's full softmax probability distribution.
  - **Low Entropy (e.g., `0.25–0.45`):** Sharp, high-confidence specialization—the router strongly favors a small handful of domain-specific experts.
  - **High Entropy (e.g., `0.70–0.95`):** Diffuse routing—probability mass is spread across many experts (common on ambiguous transition tokens or punctuation).
- **Jaccard Expert Turnover ($\Delta \in [0\%, 100\%]$):** Measures $1 - |S_t \cap S_{t-1}| / |S_t \cup S_{t-1}|$ between the active Top-K expert set on the current token $S_t$ and the previous token $S_{t-1}$.
  - **Low Turnover (`20%–50%`):** Stable regime—consecutive tokens reuse the same specialist experts (e.g., inside a code block or reasoning chain).
  - **High Turnover (`80%–100%`):** Regime transition—the router abruptly swaps experts (e.g., exiting `</think>` into prose, or switching from prose into Python syntax).
- **Hybrid Dense + MoE Models:** Models that mix dense MLP layers and MoE layers (such as DeepSeek-style stacks with early dense layers) automatically mark dense rows as shaded horizontal bands in 2D, dashed `·D` slabs in 3D, and `Dense MLP (no MoE routing)` in the Layer Rail and `Layer K` tab.

---

**Previous:** [← Observatory Overview](README.md) · **Next:** [WebGL2 Neuron Activation Matrix →](neuron-matrix.md)
