# WebGL2 Neuron Activation Matrix

> **Applies to:** All **Dense** models (`--demo`, `--tiny-test`, `Qwen3`, `Qwen2.5`, `Llama`, `Gemma`, `Mistral`, `Phi`, `GPT-2`) as the default view, and **MoE** models when switching the source to `MoE MLP` or `Residual`.

Neural Scope streams every layer's full neuron activation matrix (`[n_layers × n_neurons]`, e.g. `36L × 9,728N = 350,208` neurons per token) over a zero-copy binary WebSocket directly into a WebGL2 `R8` GPU texture (`128 = 0.0` signed). A custom GLSL shader performs **signed peak-preserving supersampling** (up to 14 taps per screen pixel) so sparse outlier neurons never average away when zoomed out.

---

## 2D Neuron Matrix Controls

![WebGL2 Neuron Activation Matrix Dense Controls](images/neuron-matrix-2d-controls.png)

### Control Reference (Callouts 1–11)

| Callout | Control | Function & Details |
|---|---|---|
| **1** | **2D Matrix / 3D Stack** (`3`) | Switches between the flat `Layers × Neurons` waterfall matrix and the perspective **[3D Stacked Layer Slabs](#3d-stacked-layer-slabs)**. |
| **2** | **Activation Source** | Selects which tensor hook feeds the WebGL2 matrix:<br>• **MLP SwiGLU** *(Dense)* / **MoE MLP** *(MoE)*: Exact post-SwiGLU activations (`SiLU(gate(x)) * up(x)`) captured via a pre-hook on `mlp.down_proj`, or active MoE block outputs on MoE models.<br>• **Residual**: Post-decoder-layer hidden state along the residual stream (`[n_layers × hidden_size]`).<br>• **Logit Lens** (`L`): Switches to the [Live Logit Lens](logit-lens.md) observatory.<br>• **SAE Features** (`S`): Switches to the [SAE Features & Concept Steering](sae-features.md) observatory.<br>*Note:* Changing `MLP` ↔ `Residual` updates future streamed frames; while paused or inspecting an older scrubbed frame, the newly requested source shows a subtle pending cue (`next: RESIDUAL`) in the panel subtitle until the next token arrives. |
| **3** | **Normalization (`Delta Z` / `Raw`)** | Switches GPU-side normalization between per-neuron running EMA **Delta Z-score** (`Delta Z`, default) and signed compressed **Raw** magnitude. See [Delta Z vs. Raw Normalization](#delta-z-vs-raw-normalization) below. |
| **4** | **Colormap** | Four GLSL colormaps:<br>• `Cyan / Amber` *(default)*: Diverging cyan (`−`) → obsidian (`0`) → amber-gold (`+`).<br>• `Inferno`: Magnitude-only indigo → magenta → molten orange → white.<br>• `Biolum`: Diverging violet (`−`) → abyss (`0`) → electric mint (`+`).<br>• `Thermal`: Diverging cobalt blue (`−`) → slate (`0`) → crimson-white (`+`). |
| **5** | **Gain · Gate · Trail Sliders** | **`Gain`** (`0.50`–`3.00`, default `1.35`): Linear contrast multiplier applied after gating.<br>**`Gate`** (`0.00`–`0.60`, default `0.06`): Noise floor cutoff (`max(0, |val| - gate) / (1 - gate)`) that suppresses low-amplitude background chatter to isolate top-firing neurons.<br>**`Trail`** (`0.00`–`0.85`, default `0.55`): Oscilloscope phosphor decay blending the previous frame (`texPrev`). Automatically suppresses trails when a neuron actively flips sign on the new token, and clears trails during timeline scrubbing or source/norm changes. |
| **6** | **Reset** (`R`) | Resets zoom (`1.0×`), horizontal pan, 3D orbit angle, soloed layer, any pinned expert or SAE concept, and any jumped-to neuron beacon. |
| **7** | **L2 Energy Layer Rail** | Displays one bar per layer proportional to that layer's activation L2 norm (normalized to the hottest layer in the current frame). Hover any row to inspect exact `L2`, `peak`, and `active %`; **click any row** (or press `↑`/`↓`) to solo that layer. |
| **8** | **Soloed Layer Band** | Clicking a layer row in the matrix or Layer Rail highlights that row with a bright cyan border while gently dimming (`72%`) non-selected layers, and syncs Attention Arcs and Logit Lens to that exact layer. |
| **9** | **Zoom & Hover HUD** | Displays the current zoom level (`1.0×`–`64.0×`) and mouse controls at rest. Hovering anywhere on the 2D matrix reports the exact `L## · Neuron #N · val ±0.xxx · zoom×`. |
| **10** | **Top Firing Neurons** | Lists the top 10 highest-magnitude neurons for the current frame (`±Zσ` in `Delta Z` mode, or raw value in `Raw` mode). **Click any row** to automatically switch to the captured neuron source, solo that layer, zoom to `10×`, pan directly to the neuron, and place a glowing **yellow target beacon** around it. *(On MoE models, access this list via the `Neurons` tab inside `MOE TELEMETRY`.)* |
| **11** | **Signed Color Legend** | Shows the polarity mapping of the active colormap (`−` suppressed / negative deviation on the left, `0` obsidian center, `+` excited / positive spike on the right). |

---

## Delta Z vs. Raw Normalization

Transformer hidden states and SwiGLU MLP layers contain a small set of **massive static outlier channels** that fire at extreme magnitudes on nearly every token. Viewing raw activations directly often causes those constant vertical stripes to dominate the entire dynamic range.

![Raw Mode vs Delta Z-Score Normalization Concept](images/concept-delta-z.jpg)

- **`Delta Z` (Default):** Maintains an exponential moving average (EMA) mean and standard deviation per neuron directly on the GPU, computing $z = (x - \mu_{\text{EMA}}) / \sigma_{\text{EMA}}$ before packing to `uint8`. Static outlier columns collapse to `0` (dark obsidian), revealing crisp, token-specific positive (`+σ`, amber) and negative (`−σ`, cyan) activation clusters.
- **`Raw`:** Compresses the raw signed magnitude without subtracting the per-neuron baseline. Switch to `Raw` whenever you specifically want to inspect persistent massive activation columns, layer-norm scale shifts, or baseline magnitude distribution across depth.

---

## 3D Stacked Layer Slabs

Press **`3`** or click **3D Stack** to fold each layer's 1D neuron vector into a 2D translucent glass slab (`128` columns wide × `ceil(n_neurons / 128)` rows deep—for example, `128 × 76` for `Qwen3-4B`'s 9,728 MLP neurons) stacked vertically from `L00` (top) to `L{N-1}` (bottom).

![WebGL2 3D Neuron Layer Stack](images/neuron-matrix-3d-stack.png)

| Callout | Feature | Behavior |
|---|---|---|
| **1** | **3D Stack Mode (`3`)** | Renders all layers simultaneously using WebGL2 instanced drawing (`drawArraysInstanced`) with alpha blending proportional to neuron activation magnitude. |
| **2** | **2D-Folded Neuron Slabs** | Converts wide 1D neuron strips into readable spatial heatmaps per layer so you can spot vertical columns of correlated activity propagating through depth. |
| **3** | **Popped-Out Selected Layer** | Soloing any layer slides its slab forward along the Z-axis with a crisp cyan glass border while reducing non-selected slab opacity (`45%`) so you can look straight through the stack. |
| **4** | **3D Camera Gestures** | **Drag** to orbit (`yaw` + `pitch`), **Scroll** to adjust tilt (`pitch`), press **`O`** (or click **Orbit**) to toggle smooth 3D auto-orbit, and **Double-click** (or press `R`) to restore the default camera angle. |

---

## Cortical / Topographic Neuron Sorting (`Index` · `Weights` · `Co-Act`)

Transformer MLP neurons and residual channels are permutation-symmetric, so canonical index order scatters co-firing features across the grid. Use the **`Index` / `Weights` / `Co-Act`** toggle in the toolbar to spatially organize neurons without modifying a single activation value:

- **`Index`** *(default)*: Canonical index order `0..N-1`.
- **`Weights`**: Deterministic **Weight-Geometry Cortical Map** computed from the model's `down_proj` + `up_proj` columns (for dense MLPs, orthogonally Procrustes-aligned across depth so vertical columns stay aligned across layers) or vocabulary embedding geometry (shared vertically across all layers for `Residual` and `MoE MLP`). Folds cleanly onto `128 × rows` 3D glass slabs where rows sweep PC1 and columns sweep PC2.
- **`Co-Act`**: **Live Co-Activation Cortical Map** clustered directly from the tokens streamed in the current session (click **`Co-Act`** again anytime after more tokens stream to refresh).

Hover telemetry, `TOP FIRING NEURONS` click-to-locate beacons, and the Steering Brush always translate back to authentic canonical neuron indices (`L## · Neuron #orig [Map #slot]`).

---

## Interactive Steering Brush (`B`)

Click **`Brush`** (or press **`B`**) in Neuron Matrix mode to open the docked **Steer Brush** bar and paint live causal interventions directly onto MLP or Residual neurons:

- **`+ Excite`** *(amber)*: Additive positive boost (`+strength × σ`) scaled by each neuron's natural EMA standard deviation.
- **`− Suppress`** *(cyan)*: Additive negative suppression (`−strength × σ`).
- **`0 Ablate`** *(magenta)*: Exact zero-clamping knock-out (`activation = 0.0`).
- **`Erase`**: Removes steering entries under the brush cursor.
- **`Size` & `Power` Sliders:** **`Size`** (`1`–`24`, default `4`) sets the zoom-adaptive brush radius for anything from broad regional sweeps to single-neuron precision at high zoom; **`Power`** (`0.5σ`–`8.0σ`, step `0.5`, default `3.0σ`) sets excitation/suppression amplitude (dimmed in `0 Ablate` / `Erase`).
- **2D & 3D Painting:** Drag across the **2D Matrix** (hold `Shift` to pan) or solo a layer on the Layer Rail in **3D Stack** and paint directly onto that layer's translucent 2D cortical slab via exact analytic ray-plane projection.
- **Honest Baselines & Active Indicators:** On real PyTorch models, hooks freeze EMA baseline updates on steered neurons so `Delta Z` displays interventions cleanly without self-inflation. The toolbar button updates to **`Brush · {N}`**, and a clickable **`Steered: {N}N`** pill remains visible in the panel header (clicking it jumps back to the steered neuron source and opens the brush bar) until you click **`Clear All`**.
- **Concept-Level Steering:** To steer human-interpretable concepts rather than individual neurons, see [SAE Features & Concept Steering](sae-features.md).

---

## Canvas Mouse Gestures Summary

| Mode | Action | Result |
|---|---|---|
| **2D Matrix** | **Scroll Wheel** | Cursor-anchored horizontal zoom from `1.0×` up to `64.0×` (individual neuron resolution) |
| **2D Matrix** | **Click + Drag** | Pan horizontally across neurons when zoomed in (`zoom > 1.0×`), or paint steering strokes when **Brush (`B`)** is enabled (hold `Shift` to pan) |
| **2D Matrix** | **Hover** | Live `(layer, canonical neuron, optional cortical map slot, signed value, zoom)` telemetry in bottom-left HUD |
| **2D Matrix** | **Click Layer Row** | Solo / unsolo that layer (synced with Layer Rail, Attention Arcs, and Logit Lens) |
| **2D Matrix** | **Double-Click** | Reset zoom, pan, and yellow neuron beacon |
| **3D Stack** | **Click + Drag** | Orbit 3D stack (`yaw` and `pitch`), or paint directly onto the soloed layer slab when **Brush (`B`)** is active (hold `Shift` to orbit) |
| **3D Stack** | **Scroll Wheel** | Tilt camera pitch (`-1.1` to `+1.1` rad) |
| **3D Stack** | **Double-Click** | Reset 3D camera orbit |

---

**Previous:** [← MoE Expert Routing](moe-routing.md) · **Next:** [Live Logit Lens →](logit-lens.md)
