# Right Inspector Column & Practical Workflows

The right-hand inspector column ties together generated text, next-token probability decoding, and top neuron/expert telemetry—automatically adapting between **MoE Mode** and **Dense Mode** while staying synchronized with every click in the primary observatory.

---

## Right Inspector Column: MoE vs. Dense Side-by-Side

![Right Inspector Column MoE vs Dense Comparison](images/inspector-column-annotated.png)

### Panel-by-Panel Control Reference (Callouts 1–9)

| Callout | Panel / Control | Function & Behavior |
|---|---|---|
| **1 & 6** | **LIVE OUTPUT** | Streams generated tokens as clickable spans (`Click any token to inspect`).<br>• **Active token**: Highlighted with a cyan pill.<br>• **`<think>...</think>` blocks**: Automatically styled in italic violet so reasoning traces stand apart from final answers.<br>• **Click any token**: Disengages `LIVE` follow mode and scrubs the entire observatory (neurons, MoE routing, cumulative heatmap, Logit Lens, and attention arcs) to that exact token.<br>• **Pinned expert hits** *(MoE)*: Every token routed through your pinned expert glows with a gold highlight border, and the header hint displays the hit count (e.g., `Highlighted: L19·E33 (31 hits)`). |
| **2** | **Layer Logit Lens Toggle Pill** | Located in the `NEXT-TOKEN PROBS` header:<br>• When **no layer is soloed**, displays `★ Lock L##` (crystallization layer)—clicking it opens the full [Live Logit Lens](logit-lens.md) panel.<br>• When **a layer is soloed** (e.g., `L19`), the panel switches to `LAYER L19 LOGIT LENS` showing that intermediate layer's Top-5 predictions and `Rank #N`. Click **`L19 · Show Final`** to toggle back and forth between intermediate-layer and final-layer probabilities without un-soloing the layer. |
| **3** | **Ambient Logit Lens Sparkline** | Compact `p(target)` depth curve (`L0 → L_last`) always visible at the bottom of `NEXT-TOKEN PROBS`, showing the `★ Lock` dashed tick and a cyan dot on any soloed layer.<br>• **Single-click** along the horizontal axis to solo that layer.<br>• **Double-click** to switch the Primary Observatory straight to [Live Logit Lens](logit-lens.md). |
| **4** | **Entropy & Turnover Gauges** *(MoE only)* | Live bar gauges inside `MOE TELEMETRY` tracking normalized router **Entropy** (`0.00`–`1.00`) and Jaccard **Turnover** (`0%`–`100%`). Reflects the soloed layer when a layer is selected (e.g., `0.61 (L19)`), or the network mean otherwise. Displays `Dense (L##)` on non-MoE layers of hybrid models. |
| **5** | **Pinned Expert Bar & MoE Tabs** *(MoE only)* | Three inspector tabs:<br>• **`Hot`**: Top 12 most frequently selected `(L, E)` experts across the session (`count× (pct%)`).<br>• **`Layer K`**: Exact Top-K active experts and routing weights for the soloed layer.<br>• **`Neurons`**: Top 10 firing MLP/Residual neurons (same click-to-locate behavior as Dense mode).<br>Clicking any expert row pins `(L, E)`, shows the **Pinned Expert Banner** (`L19·E033 · 31/91 tok (34%)` + **Clear** button), solos layer `L`, zooms to `2.5×` on 2D MoE, and highlights all matching tokens across `LIVE OUTPUT` and `ATTENTION ARCS`. |
| **7** | **Top-5 Probability Bars & `SMP` / `MAX` Badges** | Lists the top 5 predicted tokens with probability bars and smart tags:<br>• **`SMP`** (emerald/green): The token actually sampled on this step (green when it also matches the final argmax; amber when temperature/top-p sampled a non-argmax runner-up).<br>• **`MAX`**: Marks the final argmax token whenever sampling selected a different token.<br>• **Outside-Top-5 Row (`#rank`)**: If sampling picked a token ranked below `#5`, Neural Scope appends a sixth row tagged with its raw rank (e.g., `#8`) so you never lose sight of what was sampled. Hover any sampled row for raw vs. post-sampling probability details. |
| **8** | **TOP FIRING NEURONS** *(Dense mode)* | Lists the top 10 highest-magnitude neuron activations for the active frame (`+12.24σ` amber for positive spikes, `-8.67σ` cyan for negative suppression in `Delta Z` mode; raw values in `Raw` mode). **Click any row** to automatically switch to the captured neuron source, solo that layer, zoom to `10×` centered on that exact neuron, and illuminate a **yellow target beacon** on the WebGL2 canvas. |
| **9** | **Active Modules Status Bar** | Compact footer badges confirming which telemetry hooks are active (`MLP + Residual`, `MoE Routing`, `Attention Arcs`, `Logit Lens`) alongside the planned `SAE · Next` Sparse Autoencoder feature overlay slot. |

---

## Cross-Panel Synchronization Map

Every interactive panel in Neural Scope is wired to a shared inspection state:

| When You Click / Press... | Primary Observatory | Layer Rail | Attention Arcs | Live Output | Next-Token Probs | Bottom-Right Inspector |
|---|---|---|---|---|---|---|
| **Any Layer** *(Layer Rail, 2D Matrix, Cascade, Attention Layer dropdown, Sparkline, or `↑`/`↓`)* | Solos & highlights layer band (or pops out 3D slab) | Highlights selected row | Syncs `Layer` dropdown & recomputes arcs + head strip | — | Switches to `LAYER L## LOGIT LENS` (toggleable) + moves sparkline crosshair | Updates MoE Entropy/Turnover & `Layer K` tab to that layer |
| **Any MoE Expert `(L, E)`** *(2D matrix cell or `Hot` / `Layer K` row)* | Places gold beacon & solos layer `L` (+ zooms `2.5×` from list) | Selects layer `L` | Gold-highlights every token chip routed through `(L, E)` + syncs layer `L` | Gold-highlights every matching generated token | Syncs to layer `L` | Shows Pinned Expert Banner + highlights row |
| **Any Token** *(Timeline Scrubber, `LIVE OUTPUT` span, Attention Token Rail, `Token × Layer` cell, or `←`/`→`)* | Renders that exact frame (and recomputes MoE cumulative heatmap up to that step) | Updates bars for that frame | Updates arcs, active beacon, and token weight badges | Highlights active token span | Updates Top-5 probs & ambient sparkline | Updates Top Firing Neurons or MoE Telemetry for that frame |
| **Any Top Firing Neuron** *(`TOP FIRING NEURONS` or MoE `Neurons` tab)* | Switches to neuron source, zooms `10×`, pans to neuron, shows yellow beacon | Selects layer `L` | Syncs layer `L` | — | Syncs to layer `L` | — |
| **Reset (`R`)** | Resets zoom/pan/3D orbit & beacons | Un-solos layer | Resets `Layer` to `All (Mean)` & clears expert token highlights | Clears expert token highlights | Returns to Final `NEXT-TOKEN PROBS` | Clears Pinned Expert Banner |

---

## 5 Practical Interpretability Workflows

### 1. Discover MoE Expert Specialization Across `<think>` vs. Code
1. Launch with `--demo-moe` (or a real MoE model like `Qwen/Qwen3-30B-A3B --load-in-4bit`) and click the **`Think + Code`** preset.
2. Once ~60+ tokens have streamed, switch to **`Session Heatmap`** in the Primary Observatory to spot hot vertical bands of specialized experts.
3. Open the **`Hot`** tab in `MOE TELEMETRY` and click top experts one by one—watch `LIVE OUTPUT` light up in gold to reveal whether an expert fires exclusively inside `<think>` reasoning prose, exclusively inside Python syntax, or across punctuation/delimiters.
4. Press **`3`** to inspect how those active experts cluster spatially across the 3D slab stack, and watch **`Turnover`** spike at the exact `</think>` → prose → ```` ```python ```` regime boundaries.

### 2. Hunt Induction & Long-Range Retrieval Heads
1. Pause generation (`Space`) on a token that copies or references an earlier identifier (e.g., an argument name inside a function body).
2. In **Attention Arcs**, ensure **`Hide BOS / Start Sink`** is checked and switch **`Head`** to **`Max`**.
3. Step down through mid-network layers (`L12`–`L26`) with `↓` until bright amber long-range arcs snap onto the earlier occurrence of that identifier.
4. Look at the **Head Sharpness Strip**—click the tallest glowing bar to solo that exact head (`H##`), then scrub with `←` / `→` to verify its consistent induction behavior across tokens.

### 3. Pinpoint Where a Prediction Crystallizes (and What Competed)
1. Press **`L`** to open **Live Logit Lens** in **`Layer Cascade`** mode.
2. Scroll-zoom vertically around the dashed emerald **`★ L## LOCK`** line to read the exact competing `#1`–`#4` candidates immediately above the lock layer.
3. Click the layer *just before* lock and the layer *at* lock: check **Attention Arcs** and **MoE `Layer K`** on those two layers to see whether an attention head or a specific routed expert pushed the target token from `#2` to `#1`.
4. Switch to **`Token × Layer`** (`Prob + Lock`) to compare crystallization depth across the entire sequence—tokens with a deep emerald dip took substantially more late-layer computation.

### 4. Separate Dynamic Token Spikes from Static Massive Outliers
1. In Dense mode (or `MoE MLP` / `Residual`), keep **`Delta Z`** selected and raise **`Gate`** to `~0.15`–`0.25` to strip background chatter.
2. Click the top entry in **`TOP FIRING NEURONS`**—Neural Scope zooms to `10×` and places a yellow beacon on that exact neuron. Scrub `←` / `→` to see which tokens trigger that neuron.
3. Now switch **`Delta Z` → `Raw`** (while streaming or stepping 1 token with **`Step`**) to expose persistent vertical outlier columns that remain illuminated across almost every token regardless of context.

### 5. Forensics on a Surprising Sampled Token
1. Click the surprising token in **`LIVE OUTPUT`** to scrub the entire observatory directly to its generation step.
2. Check **`NEXT-TOKEN PROBS`**: if you see an amber **`SMP`** badge (or an appended `#rank` row below Top 5) alongside a separate **`MAX`** badge, the surprise came from stochastic temperature/top-p sampling rather than the model's top prediction.
3. If the surprising token *was* `MAX`, press **`L`** (`Layer Cascade`) and inspect where `p(target)` jumped—then solo that layer to inspect its attention arcs and active experts/neurons.

---

**Previous:** [← Live Attention Arcs](attention-arcs.md) · **Back to:** [Observatory Overview ↑](README.md)
