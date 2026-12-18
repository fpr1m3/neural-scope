# Live Logit Lens

> **Applies to:** Both **MoE** and **Dense** models. Toggle anytime with the **`Logit Lens`** source button or by pressing **`L`**.

The **Live Logit Lens** probes every intermediate transformer layer in real time by projecting each layer's captured residual stream $x_\ell$ through the model's final normalization layer (`model.norm` / `transformer.ln_f`) and output unembedding head (`lm_head`, respecting architecture-specific adjustments like Granite `logits_scaling` and Gemma `final_logit_softcapping`). This lets you watch the model's next-token prediction form, compete, and lock in layer by layer.

---

## How Logit Lens Works

Instead of waiting for the final layer to decode vocabulary logits, Neural Scope side-taps every layer's residual stream in chunked GPU passes (`chunk_size=16`) and computes per-layer Top-5 token probabilities, target token rank, normalized vocabulary entropy $H$, KL divergence to the final layer's distribution, and the exact **Crystallization Layer (`★ Lock`)** where the final argmax token first becomes `#1` and holds the lead through the final layer.

![Logit Lens Early Unembedding Concept](images/concept-logit-lens.jpg)

---

## Layer Cascade View & Synced Probability Inspector

**Layer Cascade** inspects the currently selected token across every layer (`L00` top to `L{N-1}` bottom), pairing a Top-4 candidate waterfall on the left with synchronized probability, entropy, and KL depth curves on the right.

![Live Logit Lens Layer Cascade Controls](images/logit-lens-cascade.png)

### Control & Readout Reference (Callouts 1–9)

| Callout | Element | Function & Details |
|---|---|---|
| **1** | **Logit Lens Source (`L`)** | Activates Live Logit Lens in the Primary Observatory. Pressing `L` again returns to your previously active non-lens view (`MoE Experts`, `MLP SwiGLU`, or `Residual`). Note that non-lens controls (`2D/3D`, `Orbit`, Cortical `Index/Weights/Co-Act`, `Delta Z/Raw`, `Colormap`, `Gain`, `Gate`, `Trail`, `Brush`, and `Active Concepts/Concept Timeline`) automatically hide to give Logit Lens maximum vertical space. |
| **2** | **Layer Cascade / Token × Layer** | Switches between the single-token **Layer Cascade** depth view and the multi-token **[Token × Layer Matrix](#token--layer-matrix-nostalgebraist-view)**. |
| **3** | **p(target) Layer Rail** | In Logit Lens mode, the Layer Rail switches to emerald bars scaled to $p_\ell(\text{target})^{0.65}$ and marks the crystallization layer with a subtle indicator. When you scroll-zoom vertically into the Layer Cascade (`1.0×`–`6.0×`), the Layer Rail **zooms and pans in lockstep** so row numbers stay aligned 1:1 with cascade rows—even on 48-layer models. Click any layer to solo it. |
| **4** | **Top-1..#4 Candidate Tracks & Target Rank** | Displays the top 4 decoded tokens (`TOP-1 PRED`, `#2`, `#3`, `#4`) at each layer with bottom probability fill strips:<br>• **Emerald / Gold cells**: Match the final layer's target token (`target_id`).<br>• **Slate / Blue cells**: Competing intermediate hypotheses.<br>• **`RANK` column**: Color-coded rank of the final target token at that layer—emerald `#1`, amber `#2`–`#5`, cyan `#6`–`#25`, muted slate `> #25` (`>999` if outside top 999).<br>*Dense-model loupe:* When rows are compact (`< 10.5px` tall on 48L models), hovering any layer pops up a floating **loupe banner** displaying `L##  #1 tok % · #2 tok % · #3 tok % · #4 tok %`. |
| **5** | **Crystallization Lock Line (`★ L## LOCK`)** | Dashed emerald horizontal line spanning both panels at the exact layer where the final argmax token locks into Rank `#1` (with a glowing dot on the `p(target)` curve and a `★ L## LOCK` badge). |
| **6** | **Synchronized Depth Curves** | Three aligned curves plotted from `0%` (left) to `100%` (right) across network depth:<br>• **Solid Emerald (`● p(target)`)**: Probability assigned to the final target token at each layer.<br>• **Solid Violet (`● Entropy`)**: Normalized distribution entropy $H_\ell \in [0, 1]$ (high = uncertain/diffuse; low = sharp/confident).<br>• **Dashed Amber (`┄ KL`)**: KL divergence $D_{\text{KL}}(P_{\text{final}} \parallel P_\ell)$ normalized by peak KL—tracks how close layer $\ell$'s full vocabulary distribution has converged to the final layer. |
| **7** | **Layer / Final Toggle Pill & Rank** | When a layer is soloed (e.g., `L24`), `NEXT-TOKEN PROBS` automatically switches to `LAYER L24 LOGIT LENS` showing that layer's Top-5 predictions and `Rank #N`. Click **`L24 · Show Final`** to toggle back to final-layer probabilities without un-soloing the layer; when no layer is soloed, clicking the **`★ Lock L##`** pill opens the full Logit Lens panel. |
| **8** | **Synced Layer Top-5 Probs** | Shows the top 5 tokens decoded at the soloed layer with **`SMP`** (actually sampled token) and **`MAX`** (final argmax token, when sampling chose a different token) tags. |
| **9** | **Ambient Logit Lens Sparkline** | Always visible in `NEXT-TOKEN PROBS` even when viewing MoE Experts or Neurons. Plots `p(target)` across `L0 → L_last` with a dashed vertical tick at `★ Lock` and a solid cyan crosshair at the soloed layer.<br>• **Single-click** anywhere along the sparkline to solo that exact layer.<br>• **Double-click** the sparkline to jump straight into the full Logit Lens panel. |

---

## Token × Layer Matrix (Nostalgebraist View)

Click **Token × Layer** to display the classic multi-token Logit Lens grid across the session timeline—columns are generated tokens (left to right, anchored to the latest token by default) and rows are transformer layers (`L00` top to `L{N-1}` bottom).

![Live Logit Lens Token x Layer Matrix](images/logit-lens-grid.png)

### Control & Visual Reference (Callouts 1–6)

| Callout | Control / Element | Function & Details |
|---|---|---|
| **1** | **Token × Layer Toggle** | Switches the Logit Lens canvas into the scrollable `Tokens × Layers` heatmap matrix. |
| **2** | **Grid Shading Metric** | Appears only in `Token × Layer` mode. Choose how every `(token, layer)` cell is colored:<br>• **`Prob + Lock`** *(default)*: Emerald-to-gold where Top-1 matches the final target token; slate-to-blue where a competing hypothesis leads (`Guess → Lock`).<br>• **`Entropy H`**: Bright emerald-cyan for sharp/low-entropy distributions; deep indigo-violet for diffuse/high-entropy layers (`Sharp → Diffuse`).<br>• **`KL → Final`**: Emerald-cyan near zero KL (converged to final layer); warm amber-orange for high KL (`0 KL → High`). |
| **3** | **Active Token Column** | Bright cyan vertical outline highlighting the currently scrubbed frame in the timeline. |
| **4** | **Soloed Layer Band** | Bright cyan horizontal frame spanning all visible tokens when a layer is soloed (e.g., `L24`). |
| **5** | **Crystallization Frontier** | Crisp emerald horizontal tick inside every token column marking that token's exact `crystallize_layer`. Scanning this jagged frontier left-to-right instantly shows which tokens were easy syntactic continuations (locking early around `L18`–`L22`) vs. hard semantic or code decisions (locking late around `L32`–`L38`). |
| **6** | **Input & `→` Next Token Axis** | Two-line x-axis labels under every column:<br>• **Top row**: The causal input token fed into the transformer at that step.<br>• **Bottom row (`→`)**: The predicted/sampled next token. When temperature/top-p sampling picks a token different from the final argmax, an **amber bottom indicator bar** and amber text highlight that divergence. |

---

## Canvas Mouse Gestures Summary

| Mode | Action | Result |
|---|---|---|
| **Layer Cascade** | **Scroll Wheel** | Cursor-anchored vertical zoom across layers (`1.0×`–`6.0×`), synced 1:1 with the Layer Rail |
| **Layer Cascade** | **Click + Drag** | Pan vertically through layers when zoomed in |
| **Layer Cascade** | **Hover** | Live HUD readout (`In`, `L##`, `Top-1`, `Target` / `Argmax` + `Sampled`, `Rank`, `H`, `KL`) + compact loupe on dense stacks |
| **Layer Cascade** | **Click Layer Row** | Solo / unsolo that layer (syncs Attention Arcs, Layer Rail, and `NEXT-TOKEN PROBS`) |
| **Layer Cascade** | **Double-Click** | Reset vertical zoom & pan |
| **Token × Layer** | **Scroll Wheel** | Zoom horizontally to fit fewer/more token columns (`0.5×`–`4.0×`); wider cells reveal inline Top-1 token text inside each cell |
| **Token × Layer** | **Click + Drag** | Pan horizontally across the 256-frame session history |
| **Token × Layer** | **Click Any Cell** | Simultaneously **scrub the timeline** to that token column AND **solo that layer row** across the entire observatory |
| **Token × Layer** | **Double-Click** | Reset horizontal zoom & snap back to rightmost tokens |

---

## Interpreting Logit Lens Patterns

- **Early Lock (`L12`–`L22`):** Common on boilerplate syntax, closing punctuation, fixed phrases, and copied identifiers—earlier attention/induction heads have already resolved the answer.
- **Late Lock (`L32`–`L46`):** Signals active semantic competition, arithmetic, or multi-hop reasoning where later MLP/MoE blocks overturn an earlier competing hypothesis.
- **High Entropy + Falling KL:** The model's hidden representation has converged to the final layer's shape, and the final distribution itself is genuinely uncertain (multiple valid continuations).
- **Sampled vs. Argmax Divergence:** When `temperature > 0` samples a runner-up token (marked with `SMP` in `NEXT-TOKEN PROBS` and an amber marker on the `Token × Layer` axis), the hover HUD explicitly distinguishes `Argmax "..."` from `Sampled "..."` so you never confuse sampling stochasticity with model uncertainty.

---

**Previous:** [← WebGL2 Neuron Activation Matrix](neuron-matrix.md) · **Next:** [SAE Features & Concept Steering →](sae-features.md)
