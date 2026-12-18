# Live Attention Arcs

> **Applies to:** Both **MoE** and **Dense** models. Always visible in the lower-left panel and synchronized with the active token, soloed layer, and any pinned MoE expert or SAE concept.

Neural Scope captures exact eager multi-head attention weights (`[n_layers, n_heads, seq_len]`) for the active query token on every generation step and renders luminous quadratic Bézier arcs pointing back to every attended prior token in the sequence.

---

## Attention Arcs Controls & Anatomy

![Live Attention Arcs Controls, Head Sharpness Strip, and Token Rail](images/attention-arcs-controls.png)

### Control Reference (Callouts 1–9)

| Callout | Control / Element | Function & Details |
|---|---|---|
| **1** | **Layer Selector (Synced)** | Choose `All (Mean)` (average across all layers) or any individual layer `L00`–`L{N-1}`. **Bidirectionally synced** with the Primary Observatory Layer Rail, `↑`/`↓` keyboard shortcuts, and `NEXT-TOKEN PROBS` Logit Lens soloing. |
| **2** | **Head Mode Selector** | Controls how attention heads are aggregated for the selected layer(s):<br>• **`Mean`** *(default)*: Arithmetic average across all query heads.<br>• **`Max`**: Per-source maximum weight across all heads—ideal for instantly surfacing strong induction, copying, and long-range retrieval arcs that would otherwise be diluted by averaging.<br>• **`H00`–`H{H-1}`**: Solos a single individual attention head. |
| **3** | **Interactive Head Sharpness Strip** | Displays one mini vertical bar per attention head (`H0` left to `H{H-1}` right). Each bar's height reflects that head's **peak attention sharpness** on the current token (excluding Token 0 when sink masking is active). **Tall, glowing bars instantly flag active induction, copy, or syntax heads.**<br>• **Click any bar** to solo that head.<br>• **Click the active bar again** to return to `Mean`. |
| **4** | **Hide BOS / Start Sink Toggle** | Masks Token 0 from arc rendering **without renormalizing** the remaining token weights (so displayed percentages stay strictly truthful and quantization noise is never inflated). The label automatically adapts to the loaded tokenizer and prompt:<br>• **`Hide BOS Sink`** (auto-checked): Token 0 is an explicit `<bos>` token.<br>• **`Hide Start Sink`** (auto-checked): Token 0 is a special start/chat prefix token.<br>• **`Hide Token 0`** (auto-unchecked): Token 0 is an ordinary content word—you can still check it manually to hide Token 0.<br>*(Once you toggle this checkbox manually, your preference is preserved across subsequent generations.)* |
| **5** | **Min W Cutoff Slider** | Minimum attention weight required to draw an arc (`0.010` to `0.250`, default `0.025` = `2.5%`). Raise `Min W` to declutter dense `Max` views and keep only the dominant beams; lower it to inspect subtle distributed context retrieval. |
| **6** | **Scope & Hidden Sink `%` Readout** | Summarizes the active slice (e.g., `Layer L24 · Max Heads · Start sink hidden (39.6%)`), explicitly reporting how much attention probability mass is currently absorbed by the masked Token 0 sink. |
| **7** | **Span-Coded Bézier Arcs** | Line thickness, glow bloom, and opacity scale with attention weight; weaker arcs draw underneath stronger beams. **Arc color encodes token span distance:**<br>• **Electric Cyan**: Short-range / local syntax & adjacent-token binding (`< 35%` of span scale).<br>• **Luminous Violet**: Mid-range clause & structural links (`35%`–`70%`).<br>• **Warm Amber-Gold**: Long-range retrieval, induction, & prompt recall (`> 70%`).<br>• **Circular Loop**: Self-attention on the active token draws a compact glowing loop right above the query token. |
| **8** | **Active Query Token** | The currently inspected token glows with a cyan border and target beacon dot. All arcs originate from earlier tokens (or self) and converge onto this active token. Future tokens (when scrubbing backward in time) appear dimmed to the right. |
| **9** | **Interactive Token Rail** | Horizontally scrollable strip of prompt tokens and generated tokens (`·` marks a leading space; `↵` marks a newline). The **top 4 attended tokens** above `Min W` display inline percentage badges (e.g., `29%`).<br>• **Hover any token chip** to dim all other arcs, isolate the hovered token's arc, and display a crisp boxed exact weight callout (e.g., `14.2%`).<br>• **Click any generated token chip** to immediately scrub the entire observatory to that token's frame.<br>• **Gold outline** *(Dense & MoE)*: Highlights every token matching your currently pinned MoE expert *or* pinned [SAE concept](sae-features.md). |

---

## Why Hide BOS / Start Sink Matters

Autoregressive LLMs routinely dump **20%–80%+** of softmax attention mass onto Token 0 (`<|bos|>` or the initial chat-template token) as an "attention sink" whenever a head has nothing specific to attend to. If drawn unmasked, that single massive arc visually overwhelms genuine semantic relationships.

![BOS Attention Sink Masking Concept](images/concept-bos-sink.jpg)

Neural Scope masks Token 0 cleanly while **preserving exact raw weights** on all remaining tokens (never renormalizing them to sum to 100%). That way:
1. A true `14%` syntactic arc stays honestly labeled `14%`, not inflated to `45%`.
2. Pure-sink heads (where 98% of weight sits on Token 0 and remaining tokens have tiny `0.1%` noise) stay cleanly empty instead of blowing up background noise into fake arcs.
3. The **Head Sharpness Strip** computes peak non-sink attention when masking is enabled, making genuinely active semantic/induction heads immediately jump out as tall bars.

---

## Quick Tips for Hunting Specialized Heads

1. **Start with `Head = Max`** on `All (Mean)` or a mid-network layer (`L12`–`L24`) to see if *any* head is firing a strong long-range amber arc back to an earlier variable name or prompt keyword.
2. **Glance at the `Heads` strip** right next to the dropdown—the tallest bright bar(s) are the exact heads driving those sharp arcs.
3. **Click the tallest bar** to solo that individual head (`H##`), then scrub backward/forward with `←` / `→` to confirm whether it consistently behaves as an **induction head**, **previous-token head**, or **delimiter/indentation tracker**.
4. **Hover the source token** in the Token Rail to isolate its single arc and read its exact percentage weight without distraction.

---

**Previous:** [← SAE Features & Concept Steering](sae-features.md) · **Next:** [Right Inspector Column & Practical Workflows →](inspector-and-workflows.md)
