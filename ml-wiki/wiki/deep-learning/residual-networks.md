---
tags: deep-learning, resnet, skip-connections, optimization
---

# Residual Networks (ResNet)

Stacking CNN layers past twenty paradoxically hurt training accuracy, even without overfitting. ResNet adds identity skip connections so layers learn small residual deltas instead of re-encoding the signal from scratch.

## Core Principle

Every residual block implements one simple wiring change: `output = F(x) + x`. Instead of forcing stacked nonlinear layers to reproduce an entire feature vector from zero, an *identity skip connection (direct wire passing input unchanged)* carries `x` forward while the block learns only a *residual (small delta adjustment to input)* `F(x) = H(x) − x`.

- **Why "No Change" Becomes Easy:** If an extra layer is unnecessary, pushing its weights toward zero yields `F(x) = 0`, effortlessly preserving `output = x`.
- **Uninterrupted Gradient Highway:** During backpropagation, the `+ x` addition guarantees the derivative includes a `+ 1` term (`∂(F(x) + x) / ∂x = ∂F(x)/∂x + 1`), routing clean error signals straight back across hundreds of layers without decaying to zero.
- **ImageNet 2015 Milestone:** Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun scaled ResNet cleanly to **152 layers** (`60M` parameters, `10^19` training FLOPs, 8× GPU cluster), achieving **3.57% top-5 error** on ImageNet—matching or surpassing careful human-benchmark accuracy.
- **Blueprint for Modern LLMs:** Every Transformer layer inherits ResNet's exact additive pattern, reading from and writing deltas into a shared *residual stream (running additive vector highway across layers)* via `x + Attention(x)` and `x + MLP(x)`.

Think of residual blocks like Git commits or OS copy-on-write layers: instead of rewriting an entire filesystem snapshot on every change, each layer stores only a tiny patch diff—making identity edits free and keeping original state intact.

## What Breaks (Failure Modes & Tradeoffs)

- **The Degradation Problem (Not Overfitting):** Deeper plain CNNs (for instance, 56 layers vs. 20 layers) suffered *higher training error*, not just worse test error. Mathematically, the deeper net could match the shallower net simply by copying activations through identity layers—yet standard optimizers failed to discover identity mappings through stacked nonlinearities.
- **Normalization placement matters:** Once residual depth scaled to large Transformers, whether layer normalization sat inside or outside the skip highway determined whether training stayed stable or collapsed from exploding early updates.
- **Single-highway bottleneck:** Cramming every layer's reads and writes into one additive vector stream eventually limits cross-layer routing flexibility, spurring later multi-lane architectures (Manifold Hyper-Connections and Attention Residuals).
- **Scale jump from AlexNet:** ResNet-152 kept the same `~60M` parameter count as AlexNet (2012) while jumping roughly **`20×` in compute** (`10^17.7 → 10^19` FLOPs) and nearly **`19×` in depth** (`8 → 152` layers), dropping ImageNet error from `15.3%` down to `3.57%`.

## Minimal Concrete Example

Suppose a deep layer should pass input `x = 10` through unchanged (ideal target `10`), and its learned weights start tiny so `F(x) = 0.2`. Assume `∂F / ∂x = 0.1`:

- **Plain block (`y = F(x)`):**
  - Forward output is **`0.2`** (massive error: `9.8` lost!).
  - Over 10 stacked plain blocks, backward gradient shrinks by `0.1^10 = 10^-10` (completely vanished).
- **Residual block (`y = F(x) + x`):**
  - Forward output is **`10.2`** (error: just `0.2`!).
  - Backward multiplier is `0.1 + 1.0 = 1.1` (and even when `∂F/∂x = 0`, the `+1.0` highway keeps gradient scale intact across depth).

## Connections

- [[deep-learning/alexnet-and-gpu-scaling|AlexNet & GPU Compute Scaling]] — Provides the 8-layer GPU CNN baseline (`15.3%` error) whose depth ceiling ResNet shattered.
- [[foundations/backpropagation-and-gradient-descent|Backpropagation & Gradient Descent]] — Explains the chain-rule vanishing gradient problem that `+ x` skip wires bypass.
- [[transformers/pre-ln-and-training-stability|Pre-LN vs Post-LN & Training Stability]] — Traces how normalization placement interacts with ResNet's residual highway in deep Transformers.
- [[scaling-moe/mhc-and-attention-residuals|Manifold Hyper-Connections (mHC) & Attention Residuals]] — Upgrades the single additive skip lane into richer learned cross-depth routing.
- [[bridge-to-code/residual-stream-and-logit-lens|Residual Stream & Live Logit Lens]] — Inspects how Transformers refine predictions step by step along ResNet's additive highway inside `neural-scope`.

## Primary Sources

- Raw source cards: `history-era-guides-and-timeline.md` (Era 5 guide and `00_ML_History_Timeline_and_Compute_Dataset`) and `history-deep-learning-papers-2012-2026.md`.
- Key works: Kaiming He, Xiangyu Zhang, Shaoqing Ren & Jian Sun (2015, *Deep Residual Learning for Image Recognition*).
