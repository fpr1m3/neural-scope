---
tags: transformers, self-attention, architecture, foundations
---

# Attention Is All You Need (2017)

Recurrent networks process tokens sequentially, stalling GPUs and fading long-range signals. Transformers replace recurrence with parallel self-attention so every token reaches any other in `O(1)` hops.

## Core Principle

Every Transformer maps a sequence of token embeddings `X` through two alternating layers: a **token-mixer** (self-attention) that routes information across positions, and a **channel-mixer** (position-wise FFN) that transforms each token vector independently. Think of replacing a single-file relay line with an all-to-all optical switchboard where every station queries every other station in one clock cycle.

Only after that routing model is clear does the equation help: for queries `Q` *(what each token looks for)*, keys `K` *(what each token advertises)*, and values `V` *(payload each token sends)*, single-head attention computes:

```text
Attention(Q, K, V) = softmax((Q Kᵀ) / √dₖ + M) V
```

Dividing by `√dₖ` keeps dot-product variance near `1.0`, stopping *softmax (probability-normalizing exponential function)* from saturating where gradients vanish. In *autoregressive decoders (models predicting one next token)*, the *causal mask (lower-triangular `-∞` future blocker)* `M` hides future positions `j > i`. *Multi-head attention (MHA, parallel attention subspaces)* splits `d_model` into `H` independent heads, concatenates their outputs, and projects back through `W_O` so one head can track syntax while another tracks coreference.

Early models forked into Encoder-Only (BERT, 2018), Encoder-Decoder (T5, 2019), and Causal Decoder-Only (GPT-2/3, 2019–2020). Decoder-only won frontier scaling because every token in a packed document supplies a dense next-token training signal (`100%` utilization vs. `15%` masked spans in BERT), and the *KV cache (saved past keys and values)* accelerates multi-turn serving.

## What Breaks (Failure Modes & Tradeoffs)

- **Quadratic prefill and training memory:** Computing `Q Kᵀ` creates an `O(T²)` attention score matrix across sequence length `T`, turning long prompts into a memory and HBM-bandwidth wall.
- **Linear decode KV growth:** Generating tokens one at a time requires reading saved past keys and values of size `O(L · H · T · dₕ)` on every forward pass.
- **Fragile 2017 defaults:** The original Vaswani block used Post-LN (requiring delicate learning-rate warmup), LayerNorm mean subtraction (slower kernels), ReLU (dead neurons), and additive sinusoidal positions (weak extrapolation past training length `T_train`).

| Spec | Transformer Base (2017) | Transformer Big (2017) | Modern Replacement (2023–2026) |
| :--- | :--- | :--- | :--- |
| Params / Layers | `0.065B` (6 enc + 6 dec) | `0.213B` (6 enc + 6 dec) | Decoder-only dense or sparse MoE |
| Width / Heads | `d_model = 512`, `H = 8` | `d_model = 1024`, `H = 16` | `d_model` 2K–8K+, GQA / MLA / Hybrid |
| Max Context | `512` tokens | `512` tokens | `128K`–`1M` tokens |
| Norm / Act / Pos | Post-LN / ReLU / Sinusoidal | Post-LN / ReLU / Sinusoidal | Pre-RMSNorm / SwiGLU / RoPE |

## Minimal Concrete Example

Trace one Transformer Base attention layer with batch `B = 1`, sequence length `T = 4`, `d_model = 512`, and `H = 8` heads (`dₕ = 512 / 8 = 64`):

- Input `X`: `[1, 4, 512]` projected to `Q, K, V` and reshaped to `[1, 8, 4, 64]`.
- Scores `Q Kᵀ / √64` (scaling factor `8`): `[1, 8, 4, 4]`; causal mask sets entries with `j > i` to `-∞`.
- Row-wise `softmax` produces `[1, 8, 4, 4]` weights; multiplying by `V` yields `[1, 8, 4, 64]`.
- Concatenating heads restores `[1, 4, 512]`, then `W_O` (`[512, 512]`) mixes information across heads.

Notice why length scaling hurts: jumping from `T = 4` to `T = 4096` scales `X` by `1,024×` but scales the `T × T` score matrix by `1,048,576×`.

## Connections

- [[deep-learning/alexnet-and-gpu-scaling|AlexNet & GPU Scaling]] — established parallel matrix compute on GPUs as the engine Transformers harnessed for sequence modeling.
- [[deep-learning/scaling-laws-and-gpt3|Scaling Laws & GPT-3]] — scaled the causal decoder-only branch (GPT-2 XL `1.5B` to GPT-3 `175B`) into few-shot generalization.
- [[transformers/pre-ln-and-training-stability|Pre-LN, RMSNorm & SwiGLU]] — replaced Post-LN, LayerNorm, and ReLU inside the 2017 block to stabilize deep training.
- [[transformers/rope-positional-encoding|RoPE Positional Encoding]] — replaced additive sinusoidal positions with relative complex-pair rotations inside `Q Kᵀ`.
- [[transformers/flash-attention-io-awareness|FlashAttention & IO Awareness]] — eliminates materializing the `O(T²)` attention matrix in slow HBM memory.
- [[bridge-to-code/residual-stream-and-logit-lens|Residual Stream & Logit Lens]] — inspects how alternating attention and FFN layers write into the shared residual stream.

## Primary Sources

- Raw source card: `ml-wiki/raw/transformer-core-attention-papers-2017-2026.md`
- Vaswani et al. (2017), *Attention Is All You Need* (`01_2017_Vaswani_Attention_Is_All_You_Need.pdf`)
- Phuong & Hutter (2022), *Formal Algorithms for Transformers* (`01_2022_Phuong_Hutter_Formal_Algorithms_Transformers.pdf`)
- Companion specs: `transformer_specs.csv` and `transformer_guide_part1.md`
