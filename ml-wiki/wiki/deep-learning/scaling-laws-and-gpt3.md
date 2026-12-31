---
tags: deep-learning, scaling-laws, chinchilla, gpt-3, bitter-lesson
---

# Scaling Laws & Few-Shot LLMs (GPT-3)

Clever hand-crafted architectures kept losing to simple general objectives given massive compute. Scaling laws predict smooth power-law loss drops with scale, culminating in GPT-3's emergent few-shot prompting.

## Core Principle

Next-token prediction turns the entire open web into labeled training data—and **neural scaling laws** show that throwing more compute, parameters, and tokens at that simple objective lowers error along a remarkably smooth, predictable curve.

- ***The Bitter Lesson* (Rich Sutton, 2019):** Reviewing seven decades of chess, Go, speech, and vision, Sutton argued in a 1,300-word essay that baking clever human domain knowledge into machines yields short-term gains—only to lose repeatedly to general methods (**search and learning**) that ride exponential compute growth.
- **Pretraining Split (2018–2020):** **BERT** (Devlin et al., Google, 2018; `340M` params, `64` TPU v2 chips, BooksCorpus + Wikipedia) predicted masked interior words (`[MASK]`) bidirectionally for search and classification. OpenAI's **GPT-1/2/3** line used causal left-to-right next-token prediction—scaling effortlessly from **GPT-2** (`1.5B` params, `40GB` WebText, `10^21.5` FLOPs) to **GPT-3** (`175B` params, `~300B` tokens, `10^23.5` FLOPs on Azure V100 supercomputer).
- **Power-Law Predictability (Kaplan et al., 2020):** *Cross-entropy loss (surprise score on actual next token)* shrinks smoothly as a *power law (straight line on log-log axes)* across orders of magnitude of compute, dataset size, and parameter count.
- **Emergent Few-Shot Learning (Brown et al., 2020):** Scaling GPT-3 `100×` revealed *in-context learning (adapting to tasks solely from prompt examples)*—translating, classifying, or coding from three prompt examples with zero gradient updates. OpenAI's **Codex** (2021; `12B` params, `159GB` across `54M` public GitHub repos) proved the same recipe unlocks real-time code synthesis.
- **Compute-Optimal Scaling — Chinchilla (Hoffmann et al., 2022):** DeepMind proved earlier giants were under-trained on tokens. Scaling parameters and training tokens roughly equally (`20` tokens per parameter), **Chinchilla (`70B` params, `1.4T` tokens, `10^23.8` FLOPs)** beat the `280B`-parameter Gopher model at the same training compute budget.

In systems capacity-planning terms, scaling laws act like datacenter roofline curves—telling engineers how to balance budget between model footprint ("RAM/weights") and corpus size ("throughput/tokens") *before* lighting up a multi-million-dollar training run.

## What Breaks (Failure Modes & Tradeoffs)

- **Under-trained giants waste inference cost:** GPT-3 trained `175B` parameters on only `~300B` tokens (`~1.7` tokens/param), paying huge serving latency and memory costs while starving weights of data compared to Chinchilla's `20` tokens/param ratio.
- **Base predictors are not helpful assistants:** Predicting raw web text teaches models to continue documents—not follow user instructions safely. **InstructGPT / RLHF** (Ouyang et al., 2022) later showed a `1.3B` aligned model outscored a raw `175B` base model in human ratings.
- **Pretraining data & power walls (2024–2026):** High-quality public human internet text is plateauing while mega-clusters collide with multi-billion-dollar power and capital ceilings—forcing frontier labs to open a second scaling axis via post-training RL and test-time compute.
- **Blind scaling hides structural limits:** Power-law loss drops guarantee smoother token prediction, not grounded truth—models still hallucinate facts or blurt answers without checking multi-step math until augmented with reasoning loops and tool execution.

## Minimal Concrete Example

Compare token-to-parameter efficiency directly from the compute timeline dataset:

| Model (Year) | Parameters (`N`) | Training Tokens (`D`) | Tokens / Param (`D ÷ N`) | Log10 FLOPs |
| :-- | --: | --: | --: | --: |
| **GPT-3 (2020)** | `175B` | `~300B` | `~1.7` | `23.5` |
| **Chinchilla (2022)** | `70B` | `1,400B` | `20.0` | `23.8` |

Chinchilla used **`4×` fewer parameters** than `280B` Gopher at the same training compute budget, cutting inference memory and serving cost by roughly **`4×`** while achieving higher accuracy simply by quadrupling training data.

## Connections

- [[deep-learning/alexnet-and-gpu-scaling|AlexNet & GPU Compute Scaling]] — Starts the modern compute-scaling trajectory that grew from `10^17.7` FLOPs in 2012 to `10^23.8` in 2022.
- [[transformers/attention-is-all-you-need|Attention Is All You Need (2017)]] — Supplies the parallel self-attention architecture capable of absorbing web-scale compute.
- [[scaling-moe/mixture-of-experts-routing|Mixture-of-Experts (MoE) & Switch Routing]] — Decouples total parameter capacity from active per-token FLOPs to push scaling further.
- [[reasoning-loops/rlhf-and-post-training|InstructGPT, RLHF & Alignment]] — Turns raw next-token predictors like GPT-3 into instruction-following assistants (ChatGPT).
- [[reasoning-loops/test-time-compute-and-r1|Test-Time Compute Scaling & DeepSeek-R1]] — Extends *The Bitter Lesson* from pretraining compute to inference-time thinking.
- [[reasoning-loops/universal-and-looped-transformers|Universal & Looped Transformers (Latent Depth)]] — Explores trading repeated latent compute for extra parameter count.

## Primary Sources

- Raw source cards: `history-era-guides-and-timeline.md` (Era 6 guide, Story 9, and `00_ML_History_Timeline_and_Compute_Dataset`) and `history-deep-learning-papers-2012-2026.md`.
- Key works: Jacob Devlin et al. (2018, BERT); Rich Sutton (2019, *The Bitter Lesson*); Jared Kaplan et al. (2020, *Scaling Laws for Neural Language Models*); Tom Brown et al. (2020, *Language Models are Few-Shot Learners*, GPT-3); Mark Chen et al. (2021, Codex); Jordan Hoffmann et al. (2022, Chinchilla); Jaime Sevilla et al. (2022, Epoch AI Compute Trends).
