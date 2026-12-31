---
tags: rlhf, instructgpt, ppo, sft, alignment, post-training
---

# InstructGPT, RLHF & Alignment

Raw next-token predictors mimic web text instead of following user intent safely or helpfully. InstructGPT pairs supervised fine-tuning with RLHF preference rewards, letting a 1.3B model outrank a raw 175B base model.

## Core Principle

Next-token likelihood optimizes *what the internet usually writes*, not *what a user wants done safely*. **Post-training alignment** bridges that gap by teaching the base model to rank helpful, honest, and safe completions above plausible web continuations. Think of turning an unedited autocomplete ghostwriter into a disciplined assistant graded on A/B rubrics instead of guessing style from raw text dumps.

The **InstructGPT / RLHF recipe (Ouyang et al., 2022)** runs three sequential stages:

1. **Supervised Fine-Tuning (SFT):** Fine-tune the base model on human-written demonstrations of direct instruction following so it adopts the right response format.
2. **Reward Model (RM) Training:** Have human raters rank multiple completions to the same prompt, then train a scalar *reward model (network scoring human preference rankings)* to imitate those judgments.
3. **Reinforcement Learning via PPO:** Optimize the SFT policy against the reward model using *PPO (clipped RL update preventing policy collapse)*, keeping updates anchored near the coherent SFT distribution.

Wrapping this alignment recipe in a free conversational interface in November 2022 launched **ChatGPT**, reaching **100 million users in two months**.

## What Breaks (Failure Modes & Tradeoffs)

- **Parameter-efficiency reversal (alignment beats raw scale):** In human evaluations from InstructGPT, a **1.3B aligned model** beat a raw **175B base GPT-3 model**—over `100×` fewer parameters—exposing how large the raw pretraining *alignment gap* is.
- **Subjective proxy hacking:** Because human preference ratings are noisy and subjective, optimizing hard against a learned RM invites *reward hacking (exploiting proxy scores over true accuracy)*—favoring polished, verbose, or sycophantic answers over concise truth.
- **Style vs. objective verification:** **RLHF** aligns tone, safety, and helpfulness; it does *not* force rigorous multi-step deduction the way **RLVR** (rewarding objective math solutions or passing code tests) does.
- **Labeling cost and bias:** Collecting consistent human preference pairs is expensive and encodes rater blind spots directly into the reward surface.

| Alignment Axis | RLHF (InstructGPT, 2022) | RLVR (DeepSeek-R1, 2025) |
| :------------- | :----------------------- | :----------------------- |
| **Reward Signal** | Learned Reward Model from human rankings | Objective, verifiable outcome (math answer / tests) |
| **Primary Target** | Helpfulness, instruction format, safety, style | Multi-step reasoning, backtracking, verification |
| **Key Failure Mode** | Sycophancy, verbosity, proxy reward hacking | Needs automated grader; weaker on fuzzy open-ended prompts |

## Minimal Concrete Example

Prompt: `"Explain a buffer overflow in one sentence."`

- **Raw Base LM (`175B`):** Appends `"2. Explain SQL injection in one sentence. 3. ..."` — mimics a homework web page.
- **After SFT (`1.3B`):** Gives a grammatical one-sentence definition (format learned, quality uneven).
- **After RLHF ranking (`Draft A` accurate + concise vs. `Draft B` vague + rambling):** Human rater marks `A > B` → RM scores `A: +1.8, B: −0.4` → PPO shifts probability mass toward concise, accurate explanations like `A`, allowing the aligned **1.3B** model to outscore the unaligned **175B** base.

## Connections

- [[deep-learning/scaling-laws-and-gpt3|Scaling Laws & Few-Shot LLMs (GPT-3)]]
- [[deep-learning/deep-rl-dqn-and-alphago|Deep RL: DQN & AlphaGo]]
- [[reasoning-loops/test-time-compute-and-r1|Test-Time Compute Scaling & DeepSeek-R1]]
- [[reasoning-loops/react-and-agentic-ai|ReAct & Agentic AI Adaptation]]
- [[foundations/backpropagation-and-gradient-descent|Backpropagation & Gradient Descent]]

## Primary Sources

- Raw source card: `history-deep-learning-papers-2012-2026.md`
- `06_2022_Ouyang_InstructGPT_RLHF.pdf` — Long Ouyang et al. (2022), *Training language models to follow instructions with human feedback*
- Companion guide: `history_era_guide_part2.md`
