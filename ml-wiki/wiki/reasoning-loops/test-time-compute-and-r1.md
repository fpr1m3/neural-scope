---
tags: test-time-compute, deepseek-r1, rlvr, grpo, reasoning, o1
---

# Test-Time Compute Scaling & DeepSeek-R1

As web text plateaus, frontier labs unlocked a second scaling axis: spending compute during inference. Verifiable RL rewards teach models to backtrack and verify, beating 14× larger single-pass models.

## Core Principle

When pretraining hits data and power walls, spend extra compute *thinking before answering*. Extending Rich Sutton's *Bitter Lesson (general search and learning beat heuristics)* from training to inference, models use reinforcement learning to generate internal chains of thought—testing hypotheses, backtracking from dead ends, and checking work before committing a final answer. Think of a compiler + unit-test loop checking candidate patches before release, echoing AlphaGo's tree search before placing a stone.

Two breakthroughs operationalized this second scaling axis:

- **Test-Time Compute Theory (Snell et al., 2024) & OpenAI o1 (Sept 2024):** Showed that smartly allocating extra inference-time search and thinking lets smaller models **outperform models 14× larger in parameters** on hard reasoning problems.
- **DeepSeek-R1 & RLVR / GRPO (Jan 2025):** Replaced subjective human preference labels on thought steps with *RLVR (RL using objective pass/fail outcome graders)* via *GRPO (group-normalized RL without separate value critic)*. By rewarding only whether the final math solution or code test passed—**without labeling intermediate reasoning steps**—models spontaneously discovered self-correction, verification, and multi-angle checking. Open weights rapidly spread reasoning across distilled **7B–70B** models.

By 2026, systems such as **Gemini 4** add **adaptive routing**: returning instant single-pass answers on trivial questions while dispatching multi-step verification and cloud Python execution on hard research tasks.

## What Breaks (Failure Modes & Tradeoffs)

- **Discretization bottleneck:** Explicit Chain-of-Thought (CoT) projects continuous `d_model`-float hidden thoughts through `W_vocab ∈ ℝ^(V × d_model)` down to a 1-of-`V` token ID (`~15 bits` entropy), discarding high-dimensional superpositions on every thought step.
- **Serial HBM bandwidth tax:** Every emitted reasoning token forces a full memory-bound KV-cache read/write round-trip across HBM before the next token begins—driving high latency on long traces.
- **Overthinking trivial queries:** Burning thousands of thinking tokens on simple lookups wastes compute and time without adaptive routing.
- **Verifier boundary:** RLVR thrives on deterministic checks (math, unit tests, sandboxes). Open-ended writing or subjective design still lacks cheap binary graders and falls back to human-preference proxies.
- **CoT monitorability tradeoff:** Moving reasoning into silent latent loops cuts explicit CoT tokens (e.g., **10–14%** shorter in GLM-5.4), but reduces *CoT monitorability (ability to audit readable reasoning traces)* for safety review.

| Reasoning Paradigm | Milestone | Primary Win | Key Tradeoff |
| :----------------- | :-------- | :---------- | :----------- |
| **Test-Time Compute Theory** | Snell et al. (2024) / o1 (Sept 2024) | Extra inference compute beats **`14×` larger** base models | Higher per-query latency and KV traffic |
| **Open RLVR / GRPO** | DeepSeek-R1 (Jan 2025) | Emergent backtracking without labeled thought steps; `7B–70B` distills | Requires automated verifiable graders |
| **Adaptive Compute Routing** | Gemini 4 & 2026 routers | Instant simple answers; deep loops + Python only when needed | Router miscalibration risks under-/over-thinking |

## Minimal Concrete Example

Run a **4-trajectory GRPO group** on a buggy-code math/logic check using a deterministic binary unit-test verifier (no human step labels):

```text
Rollout 1: guesses answer immediately          → verifier score = 0
Rollout 2: derives, catches sign error, fixes  → verifier score = 1
Rollout 3: loops in wrong assumption           → verifier score = 0
Rollout 4: verifies edge case, outputs match   → verifier score = 1
```

Group mean reward is `0.5`. Rollouts 2 and 4 receive positive relative advantage (`+1` above mean); Rollouts 1 and 3 receive negative advantage (`−1`). Over many steps, RL reinforces backtracking and self-verification automatically—while an adaptive router still answers `"2 + 2"` in 1 pass instead of launching 4 rollouts.

## Connections

- [[reasoning-loops/rlhf-and-post-training|InstructGPT, RLHF & Alignment]]
- [[deep-learning/deep-rl-dqn-and-alphago|Deep RL: DQN & AlphaGo]]
- [[deep-learning/scaling-laws-and-gpt3|Scaling Laws & Few-Shot LLMs (GPT-3)]]
- [[reasoning-loops/react-and-agentic-ai|ReAct & Agentic AI Adaptation]]
- [[reasoning-loops/universal-and-looped-transformers|Universal & Looped Transformers (Latent Depth)]]

## Primary Sources

- Raw source card: `history-deep-learning-papers-2012-2026.md`
- `07_2024_Snell_Scaling_Test_Time_Compute.pdf` — Charlie Snell et al. (2024), *Scaling LLM Test-Time Compute Optimally*
- `07_2025_DeepSeekR1_Reasoning_via_RL.pdf` — DeepSeek-AI (Jan 2025), *DeepSeek-R1*
- Companion guides: `history_era_guide_part2.md`, `transformer_debates_tradeoffs.md`, `transformer_guide_part3.md`
