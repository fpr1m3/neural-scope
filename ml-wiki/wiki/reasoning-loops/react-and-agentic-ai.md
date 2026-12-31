---
tags: react, agentic-ai, tool-use, workflows, sandboxes, post-training
---

# ReAct & Agentic AI Adaptation

Pure chain-of-thought hallucinates whenever reasoning lacks external facts or execution feedback. ReAct interleaves reasoning, tool actions, and real observations, turning chatbots into verified autonomous agents.

## Core Principle

Ground every multi-step hypothesis against **real external execution** rather than trusting unverified internal text. Think of a security/systems **OODA loop** (*Observe → Orient → Decide → Act*) running inside a least-privilege sandbox: compiler errors, HTTP status codes, and test diffs act as ground truth that overrides hallucinated assumptions.

The modern agent stack rests on three layers (2022–2026):

- **ReAct Blueprint (Yao et al., 2022):** Interleaves explicit verbal **Thought** (planning/reasoning), executable **Action** (search, API calls, bash, Python), and grounded **Observation** (tool output returned into context)—sharply reducing hallucinations compared to ungrounded CoT.
- **Structured Workflows vs. Autonomous Agents (Anthropic, 2024):** Keep deterministic *structured workflows (chaining, routing, evaluator-optimizer pipelines)* whenever the control flow is known upfront; reserve open-ended autonomous loops for tasks whose step count and branching cannot be fixed in advance.
- **Agentic Post-Training & Sandboxes (2025–2026):** Standardized tool protocols, terminal/browser sandboxes, persistent memory, and **post-training on real GitHub repositories and interactive tasks** let coding, computer-use, and research agents write, execute, debug, and verify multi-file workflows end-to-end—echoing Alan Turing's 1950 vision of a learning, interacting machine.

## What Breaks (Failure Modes & Tradeoffs)

- **Trust-boundary breaches:** External observations (web pages, repo files, API payloads) are *untrusted data*. Without sandbox isolation, least-privilege permissions, and output validation, prompt injection inside an observation can hijack subsequent tool actions.
- **Compounding loop errors:** Noisy, truncated, or ambiguous tool feedback sends unmonitored agents down repetitive dead ends—wasting tokens and context until a step budget or verifier halts them.
- **Over-autonomy tax:** Granting an open-ended agent loop to a fixed, predictable pipeline adds latency, variance, and blast radius versus a deterministic workflow.
- **Ungrounded CoT drift:** Purely internal reasoning models still fail on stale facts, private repo state, or runtime bugs unless wired to live execution feedback.

| Pattern | Control Flow | Best Fit | Primary Risk |
| :------ | :----------- | :------- | :----------- |
| **Ungrounded CoT** | Single linear text generation | Self-contained math/logic | Hallucinated facts & unchecked API guesses |
| **Deterministic Workflow** | Fixed chain, router, or evaluator loop | Known repeatable ETL/review tasks | Brittle when unexpected task branches occur |
| **Open-Ended ReAct Agent** | Model-driven Thought → Action → Observation | Multi-file coding, debugging, research | Injection surface, loop drift, higher cost |

## Minimal Concrete Example

Fixing a failing slice boundary with a 2-step **ReAct loop** vs. ungrounded guessing:

```text
Thought 1: Tests may fail on an off-by-one boundary; inspect real output first.
Action 1:  pytest tests/test_window.py -q
Obs 1:     AssertionError: assert len(slice_win(4)) == 3  (got 4)   # grounded fact
Thought 2: Change `<= end` to `< end` and verify against the suite.
Action 2:  apply_patch(window.py); pytest tests/test_window.py -q
Obs 2:     1 passed                                                 # verified exit
```

An ungrounded chatbot might guess the bug sits in caching or input parsing; **Obs 1** pins the real fault immediately, and **Obs 2** confirms the fix before returning control.

## Connections

- [[reasoning-loops/test-time-compute-and-r1|Test-Time Compute Scaling & DeepSeek-R1]]
- [[reasoning-loops/rlhf-and-post-training|InstructGPT, RLHF & Alignment]]
- [[foundations/bayes-and-symbolic-ai|Bayes, Turing & Symbolic AI]]
- [[deep-learning/deep-rl-dqn-and-alphago|Deep RL: DQN & AlphaGo]]
- [[reasoning-loops/ouro-huginn-mor-and-arloop|Ouro, Huginn, Mixture-of-Recursions, ARLoop & Hyperloop]]

## Primary Sources

- Raw source card: `history-deep-learning-papers-2012-2026.md`
- `07_2022_Yao_ReAct_Reasoning_and_Acting.pdf` — Shunyu Yao et al. (2022), *ReAct: Synergizing Reasoning and Acting in Language Models*
- `07_2025_Agentic_AI_Adaptation_PostTraining.pdf` — Agentic AI Survey (2025)
- Companion guide: `history_era_guide_part2.md` (including Anthropic, 2024 workflows vs. agents taxonomy)
