---
tags: foundations, probability, symbolic-ai, history
---

# Bayes, Turing & Symbolic AI

When predicting from noisy data or formal logic, early AI split into statistics and rules. The core rule: update beliefs with evidence, shrink squared error, or search explicit symbol trees.

## Core Principle

Two centuries before modern neural networks, statisticians and computer pioneers built the two competing instincts that still power AI: **probabilistic inference** (quantifying uncertainty from noisy observations) and **symbolic reasoning** (manipulating explicit rules and logic trees).

- **Bayes' Theorem (1763):** Published posthumously by Richard Price from Thomas Bayes' notes, `P(H | E) = P(E | H) × P(H) / P(E)` governs belief updates. Start with a *prior (initial belief before seeing data)* `P(H)`, weight how well hypothesis `H` predicts observed evidence `E`, and produce a revised *posterior (updated belief after observing evidence)*.
- **Least Squares (1805–1809):** Independently published by Adrien-Marie Legendre (1805) and Carl Friedrich Gauss (1809, claiming 1795 work), it minimizes a *loss function (numerical score measuring prediction error)*: `Loss = ∑ (yᵢ − ŷᵢ)²`.
- **Sequential & Benchmark Roots (1906, 1936):** Andrey Markov (1906) proved dependent step-by-step chains (counting vowels and consonants in Pushkin's *Eugene Onegin*) obey statistical laws—ancestors of Hidden Markov Models, Markov Decision Processes, and autoregressive text prediction. Ronald A. Fisher (1936) paired Linear Discriminant Analysis (LDA) with the 150-sample **Iris flower dataset**, turning biology into a standardized classification benchmark.
- **Turing's Learning Machine (1950):** In *Computing Machinery and Intelligence*, Alan Turing replaced "Can machines think?" with the *Imitation Game (operational conversational test of intelligence)*. Section 7 proposed building a simple **"child machine"** trained via automated rewards and punishments rather than hand-coding an adult mind. That same year Claude Shannon built **Theseus** (110 telephone relays solving a 25-square maze), and in 1951 Marvin Minsky and Dean Edmonds built **SNARC** (300 vacuum tubes and B-24 bomber surplus parts simulating 40 Hebbian synapses).
- **Symbolic AI vs. Machine Learning (1956–1959):** At the 1956 Dartmouth Summer Research Project (proposed in August 1955 by John McCarthy, Marvin Minsky, Nathaniel Rochester, and Claude Shannon), Allen Newell and Herbert Simon showcased **Logic Theorist**, proving 38 of 52 theorems from Russell and Whitehead's *Principia Mathematica*. Meanwhile, IBM's Arthur Samuel (1959) taught an IBM 704 mainframe to play checkers—coining "Machine Learning" via *alpha-beta search (pruning unpromising game-tree branches early)*, rote caching of evaluated positions, and self-play weight tuning. In 1967, Thomas Cover and Peter Hart added non-parametric *nearest-neighbor (classify using closest stored examples)* error bounds.

In systems and security terms, Bayes' rule works like a SIEM triage engine adjusting alert risk as corroborating logs arrive, whereas symbolic AI behaves like deterministic firewall rules. Samuel's rote board cache mirrors a game engine's transposition table trading memory for search speed.

## What Breaks (Failure Modes & Tradeoffs)

- **Noisy real-world data defeats brittle symbols:** Logic Theorist charmed Bertrand Russell by finding a shorter proof than *Principia Mathematica*, yet neat theorem-proving did not transfer easily to messy vision, speech, or incomplete sensor readings.
- **Early hype outran compute:** The 1955 Dartmouth proposal conjectured every feature of intelligence could be precisely simulated—launching 20-year predictions of human-level AI on machines running roughly `10^1.6` to `10^4.8` training FLOPs (`Theseus`, `SNARC`, `Samuel`).
- **Missing observations stop naive fitting:** In 1801, dwarf planet Ceres disappeared behind the Sun after just 41 days of sightings. Only Gauss's least-squares error minimization recovered its orbit—spotted within half a degree on December 31, 1801.
- **Static heuristics hit a skill ceiling:** Pure hand-tuned evaluation rules cap performance at human intuition; Samuel overcame this partially by beating a former Connecticut state checkers champion in 1962 through self-play updates.

## Minimal Concrete Example

Suppose a spam/phishing filter uses Bayes' rule instead of a rigid symbolic block rule (`IF "urgent wire" THEN block`):

- Prior phishing rate: `P(phish) = 0.10`, clean rate: `P(clean) = 0.90`.
- Clue `E = "urgent wire"` appears in `60%` of phishing emails (`P(E | phish) = 0.60`) and `5%` of clean emails (`P(E | clean) = 0.05`).
- Total evidence probability: `P(E) = (0.60 × 0.10) + (0.05 × 0.90) = 0.060 + 0.045 = 0.105`.
- Posterior belief: `P(phish | E) = 0.060 / 0.105 ≈ 0.571` (`57.1%`).

A hard symbolic rule would auto-block every message containing `"urgent wire"` and create a `42.9%` false-positive rate (`0.045 / 0.105`). Updating probabilities proportionally surfaces the exact risk so a downstream system can quarantine or request review instead.

## Connections

- [[foundations/perceptrons-and-ai-winters|Perceptrons & AI Winters]] — Shows how the symbolic vs. neural rivalry hardened into the 1969 XOR critique and two funding freezes.
- [[foundations/svms-kernels-and-ensembles|SVMs, Kernels & Random Forests]] — Continues the statistical thread with convex margins, VC theory, and Breiman's *Two Cultures*.
- [[deep-learning/deep-rl-dqn-and-alphago|Deep RL: DQN & AlphaGo]] — Scales Markov sequences and Samuel's self-play tree search straight to Atari pixels and Go mastery.
- [[deep-learning/scaling-laws-and-gpt3|Scaling Laws & Few-Shot LLMs (GPT-3)]] — Realizes Markov's next-token sequence framing and Turing's learn-from-experience vision at massive scale.
- [[reasoning-loops/react-and-agentic-ai|ReAct & Agentic AI Adaptation]] — Combines neural intuition with symbolic tool execution and environmental verification.

## Primary Sources

- Raw source cards: `history-era-guides-and-timeline.md` (Eras 1–2 guides, story briefs, and `00_ML_History_Timeline_and_Compute_Dataset`) and `history-landmark-papers-1950-2011.md`.
- Key works: Thomas Bayes & Richard Price (1763); Adrien-Marie Legendre (1805) & Carl Friedrich Gauss (1809); Andrey Markov (1906); Ronald A. Fisher (1936); Alan Turing (1950, *Computing Machinery and Intelligence*); McCarthy, Minsky, Rochester & Shannon (1955, *Dartmouth AI Summer Proposal*); Arthur Samuel (1959, *Some Studies in Machine Learning Using the Game of Checkers*); Thomas Cover & Peter Hart (1967).
