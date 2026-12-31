---
tags: foundations, perceptrons, ai-winters, symbolic-ai
---

# Perceptrons & AI Winters

Early neural nets and rule systems promised general intelligence before hitting two funding freezes. Single-layer units only draw straight lines, and manual rules collapse when real-world search spaces explode.

## Core Principle

Two foundational paradigms competed from 1943 to 1993: **connectionism** (learning numerical weights inside neuron-like networks) and **expert systems** (encoding human domain expertise as explicit `IF–THEN` rules).

- **Threshold Neurons & Hebbian Plasticity (1943–1949):** Warren McCulloch and Walter Pitts (1943) modeled neurons as binary threshold switches capable of hand-wired Boolean logic (`AND`, `OR`, `NOT`), proving neural circuits can compute generally. Donald Hebb (1949) added the learning intuition: connections strengthen when two linked neurons repeatedly fire together.
- **Rosenblatt's Perceptron (1958):** Frank Rosenblatt built the **Mark I Perceptron** (`20×20 = 400` photocells driving motor-adjusted potentiometer weights; ~`500` parameters, `10^4.3` FLOPs). It computes `ŷ = 1` if `∑ wᵢxᵢ + b > 0` else `0`, and fixes mistakes via `wᵢ ← wᵢ + η (y − ŷ) xᵢ`. Unlike McCulloch-Pitts, it learned its own boundary from labeled examples.
- **Linear Separability Rule:** A single-layer perceptron can only divide classes with one flat line or hyperplane (*linear separability (classes divisible by one straight line)*).
- **Expert Systems (1980s):** Narrowing from general intelligence to narrow expertise, teams split a *knowledge base (explicit IF–THEN domain rules list)* from an inference engine. Stanford's **MYCIN** (1976, ~`600` medical rules with certainty factors) diagnosed blood infections; DEC's **XCON** configured VAX computer orders, saving tens of millions annually.

In security terms, a single-layer perceptron behaves like one static WAF risk-score threshold—fast for simple `AND`/`OR` rules, blind to XOR-style interaction attacks—while expert systems act like sprawling regex signature lists that decay as environments change.

## What Breaks (Failure Modes & Tradeoffs)

- **The 1969 XOR Wall:** Former Bronx Science classmates Frank Rosenblatt and Marvin Minsky clashed for a decade. In 1969, Minsky and Seymour Papert published *Perceptrons*, proving single-layer nets fail on non-linearly separable tasks like **XOR** or geometric connectedness. Without a multi-layer training rule, they called deeper extensions likely *"sterile."* Combined with 1958 *New York Times* hype (predicting machines would walk, talk, and become conscious) and Rosenblatt's drowning in 1971, neural funding froze for over 15 years.
- **First AI Winter (1974–1980) — Combinatorial Explosion:** In 1973, Cambridge mathematician Sir James Lighthill audited UK AI (splitting automation, brain modeling, and general robots) and clashed with John McCarthy and Donald Michie on BBC TV. Scaling toy symbolic planners hit *combinatorial explosion (search states growing exponentially with size)*. UK grants collapsed, and the US Mansfield Amendment steered DARPA away from speculative basic AI.
- **Second AI Winter (1987–1993) — Maintenance & Hardware Disruption:** Triggered by Japan's 1982 Fifth Generation project, billions poured into expert systems and Lisp machines. By 1987, two failures killed the boom: the *knowledge acquisition bottleneck (slow, brittle manual encoding of exceptions)* made rule updates prohibitively expensive, and cheap desktop workstations from Sun Microsystems and Apple crushed specialized Lisp hardware overnight.
- **Brand collapse:** By the early 1990s, calling a proposal "AI" hurt funding, pushing researchers to rebrand under **"Machine Learning," "Pattern Recognition,"** and **"Data Mining."**

## Minimal Concrete Example

Test a single-layer perceptron (`w₁ = 1`, `w₂ = 1`, `b = -1.5`) on `AND` versus `XOR`:

- **`AND` works cleanly:**
  - `(0, 0) → 0 + 0 − 1.5 = -1.5` → output `0`
  - `(0, 1) → 0 + 1 − 1.5 = -0.5` → output `0`
  - `(1, 0) → 1 + 0 − 1.5 = -0.5` → output `0`
  - `(1, 1) → 1 + 1 − 1.5 = +0.5` → output `1`
- **`XOR` is mathematically impossible for any `w₁, w₂, b`:**
  - `(0, 0) → 0` requires `b ≤ 0`.
  - `(0, 1) → 1` and `(1, 0) → 1` require `w₂ + b > 0` and `w₁ + b > 0`.
  - Adding those two gives `w₁ + w₂ + 2b > 0`, which forces `w₁ + w₂ + b > -b ≥ 0`—meaning `(1, 1)` *must* output `1`, contradicting `XOR(1, 1) = 0`.

Solving XOR requires at least one hidden layer—untrainable generally until backpropagation arrived in 1986.

## Connections

- [[foundations/bayes-and-symbolic-ai|Bayes, Turing & Symbolic AI]] — Establishes the Dartmouth symbolic paradigm and early cybernetics preceding the 1969 split.
- [[foundations/backpropagation-and-gradient-descent|Backpropagation & Gradient Descent]] — Supplies the multi-layer credit-assignment rule that shattered Minsky and Papert's XOR wall.
- [[foundations/svms-kernels-and-ensembles|SVMs, Kernels & Random Forests]] — Explains how statistical ML rose from the Second AI Winter by dropping brittle manual rules for convex math.
- [[deep-learning/scaling-laws-and-gpt3|Scaling Laws & Few-Shot LLMs (GPT-3)]] — Captures Sutton's *Bitter Lesson*: general compute-scalable learning outlasts hand-engineered domain rules.
- [[reasoning-loops/react-and-agentic-ai|ReAct & Agentic AI Adaptation]] — Shows how modern systems balance structured deterministic workflows against flexible learned autonomy.

## Primary Sources

- Raw source cards: `history-era-guides-and-timeline.md` (Eras 2–3 guides, Stories 3–4, and `00_ML_History_Timeline_and_Compute_Dataset`) and `history-landmark-papers-1950-2011.md`.
- Key works: Warren McCulloch & Walter Pitts (1943); Donald Hebb (1949); Frank Rosenblatt (1958, Mark I Perceptron); Marvin Minsky & Seymour Papert (1969, *Perceptrons*); Sir James Lighthill (1973, *Artificial Intelligence: A General Survey*); Edward Shortliffe & Bruce Buchanan (1976, MYCIN).
