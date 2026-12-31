---
tags: deep-learning, reinforcement-learning, dqn, alphago, self-play
---

# Deep RL: DQN & AlphaGo

Games give delayed rewards instead of labels, defeating supervised training. Deep RL fuses neural perception with value updates, replay buffers, and tree search to master Atari pixels and Go.

## Core Principle

Instead of copying teacher labels, a **deep reinforcement learning (Deep RL)** agent interacts with an environment, observes raw states (like screen pixels or board layouts), and learns *state-action values (expected future reward for each move)* from sparse, delayed win/loss signals.

- **Pre-Deep RL Roots (1988–1992):** Richard Sutton formalized *Temporal Difference (TD) learning (updating estimates from consecutive step guesses)* (1988). Christopher Watkins introduced **Q-learning** (1989), a model-free off-policy update converging toward optimal action values. IBM's Gerald Tesauro paired a neural network with `TD(λ)` self-play in **TD-Gammon** (1992; `~3,000` params, `10^11` FLOPs, `300,000+` self-play games), reaching world-class backgammon two decades before AlphaGo.
- **DQN on Atari (Mnih et al., DeepMind, 2013/2015):** Paired a deep CNN with Q-learning (`1.7M` params, `10^18` FLOPs, single GPU) straight from raw `210×160` Atari 2600 pixels. An *experience replay buffer (memory shuffling past frames to break correlation)* stabilized training, hitting superhuman scores across dozens of games.
- **AlphaGo (Silver, Hassabis et al., 2016):** Defeated 18-time world champion **Lee Sedol 4–1** in Seoul (March 2016) using `15M` parameters (`10^20.3` FLOPs; `1,920` CPUs + `280` GPUs / TPU v1). It united three pieces: a *policy network (intuition scoring promising next moves)*, a *value network (estimator predicting who is winning)*, and *Monte Carlo Tree Search (guided lookahead simulating promising branches)*. In Game 2, **Move 37**—a startling fifth-line shoulder hit—broke centuries of human orthodoxy and clinched the match.
- **AlphaGo Zero (2017):** Discarded all human expert games entirely. Starting solely from Go's rules with one unified dual network (`25M` params, `10^21.3` FLOPs) on **4 Google TPU v1 chips for 72 hours**, pure self-play rediscovered Go theory and defeated the Lee Sedol version **100 games to 0**.

In game-mechanics terms, the **policy network** acts like tactical intuition pruning 360 legal moves down to 5 plausible plays, the **value network** is a live win-probability bar replacing end-of-game scoring, and **MCTS** spends think-time rolling out those 5 branches before committing a turn.

## What Breaks (Failure Modes & Tradeoffs)

- **Brute-force search dies on Go:** IBM's Deep Blue (1997) evaluated `200M` chess positions per second, but Go has **`10^170` legal board configurations**—more than atoms in the observable universe—making exhaustive alpha-beta search hopeless.
- **Correlated frames destabilize Q-learning:** Training a CNN directly on sequential video frames diverges because adjacent frames look nearly identical and the Bellman target moves every gradient step. DQN needed experience replay to break temporal correlation.
- **Human imitation caps peak discovery:** Bootstrapping AlphaGo (2016) on human KGS games anchored play to human habits; removing human data in AlphaGo Zero (2017) unleashed stronger, alien creativity—foreshadowing Rich Sutton's *Bitter Lesson* (2019).
- **Ambiguous rewards break self-play:** Self-play flourishes with crisp win/loss rules (board games, math checks, unit tests), yet real-world tasks often lack exact simulators or objective scores—driving later shifts toward human-preference RLHF and verifiable RLVR.

## Minimal Concrete Example

Trace one **Q-learning update** inside a tiny grid game (discount factor `γ = 0.9`, learning rate `α = 0.5`):

- Agent stands in state `S`, tries action `a = Right`, currently believing `Q(S, Right) = 4.0`.
- Environment returns immediate reward `r = +2` and lands in `S'`, where the best next action has predicted value `max Q(S', a') = 10.0`.
- **Bellman target:** `r + γ × max Q(S', a') = 2 + (0.9 × 10.0) = 11.0`.
- **TD error:** `11.0 − 4.0 = +7.0`.
- **Updated estimate:** `Q(S, Right) ← 4.0 + (0.5 × 7.0) = 7.5`.

Even without knowing the game rules or waiting until episode end, step-by-step backups pull earlier moves toward higher downstream rewards.

## Connections

- [[foundations/bayes-and-symbolic-ai|Bayes, Turing & Symbolic AI]] — Connects Markov chains (1906), Turing's reward-driven "child machine" (1950), and Samuel's checkers self-play (1959).
- [[deep-learning/alexnet-and-gpu-scaling|AlexNet & GPU Compute Scaling]] — Supplies the GPU-trained deep CNN vision backbone used by DQN on raw Atari pixels.
- [[deep-learning/scaling-laws-and-gpt3|Scaling Laws & Few-Shot LLMs (GPT-3)]] — Generalizes AlphaGo Zero's "search + learning beats human priors" moral via *The Bitter Lesson*.
- [[reasoning-loops/rlhf-and-post-training|InstructGPT, RLHF & Alignment]] — Adapts RL policy optimization to align language models using human preference rewards.
- [[reasoning-loops/test-time-compute-and-r1|Test-Time Compute Scaling & DeepSeek-R1]] — Replaces game-rule rewards with verifiable math/code tests (RLVR) to elicit spontaneous reasoning.

## Primary Sources

- Raw source cards: `history-era-guides-and-timeline.md` (Eras 3 & 5 guides, Story 8, and `00_ML_History_Timeline_and_Compute_Dataset`) and `history-deep-learning-papers-2012-2026.md`.
- Key works: Richard Sutton (1988, TD Learning); Christopher Watkins (1989, Q-Learning); Gerald Tesauro (1992, TD-Gammon); Volodymyr Mnih et al. (2013/2015, *Playing Atari with Deep Reinforcement Learning*, DQN); David Silver, Demis Hassabis et al. (2016, *AlphaGo*, *Nature*); David Silver et al. (2017, *AlphaGo Zero*).
