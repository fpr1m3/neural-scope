---
tags: deep-learning, diffusion, alphafold2, generative-ai, ai-for-science
---

# Diffusion Models & AlphaFold 2

Adversarial generators struggled to stay stable, while 3D protein folding resisted biology for decades. Iterative denoising stabilized image synthesis, and attention geometry solved protein folding.

## Core Principle

Between 2020 and 2024, Transformers and iterative denoising jumped out of text into images, video, and structural biology—showing that simple, stable neural objectives beat fragile specialized hacks across modalities.

- **Denoising Diffusion (DDPM, Ho, Jain & Abbeel, 2020):** Instead of pitting two fragile GAN networks against each other as forger and detective, diffusion adds gradual *Gaussian noise (bell-curve random static added step by step)* to training images until only pure static remains—then trains one network (`35.7M` params, `10^19.8` FLOPs on TPU v3-8) to reverse one tiny noise step at a time. **Stable Diffusion** (2022; LAION-5B dataset) compressed this process into latent space, unlocking open-weight image generation on consumer GPUs alongside DALL-E 2 and Midjourney.
- **Vision Transformers (ViT, Dosovitskiy et al., 2020):** Chopped images into `16×16` patches and fed them as tokens into a nearly unmodified text Transformer (`632M` params, `10^21.2` FLOPs, JFT-300M), proving convolutions were not strictly required once pretraining data scaled.
- **AlphaFold 2 (Jumper, Hassabis et al., DeepMind, 2020–2021):** Solved biology's 50-year protein-folding grand challenge at CASP14 (`93M` params, `10^21` FLOPs, `128` TPU v3 cores, trained on `~170k` PDB structures plus metagenomics; predicted **`200M+` structures**). It fused *multiple sequence alignments (comparing related species' amino-acid mutations)* with an attention-based **Evoformer** and an *equivariant 3D structure module (geometry predictions rotating cleanly with coordinates)*. Hassabis, Jumper, and David Baker won the **2024 Nobel Prize in Chemistry**—announced within 24 hours of Hopfield and Hinton's Physics Nobel.
- **Convergence in AlphaFold 3 (2024):** Merged **both** breakthroughs, using diffusion-based biomolecular prediction to model protein, DNA, RNA, and ligand complexes together.

In systems intuition, diffusion resembles iterative error-correction scrubbing channel noise packet-by-packet until the clean payload re-emerges, while AlphaFold 2 reads evolutionary mutation logs like distributed system diffs showing which distant residues co-change to stay physically locked in 3D.

## What Breaks (Failure Modes & Tradeoffs)

- **GAN training instability (2014–2020):** Adversarial minimax games oscillated, dropped output diversity (mode collapse), and broke unpredictably with hyperparameter tweaks—problems diffusion avoided by reducing training to plain step-wise noise prediction.
- **Sequential denoising latency:** Generating one image by reversing dozens to hundreds of noise steps takes many sequential forward passes—far slower than single-pass networks unless compressed into latent space (Stable Diffusion) or distilled.
- **ViT data hunger:** Lacking CNN spatial priors like weight sharing, Vision Transformers underperform ResNets on small datasets; they only overtake CNNs when fed massive corpora such as JFT-300M.
- **Single-chain limits of AlphaFold 2:** AlphaFold 2 excelled at folding individual protein chains from evolutionary sequence history, requiring AlphaFold 3's diffusion architecture to generalize cleanly across multi-molecule DNA, RNA, and drug-ligand complexes.

## Minimal Concrete Example

Trace a toy **3-step scalar diffusion loop** on one pixel brightness value `x₀ = 100`:

- **Forward corruption (adding noise `ε` step by step):**
  - Step 1 (`ε₁ = +20`): `x₁ = 100 + 20 = 120`
  - Step 2 (`ε₂ = -35`): `x₂ = 120 − 35 = 85`
  - Step 3 (`ε₃ = +45`): `x₃ = 85 + 45 = 130` (noisy signal)
- **Reverse generation (learned denoiser predicts `ε̂` and subtracts it):**
  - Given `x₃ = 130`, model predicts `ε̂₃ = +44` → `130 − 44 = 86`
  - Given `86`, model predicts `ε̂₂ = -34` → `86 − (-34) = 120`
  - Given `120`, model predicts `ε̂₁ = +21` → `120 − 21 = 99` (recovered within **`1`** unit of `x₀ = 100`!)

Real image and molecular diffusion runs this exact tiny-correction loop across thousands or millions of coordinates simultaneously.

## Connections

- [[deep-learning/alexnet-and-gpu-scaling|AlexNet & GPU Compute Scaling]] — Traces GANs (2014) and GPU/TPU scaling that made image generation and scientific deep learning possible.
- [[deep-learning/deep-rl-dqn-and-alphago|Deep RL: DQN & AlphaGo]] — Documents DeepMind's earlier game milestones before pivoting neural + attention mastery to biology.
- [[transformers/attention-is-all-you-need|Attention Is All You Need (2017)]] — Supplies the attention blocks adapted inside both ViT image patches and AlphaFold 2's Evoformer.
- [[memory-loops/diffusion-llms|Diffusion LLMs (LLaDA & DiffusionGemma)]] — Applies iterative denoising from continuous image pixels directly onto discrete language tokens.
- [[deep-learning/scaling-laws-and-gpt3|Scaling Laws & Few-Shot LLMs (GPT-3)]] — Shows how the same compute-scaling curve lifted non-text modalities alongside LLMs.

## Primary Sources

- Raw source cards: `history-era-guides-and-timeline.md` (Era 6–7 guides, Story 8, and `00_ML_History_Timeline_and_Compute_Dataset`) and `history-deep-learning-papers-2012-2026.md`.
- Key works: Ian Goodfellow et al. (2014, GANs); Jonathan Ho, Ajay Jain & Pieter Abbeel (2020, *Denoising Diffusion Probabilistic Models*, DDPM); Alexey Dosovitskiy et al. (2020, ViT); John Jumper, Demis Hassabis et al. (2021, *AlphaFold 2*, *Nature*); CompVis / Stability AI (2022, Stable Diffusion); Google DeepMind (2024, AlphaFold 3).
