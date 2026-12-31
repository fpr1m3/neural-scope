---
tags: deep-learning, alexnet, gpu, cuda, scaling
---

# AlexNet & GPU Compute Scaling

In 2012, two gaming GPUs trained an eight-layer CNN that crushed decades of hand-engineered vision features. Deep learning won by fusing end-to-end scale, ReLU gradients, dropout, and parallel GPU matrix math.

## Core Principle

Almost none of deep learning's core algorithms were brand new in 2012; the breakthrough rule was uniting **end-to-end deep hierarchy** (raw pixels straight to class labels) with **massive labeled data** and **massively parallel matrix silicon**.

- **AlexNet (ILSVRC 2012):** University of Toronto researchers Alex Krizhevsky, Ilya Sutskever, and Geoffrey Hinton trained an 8-layer CNN (`60M` parameters, `10^17.7` training FLOPs) for six days on just **two NVIDIA GTX 580 gaming GPUs** in Krizhevsky's bedroom using CUDA kernels.
- **Three Key Training Tricks:**
  - *ReLU (`max(0, x)`) (passes positive values, zeroes negatives)* replaced smooth saturating sigmoids so gradients stayed steep during backpropagation—speeding up training roughly **6×**.
  - *Dropout (randomly silencing half of neurons each step)* prevented `60M` parameters from co-adapting and memorizing training photos.
  - *Data augmentation (random crops and horizontal flips)* expanded the effective diversity of `1.2M` ImageNet training images without extra human labeling.
- **The Deep Representation Wave (2013–2016):** Once ImageNet fell, end-to-end neural nets swept adjacent fields: **Word2Vec** (Mikolov et al., 2013; `30M` params, `100B` Google News words, `king − man + woman ≈ queen`), **GANs** (Goodfellow et al., 2014; generator-vs-discriminator minimax game), **Seq2Seq + Bahdanau Attention** (2014; dynamic source alignment replacing fixed translation bottlenecks), and Google's custom **TPU v1** (Jouppi et al., 2016; 28nm *systolic array (hardware grid streaming matrix multiplications)* ASIC outperforming general CPUs/GPUs by an order of magnitude on neural math).

In systems terms, running CNNs on CUDA GPUs and TPUs mirrored hardware-offloading TLS onto AES-NI silicon: an algorithm that looked impractical on serial CPUs suddenly cleared the throughput threshold that unlocks real-world dominance.

## What Breaks (Failure Modes & Tradeoffs)

- **The 10.9-point shockwave:** At ILSVRC 2012, the runner-up hand-engineered vision pipeline scored **26.2% top-5 error** on `1.2M` ImageNet photos. AlexNet hit **15.3%**—wiping out decades of hand-crafted SIFT/HOG feature pipelines virtually overnight. Google quickly acquired Hinton's three-person startup.
- **Orders-of-magnitude compute jump:** Moving from LeNet-5 (1998; `60k` params, `10^9` FLOPs) to AlexNet (2012; `60M` params, `10^17.7` FLOPs) required **`1,000×` more parameters** and roughly **`500 million×` more training FLOPs** (`10^8.7`).
- **Memory splits & overfitting risk:** A single GTX 580 lacked VRAM to hold the full network, forcing Krizhevsky to split convolutions across two GPUs via hand-tuned CUDA code. Without dropout and augmentation, `60M` parameters rapidly overfit `1.2M` labeled images.
- **Depth ceiling ahead:** Even with ReLU and GPUs, naively stacking CNNs beyond ~20 layers soon degraded *training* accuracy—setting up the need for residual skip connections.

## Minimal Concrete Example

Compare backward gradient survival through **4 stacked layers** when each neuron's pre-activation is `z = 4.0`:

- **Sigmoid activation:** slope `σ'(4.0) = σ(4.0) × (1 − σ(4.0)) ≈ 0.0177`.
  - After 4 layers: `0.0177^4 ≈ 9.8 × 10^-8` — the gradient shrinks by roughly **`10 million×`** before reaching early layers.
- **ReLU activation (`max(0, z)`):** slope at `z = 4.0` is exactly `1.0`.
  - After 4 layers: `1.0^4 = 1.0` — the gradient flows straight back **undiminished**.

**Tradeoff:** For negative inputs (`z < 0`), ReLU's slope is exactly `0.0`, muting that unit for the current example—which still beat global saturation across positive features.

## Connections

- [[foundations/cnns-lenet-and-imagenet|CNNs, LeNet & ImageNet]] — Documents the LeNet architecture, CUDA (2006), and ImageNet (2009) catalysts that converged in AlexNet.
- [[deep-learning/residual-networks|Residual Networks (ResNet)]] — Breaks past the ~20-layer degradation ceiling that emerged right after AlexNet.
- [[deep-learning/deep-rl-dqn-and-alphago|Deep RL: DQN & AlphaGo]] — Applies deep GPU-trained CNNs directly to Atari pixels and Go board evaluation.
- [[deep-learning/scaling-laws-and-gpt3|Scaling Laws & Few-Shot LLMs (GPT-3)]] — Formalizes the compute-scaling ethos that Sutskever and Hinton championed after 2012.
- [[transformers/attention-is-all-you-need|Attention Is All You Need (2017)]] — Replaces sequential RNNs with parallel matrix ops built specifically to saturate modern GPUs and TPUs.

## Primary Sources

- Raw source cards: `history-era-guides-and-timeline.md` (Era 5 guide, Story 7, and `00_ML_History_Timeline_and_Compute_Dataset`) and `history-deep-learning-papers-2012-2026.md`.
- Key works: Alex Krizhevsky, Ilya Sutskever & Geoffrey Hinton (2012, *ImageNet Classification with Deep Convolutional Neural Networks*); Tomas Mikolov et al. (2013, Word2Vec); Ian Goodfellow et al. (2014, GANs); Bahdanau, Cho & Bengio (2014, Attention); LeCun, Bengio & Hinton (2015, *Deep Learning*, *Nature*); Norm Jouppi et al. (2016, TPU v1); Jaime Sevilla et al. (2022, Epoch AI Compute Trends).
