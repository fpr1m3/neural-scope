---
tags: foundations, cnn, computer-vision, imagenet, cuda
---

# CNNs, LeNet & ImageNet

Raw images defeat flat classifiers because pixel shifts change every coordinate. Convolutional networks share small local filters across space, and CUDA plus ImageNet finally supplied the compute and data to scale them.

## Core Principle

A **Convolutional Neural Network (CNN)** exploits image geometry by scanning tiny learned filters across every position, keeping parameter count small and detecting features regardless of where an object sits.

- **Weight Sharing & Pooling:** Instead of wiring a unique weight to every pixel position, *weight sharing (reusing one small filter across positions)* scans edge and texture detectors everywhere. Alternating *pooling (shrinking local patches for shift tolerance)* builds hierarchical representations—edges, then parts, then whole objects.
- **Neocognitron to LeNet (1980–1998):** Kunihiko Fukushima's **Neocognitron** (1980, `~10,000` params, `10^7` FLOPs) borrowed Hubel-Wiesel visual-cortex insights to alternate feature-extracting S-cells and pooling C-cells. In 1989 at AT&T Bell Labs, Yann LeCun united Fukushima's hierarchy with backpropagation in **LeNet-1** (`~9,000` params, `10^8.5` FLOPs) to read handwritten US Postal Service ZIP codes. Scaled to **LeNet-5** (1998; LeCun, Bottou, Bengio & Haffner; `~60,000` params, `10^9` FLOPs), CNNs read over **10% of all US bank checks** and introduced the **70,000-image MNIST** benchmark.
- **Hardware Catalyst — NVIDIA CUDA (2006):** Ian Buck and NVIDIA opened consumer 3D gaming cards (GeForce 8800 GTX) to general matrix math via *SIMT (many parallel threads running one instruction)*—turning cheap GPUs into deep-learning engines.
- **Data Catalyst — ImageNet (2009):** Fei-Fei Li, Jia Deng, Kai Li, and collaborators crowdsourced **ImageNet** via Amazon Mechanical Turk and WordNet: **>14 million labeled images** across **>20,000 categories**. Its annual competition (ILSVRC, launched 2010) exposed how badly algorithms were starving on tiny datasets.

In systems/security intuition, sliding a shared `3×3` filter over an image is like running one stateless packet-signature scanner at every payload offset—far leaner and more position-tolerant than memorizing a separate rule for every byte index.

## What Breaks (Failure Modes & Tradeoffs)

- **Flat networks blow up on raw pixels:** Flattening even a modest photograph into a standard dense layer explodes parameter counts and treats the same object shifted by one pixel as an unrelated input pattern.
- **Hand-crafted vision hit a ceiling:** Across ILSVRC 2010–2011, traditional pipelines combining SIFT/HOG descriptors with statistical classifiers stalled near **25–28% top-5 error**.
- **Skepticism toward dataset scale:** When Fei-Fei Li proposed crowdsourcing `14M` photos, peers dismissed data collection as a distraction from better mathematical features—delaying recognition that algorithms needed orders of magnitude more labeled variety.
- **Compute gap kept CNNs in a niche:** Even after LeNet-5 succeeded on `28×28` bank-check digits in 1998, Silicon Graphics workstations (`10^9` FLOPs) could not train deep CNNs on high-resolution natural photos. CNNs waited 14 years for CUDA (2006) and ImageNet (2009) to converge.

## Minimal Concrete Example

Compare weights needed for **one output feature map** of size `24×24` (`576` spatial cells) built from a `28×28` (`784`-pixel) grayscale digit image (MNIST size):

- **Flat fully connected layer:** `784 inputs × 576 outputs = 451,584` weights (excluding biases).
- **Shared `5×5` convolutional filter (stride 1, no padding → `24×24` output):** `5 × 5 = 25` weights + `1` bias = **`26` parameters**.

That single architectural prior cuts parameter count by **`17,369×`** (`451,584 / 26`)—letting a tiny 1989–1998 workstation generalize from limited handwritten mail samples without overfitting.

## Connections

- [[foundations/backpropagation-and-gradient-descent|Backpropagation & Gradient Descent]] — Supplies the reverse-mode gradient rule that turned Fukushima's Neocognitron into trainable LeNet-1.
- [[foundations/svms-kernels-and-ensembles|SVMs, Kernels & Random Forests]] — Explains the SIFT/HOG statistical vision paradigm that dominated academia while LeNet ran in banking.
- [[deep-learning/alexnet-and-gpu-scaling|AlexNet & GPU Compute Scaling]] — Fuses LeNet's architecture with CUDA and ImageNet to shatter ILSVRC in 2012.
- [[deep-learning/residual-networks|Residual Networks (ResNet)]] — Solves the optimization breakdown when CNNs stack beyond 20 layers.
- [[transformers/attention-is-all-you-need|Attention Is All You Need (2017)]] — Contrasts local spatial weight sharing against global pairwise self-attention (later applied to image patches in ViT).

## Primary Sources

- Raw source cards: `history-era-guides-and-timeline.md` (Eras 3–4 guides, Stories 5 & 7, and `00_ML_History_Timeline_and_Compute_Dataset`) and `history-landmark-papers-1950-2011.md`.
- Key works: Kunihiko Fukushima (1980, Neocognitron); Yann LeCun et al. (1989, LeNet-1 USPS ZIP codes); LeCun, Bottou, Bengio & Haffner (1998, *Gradient-Based Learning Applied to Document Recognition*, LeNet-5 & MNIST); Deng, Dong, Socher, Li et al. (2009, *ImageNet: A Large-Scale Hierarchical Image Database*).
