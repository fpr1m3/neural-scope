# Source Card: Neural Scope Codebase Reference

- **Repository:** `fpr1m3/neural-scope` (this workspace)
- **Core Backend Modules:**
  - `neural_scope/hooks.py` — PyTorch forward hooks capturing MLP, residual, MoE router entropy/turnover, `LoopSchedule` visit mappings, EMA Delta Z-score baselines, and Coda/Logit Lens projections.
  - `neural_scope/engine.py` — `PyTorchInferenceEngine`, `DemoInferenceEngine`, `DemoMoEInferenceEngine`, `DemoLoopMoEInferenceEngine`, and tiny in-memory verification models.
  - `neural_scope/quant_moe.py` — `NF4Experts3D` and `enable_bnb_4bit_fused_moe()` for bitsandbytes 4-bit NF4 quantization of fused 3D MoE expert tensors in `transformers >= 5.0`.
  - `neural_scope/sae.py` — Universal SAE loader (`JumpReLU`, `ReLU`, `TopK`, `BatchTopK`, Toy, Demo), Neuronpedia label cache, and `SAESteeringManager` concept-level causal steering.
  - `neural_scope/steering.py` — Thread-safe `SteeringSnapshot` / `SteeringManager` for live `excite`, `suppress`, and `ablate` neuron brush interventions.
  - `neural_scope/topology.py` — Bijective cortical/topographic neuron sorting (`Index`, `Weights` Procrustes-aligned PCA, and live `Co-Act` clustering).
  - `neural_scope/protocol.py` — Binary `NSCP` WebSocket frame packing (`uint8` quantized activations, attention weights, and MoE router probabilities).
- **Documentation:** `docs/README.md`, `docs/moe-routing.md`, `docs/neuron-matrix.md`, `docs/logit-lens.md`, `docs/sae-features.md`, `docs/attention-arcs.md`, `docs/inspector-and-workflows.md`, `docs/colab-and-models.md`.
