# Tensor-Train Compression + Distillation: Does It Actually Make LLM Inference Faster?

> Status: backlog (Phase 2)

**Question:** If you compress an LLM's weights with a low-rank tensor-train
(TT) decomposition and recover accuracy with knowledge distillation, does
inference get faster on one 16 GB GPU, or do you only get a smaller file?
How does it compare with int4 quantization at the same number of bytes?

**Why it fits InfeGo:** this is a model-level lever next to the
engine-level ones in Phase 1 (batching, quantization, attention backends).
InfeGo does not train models: compression and distillation produce the
student offline, and InfeGo *measures* it and says when it is worth it.
"Measured, not guessed" matters here because parameter count and
wall-clock speed often disagree for TT layers.

## Hypotheses to test

- **Decode should benefit.** Decode is memory-bandwidth bound (see
  article 01's roofline), so fewer weight bytes per token should mean
  more tokens/s.
- **Kernels may eat the gain.** A TT layer is a chain of small
  contractions with low arithmetic intensity and extra kernel launches.
  Engines have no fused TT kernels, so a 4× parameter cut can give no
  speedup at batch 1, or a slowdown at large batch / prefill.
- **Low-rank and quantization stack.** TT cores can themselves be
  quantized; the question is whether the combination beats int4 alone
  at equal accuracy.

## Pipeline

dense teacher → TT-SVD init of selected layers (MLP, attention projections,
embeddings) → distillation fine-tune against teacher logits / hidden states
→ compressed student → `infego bench`

## Experiment design (draft)

- **Model:** a small open model that fits comfortably (e.g. ~1B, Llama/Qwen family).
- **Variants at matched weight bytes:** dense fp16 · int4 (AWQ / GPTQ) ·
  plain SVD low-rank · TT (several ranks) · TT + int8/int4 cores ·
  each with and without distillation.
- **Measured:** prefill and decode latency (p50/p95), tokens/s vs batch
  size, peak memory, per-layer time; accuracy via perplexity and a
  small task suite; distillation cost (GPU-hours on the A5000).
- **Output:** a Pareto plot (accuracy vs tokens/s vs bytes) and a
  rule for when TT is worth it on single-GPU hardware.

## Prior work

### Tensor-train foundations

- Oseledets, *Tensor-Train Decomposition*, SIAM J. Sci. Comput. 2011 —
  [doi:10.1137/090752286](https://doi.org/10.1137/090752286)
- Novikov et al., *Tensorizing Neural Networks*, NeurIPS 2015 —
  [arXiv:1509.06569](https://arxiv.org/abs/1509.06569) (TT-layers for fully-connected weights)
- Yin et al., *TT-Rec: Tensor Train Compression for Deep Learning
  Recommendation Models*, MLSys 2021 —
  [arXiv:2101.11714](https://arxiv.org/abs/2101.11714) (TT embeddings + cache; good systems angle)

### Tensor networks / low-rank for LLMs

- Tomut et al., *CompactifAI: Extreme Compression of LLMs using
  Quantum-Inspired Tensor Networks* —
  [arXiv:2401.14109](https://arxiv.org/abs/2401.14109) (MPO decomposition of attention/MLP + short retraining, combined with quantization)
- Xu et al., *TensorGPT: Efficient Compression of LLMs based on
  Tensor-Train Decomposition* —
  [arXiv:2307.00526](https://arxiv.org/abs/2307.00526) (training-free TT for embeddings)
- Wang et al., *SVD-LLM: Truncation-aware SVD for LLM Compression*,
  ICLR 2025 — [arXiv:2403.07378](https://arxiv.org/abs/2403.07378)
  (strong low-rank baseline; compares against FWSVD / ASVD)
- Yang et al., *LoRETTA: Low-Rank Economic Tensor-Train Adaptation*,
  NAACL 2024 — [arXiv:2402.11417](https://arxiv.org/abs/2402.11417)
  (TT for fine-tuning, not inference, but reusable tooling)

### Low-rank KV cache (same idea, applied to memory traffic)

- DeepSeek-AI, *DeepSeek-V2* (Multi-head Latent Attention) —
  [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
- Chang et al., *Palu: KV-Cache Compression with Low-Rank Projection*,
  ICLR 2025 — [arXiv:2407.21118](https://arxiv.org/abs/2407.21118)

### Distillation

- Hinton et al., *Distilling the Knowledge in a Neural Network* —
  [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
- Muralidharan et al., *Compact Language Models via Pruning and
  Knowledge Distillation* (Minitron), NeurIPS 2024 —
  [arXiv:2407.14679](https://arxiv.org/abs/2407.14679) (compress then distill from the original model; closest recipe)

### Quantization baselines (from article 04)

- AWQ — [arXiv:2306.00978](https://arxiv.org/abs/2306.00978)
- GPTQ — [arXiv:2210.17323](https://arxiv.org/abs/2210.17323)

### Tooling

- [TensorLy](https://tensorly.org) (TT / tensor decompositions in PyTorch)
- [tntorch](https://github.com/rballester/tntorch)

## Open questions

- Which layers carry the speedup (MLP vs attention vs embeddings)?
- Is a fused TT kernel (Triton) needed to see any wall-clock gain, and
  is it in scope?
- Can InfeGo's planner recommend "use a TT-compressed student" from
  benchmark data alone, or does it need accuracy data per model?
