# Market signals

InfeGo's article topics and workloads are chosen from what teams that
run inference in production actually ask for. This page records job
descriptions that confirm (or challenge) that direction.

## Inworld AI — Senior / Lead ML Engineer, Inference (Germany)

- **Posting:** <https://inworld.ai/careers/183e158a-df78-4bcb-a5ee-96ddcb61c306> (seen 2026-11-30)
- **Company:** realtime-AI research lab and inference provider. It
  builds its own speech models and serves more than 10 trillion LLM
  tokens a month.

### What the JD asks for, mapped to InfeGo

| JD asks for | Where InfeGo covers it |
|-------------|------------------------|
| Serving frameworks (vLLM, TRT-LLM) | Article 07 engine shoot-out; `infego bench` runs engines side by side |
| Caching strategies, paged attention | Article 02 (KV cache → PagedAttention) |
| Continuous batching | Article 03 |
| Quantization | Article 04 |
| Speculative decoding | Article 06 |
| Profiling and getting performance out of NVIDIA GPUs | Article 01 roofline, Article 05 attention backends, the benchmark harness |
| Latency, throughput and reliability treated as product features | InfeGo's core idea: "Measured, not guessed" |
| Designing benchmarks and prototypes to answer unclear questions | `benchmark_repo/` and `infego reproduce` |
| Realtime voice and speech | Voice AI workload (ASR → LLM → TTS) in the real-workload track |
| Public deep-dive write-ups and open-source work | The article series itself |

### Takeaway

Almost every acceleration technique listed in the JD is already a
Phase 1 article, and the company's realtime voice focus matches the
voice AI workload. Keep the roadmap as it is.
