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

## Similar companies

Companies working on the same problem as InfeGo (cheaper, faster
inference), even when they take a different route. Use them to sharpen
positioning and look for partnership or benchmark opportunities.

### Distil Labs

- **Links:** <https://distillabs.ai/> · <https://www.linkedin.com/company/distil-labs/> (seen 2026-12-03)
- **Company:** Berlin (Distil Labs GmbH, also lists San Francisco),
  founded 2024, 11–50 employees. Funding not stated publicly.
- **Product:** post-training platform. It turns an agent's traces,
  prompts or a task description into training data, evals and reward
  functions, then distills a teacher LLM into a small task-specific
  open-weight model. The customer owns the model and can self-host it
  (cloud, VPC, on-prem) or let Distil Labs host it.
- **Customers and use cases:** teams building AI agents, including
  voice and chat support and task automation; regulated industries.
  Named customers: Knowunity, Rocketgraph, Octodet.
- **Claims:** 50–90% lower inference cost and lower latency; a banking
  voice agent under 700 ms latency at GPT-5.2's test pass rate for 20x
  lower price; Knowunity reports 68% lower inference cost.

**Relation to InfeGo:** Distil Labs cuts cost by shrinking the *model*;
InfeGo cuts cost by choosing the *engine, config and hardware* that
serve a given model, and proves it with measurements. The two are
complementary: a distilled small model still has to be served well,
and InfeGo can measure it. It also confirms demand for the voice AI
workload and for the distillation backlog article
(`docs/articles/backlog/tensor-train-compression-and-distillation.md`).
