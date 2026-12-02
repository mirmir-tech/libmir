# GPT-OSS-20B BF16

## Model

| Property | Value |
|:---|:---|
| Hugging Face | `unsloth/gpt-oss-20b-BF16` |
| Snapshot | `cc89b3e7fd423253264883a80a4fa5abc619649f` |
| Parameters | 20.9B |
| Architecture | Sparse MoE decoder-only Transformer |
| Checkpoint | BF16 SafeTensors |
| Weight size | 38.96 GiB |
| Routed experts | 32 |
| Active experts | 4 |
| Q heads | 64 |
| KV heads | 8 |
| Head dimension | 64 |
| Attention | Alternating 128-token sliding-window / full |
| Context | 131,072 |

## Matrix

| Property | Value |
|:---|:---|
| Harness | `llama-benchy` `0.4.1.dev1+ge9be34457` |
| Harness revision | `e9be344578cec17745066b220798b80a0d2686d3` |
| PP | 2,048 |
| TG | 128 |
| Concurrency | 1 / 2 / 5 / 10 |
| Depth | 0 / 4,096 / 8,192 / 16,384 / 32,768 / 65,535 / 100,000 |
| Cache | Prefix |
| Latency | API |
| Runs | 1 warm-up + 3 measured |

## CUDA — NVIDIA GX10 (GB10)

| Property | Value |
|:---|:---|
| Machine | NVIDIA GX10 (GB10) |
| Driver | 580.173.02 |
| mirmir | 0.7.0 (2026-12-02) |
| Reference | vLLM 0.29.0 (2026-09-23) |
| K/V cache | BF16 on both engines; mirmir blocks of 16 tokens sized from the memory estimate (the sink-attention runtime keeps its pages) |
| Token budget | mirmir 1,024 / vLLM 2,096 |
| mirmir cells | 52 |
| Reference cells | 52 |

The headline covers the 28 plain and load cells. The 24 reuse cells are left
out: vLLM's prefix cache missed in them, so they compare mirmir's cached
prefixes with vLLM's cold prefills (see below). Over all 52 cells the ratios
would read PP 198.7%, TG 218.5% and TTFT 0.625×, which overstates mirmir's lead.

| Metric | mirmir | vLLM | Ratio | Cell wins |
|:---|---:|---:|---:|---:|
| PP tok/s | 2,733.7 | 2,931.3 | 93.3% | 10/28 |
| TG tok/s | 41.62 | 19.11 | 217.7% | 27/28 |
| TTFT ms | 18,146 | 13,404 | 1.354× | 4/28 |

| Depth | Phase | PP mirmir | PP vLLM | PP % | TG mirmir | TG vLLM | TG % | TTFT mirmir ms | TTFT vLLM ms | TTFT × |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | plain | 3,100.0 | 3,992.2 | 77.7% | 54.31 | 51.29 | 105.9% | 2,173 | 1,560 | 1.393× |
| 4,096 | load | 3,020.5 | 3,948.7 | 76.5% | 53.03 | 44.19 | 120.0% | 4,371 | 2,878 | 1.519× |
| 4,096 | reuse | 2,844.1 | 1,307.0 | 217.6% | 52.57 | 40.22 | 130.7% | 2,352 | 4,166 | 0.565× |
| 8,192 | load | 3,082.0 | 3,760.7 | 82.0% | 51.48 | 35.39 | 145.5% | 8,487 | 5,591 | 1.518× |
| 8,192 | reuse | 2,518.7 | 774.2 | 325.3% | 51.00 | 32.96 | 154.7% | 2,653 | 6,635 | 0.400× |
| 16,384 | load | 2,994.3 | 3,382.0 | 88.5% | 49.15 | 24.45 | 201.0% | 17,387 | 11,563 | 1.504× |
| 16,384 | reuse | 2,242.4 | 372.3 | 602.4% | 48.91 | 22.98 | 212.9% | 2,964 | 13,131 | 0.226× |
| 32,768 | load | 2,736.6 | 2,797.2 | 97.8% | 44.51 | 14.60 | 304.9% | 37,954 | 26,866 | 1.413× |
| 32,768 | reuse | 1,909.1 | 240.3 | 794.5% | 44.40 | 14.10 | 315.0% | 3,462 | 26,323 | 0.132× |
| 65,535 | load | 2,388.3 | 2,064.7 | 115.7% | 24.21 | 7.33 | 330.4% | 80,037 | 71,517 | 1.119× |
| 65,535 | reuse | 1,339.2 | 1,238.0 | 108.2% | 37.34 | 32.59 | 114.6% | 4,789 | 4,881 | 0.981× |
| 100,000 | load | 2,020.4 | 1,605.7 | 125.8% | 27.55 | 4.44 | 620.2% | 152,192 | 139,435 | 1.091× |
| 100,000 | reuse | 1,106.4 | 33.0 | 3357.0% | 32.18 | 4.49 | 717.2% | 5,716 | 139,701 | 0.041× |

Both engines serve ten sequences with prefix caching enabled; every one of the
702 measured responses per engine contains exactly 128 tokens. The vLLM 0.29.0
reference was measured on 2026-09-23 and not repeated. vLLM runs this model on
its Triton attention backend, because its FlashInfer decode kernel for
attention sinks has no build for this GPU, and it reported a prefix cache hit
rate of under 3% throughout: its reuse cells are cold prefills, so the reuse
rows overstate mirmir's lead and the headline leaves them out. The load rows
are the fair comparison: mirmir is at 76–98% of vLLM's prompt processing up to
32,768 tokens of depth and 116–126% at 65,535 and 100,000.

TG is decode speed after each request's first token, so it does not count the
wait for that token. Against mirmir 0.4.0 on the same matrix, PP and TTFT are
within 4% up to 16,384 tokens of depth and TG is 4–7% higher. In the deepest
load cells at concurrency 5 and 10, mirmir 0.7.0 finishes the cohort's prefill
before it decodes: TG rises (100,000 / C5: 5.5 → 39.9 tok/s) while TTFT grows
(185 → 253 s; 100,000 / C10: 395 → 494 s; 65,535 / C5: 117 → 141 s; 32,768 /
C10: 115 → 139 s), so a whole request takes 16–23% longer there than on 0.4.0,
and the 330% and 620% TG ratios at 65,535 and 100,000 measure that ordering
more than a faster decoder. Counting TTFT plus 127 tokens at the measured TG,
a plain or load request takes 15% longer on mirmir than on vLLM (geometric
mean, 25.9 s vs 22.5 s).
