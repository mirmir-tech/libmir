# Qwen3-4B BF16

## Model

| Property | Value |
|:---|:---|
| Hugging Face | `Qwen/Qwen3-4B` |
| Snapshot | `1cfa9a7208912126459214e8b04321603b3df60c` |
| Parameters | 4B |
| Architecture | Dense decoder-only Transformer |
| Checkpoint | BF16 SafeTensors |
| Weight size | 7.49 GiB |
| Layers | 36 |
| Hidden size | 2,560 |
| SwiGLU size | 9,728 |
| Q heads | 32 |
| KV heads | 8 |
| Head dimension | 128 |
| Context | 40,960 |

## Matrix

| Property | Value |
|:---|:---|
| Harness | `llama-benchy` `0.4.1.dev1+ge9be34457` |
| Harness revision | `e9be344578cec17745066b220798b80a0d2686d3` |
| PP | 2,048 |
| TG | 128 |
| Concurrency | 1 / 2 / 5 / 10 |
| Depth | 0 / 4,096 / 8,192 / 16,384 / 32,768 |
| Cache | Prefix |
| Latency | API |
| Runs | 1 warm-up + 3 measured |

## CUDA — NVIDIA GX10 (GB10)

| Property | Value |
|:---|:---|
| Machine | NVIDIA GX10 (GB10) |
| Driver | 580.173.02 |
| mirmir | 0.4.0 (2026-09-24) |
| Reference | vLLM 0.29.0 |
| K/V cache | BF16 on both engines; mirmir blocks of 16 tokens sized from the memory estimate (the graph runtime keeps its pages) |
| Token budget | mirmir 1,024 / vLLM 2,096 |
| mirmir cells | 36 |
| Reference cells | 36 |

| Metric | mirmir | vLLM | Ratio | Cell wins |
|:---|---:|---:|---:|---:|
| PP tok/s | 4,538.6 | 4,782.4 | 94.9% | 6/36 |
| TG tok/s | 34.14 | 32.84 | 103.9% | 26/36 |
| TTFT ms | 2,424 | 2,015 | 1.203× | 1/36 |

| Depth | Phase | PP mirmir | PP vLLM | PP % | TG mirmir | TG vLLM | TG % | TTFT mirmir ms | TTFT vLLM ms | TTFT × |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | plain | 7,881.7 | 8,234.5 | 95.7% | 66.26 | 62.07 | 106.7% | 695 | 561 | 1.239× |
| 4,096 | load | 7,273.8 | 7,697.6 | 94.5% | 53.83 | 50.66 | 106.3% | 1,422 | 1,195 | 1.189× |
| 4,096 | reuse | 5,426.4 | 6,209.3 | 87.4% | 53.01 | 50.03 | 105.9% | 1,007 | 735 | 1.369× |
| 8,192 | load | 6,464.1 | 6,629.2 | 97.5% | 38.20 | 36.96 | 103.4% | 2,974 | 2,729 | 1.090× |
| 8,192 | reuse | 4,306.1 | 4,918.5 | 87.5% | 44.25 | 42.22 | 104.8% | 1,267 | 924 | 1.372× |
| 16,384 | load | 4,980.2 | 5,071.7 | 98.2% | 23.01 | 23.03 | 99.9% | 7,299 | 6,949 | 1.050× |
| 16,384 | reuse | 3,048.7 | 3,311.8 | 92.1% | 33.44 | 32.10 | 104.1% | 1,776 | 1,335 | 1.331× |
| 32,768 | load | 3,360.2 | 3,220.1 | 104.4% | 11.48 | 11.32 | 101.5% | 20,962 | 20,847 | 1.006× |
| 32,768 | reuse | 1,849.5 | 1,885.4 | 98.1% | 22.30 | 21.65 | 103.0% | 2,839 | 2,274 | 1.248× |

Both engines serve ten sequences with prefix caching enabled; every one of the
486 measured responses per engine contains exactly 128 tokens. The graph
runtime now completes prefill rows in arrival order and runs decode rows in
the same packed forward as prefill chunks (AD-031), as vLLM does: first
tokens arrive request by request instead of for the whole cohort at once, so
TTFT fell from 1.70× to 1.20× of vLLM and prompt processing rose from 86% to
95%. Decode now overlaps other requests' prefill, which lowers the aggregate
decode rate at concurrency (the table published earlier the same day showed
TG at 133% of vLLM with every request waiting for the slowest prefill);
estimated request completion time is shorter in every measured cell. mirmir
matches vLLM on load rows (95–104% PP) and trails on reuse prompt processing
(87–98%). A CUDA prefill wave holds every admitted row (AD-030).

## Metal — Apple M5 Pro, 64 GiB

| Property | Value |
|:---|:---|
| Machine | Apple M5 Pro |
| Memory | 64 GiB unified |
| macOS | 27.2.1 |
| mirmir | 0.7 candidate (libmir `7cf4a42`, 2026-12-01), MLX 0.32.4 |
| Reference | MLX-LM 0.32.2, MLX 0.32.4 |
| mirmir cells | 36 |
| Reference cells | 28 |

| Metric | mirmir | MLX-LM | Ratio | Cell wins |
|:---|---:|---:|---:|---:|
| PP tok/s | 1,841.5 | 1,738.0 | 106.0% | 21/28 |
| TG tok/s | 55.33 | 54.67 | 101.2% | 18/28 |
| TTFT ms | 5,583 | 5,846 | 0.955× | 21/28 |

| Depth | Phase | C | PP mirmir | PP MLX | PP % | TG mirmir | TG MLX | TG % | TTFT mirmir ms | TTFT MLX ms | TTFT × |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | plain | 1 | 2,896.9 | 2,694.8 | 107.5% | 31.71 | 31.74 | 99.9% | 741 | 772 | 0.960× |
| 0 | plain | 2 | 2,896.6 | 2,814.8 | 102.9% | 60.37 | 60.02 | 100.6% | 1,420 | 1,461 | 0.972× |
| 0 | plain | 5 | 2,907.3 | 2,715.3 | 107.1% | 130.08 | 132.91 | 97.9% | 3,536 | 3,792 | 0.932× |
| 0 | plain | 10 | 2,575.3 | 2,448.3 | 105.2% | 213.55 | 208.54 | 102.4% | 7,990 | 8,210 | 0.973× |
| 4,096 | load | 1 | 2,887.6 | 2,595.6 | 111.2% | 30.16 | 30.26 | 99.7% | 1,456 | 1,592 | 0.915× |
| 4,096 | load | 2 | 2,742.6 | 2,331.5 | 117.6% | 55.40 | 55.63 | 99.6% | 2,998 | 3,532 | 0.849× |
| 4,096 | load | 5 | 2,499.7 | 2,356.5 | 106.1% | 114.08 | 103.42 | 110.3% | 8,222 | 8,744 | 0.940× |
| 4,096 | load | 10 | 2,346.5 | 2,260.2 | 103.8% | 170.57 | 163.39 | 104.4% | 17,529 | 17,727 | 0.989× |
| 4,096 | reuse | 1 | 2,183.5 | 2,004.5 | 108.9% | 29.12 | 29.09 | 100.1% | 972 | 1,031 | 0.943× |
| 4,096 | reuse | 2 | 2,066.5 | 1,843.7 | 112.1% | 52.55 | 52.83 | 99.5% | 1,982 | 2,222 | 0.892× |
| 4,096 | reuse | 5 | 1,821.6 | 1,911.9 | 95.3% | 101.32 | 103.26 | 98.1% | 5,622 | 5,362 | 1.048× |
| 4,096 | reuse | 10 | 1,768.0 | 1,918.8 | 92.1% | 141.32 | 139.33 | 101.4% | 11,588 | 10,336 | 1.121× |
| 8,192 | load | 1 | 2,581.9 | 2,270.7 | 113.7% | 28.04 | 27.92 | 100.4% | 3,216 | 3,630 | 0.886× |
| 8,192 | load | 2 | 2,400.5 | 1,958.9 | 122.5% | 49.96 | 49.93 | 100.1% | 6,839 | 8,379 | 0.816× |
| 8,192 | load | 5 | 2,193.7 | 2,064.3 | 106.3% | 92.15 | 91.30 | 100.9% | 18,705 | 19,896 | 0.940× |
| 8,192 | load | 10 | 2,164.7 | 1,875.5 | 115.4% | 102.00 | 82.39 | 123.8% | 37,475 | 39,646 | 0.945× |
| 8,192 | reuse | 1 | 1,695.2 | 1,541.7 | 110.0% | 27.08 | 26.99 | 100.3% | 1,248 | 1,341 | 0.931× |
| 8,192 | reuse | 2 | 1,600.6 | 1,424.0 | 112.4% | 47.26 | 47.30 | 99.9% | 2,560 | 2,876 | 0.890× |
| 8,192 | reuse | 5 | 1,356.5 | 1,465.4 | 92.6% | 80.93 | 83.20 | 97.3% | 7,551 | 6,994 | 1.080× |
| 8,192 | reuse | 10 | 1,364.8 | 1,455.6 | 93.8% | 102.31 | 100.66 | 101.6% | 15,010 | 13,569 | 1.106× |
| 16,384 | load | 1 | 1,842.3 | 1,605.8 | 114.7% | 24.98 | 24.35 | 102.6% | 8,943 | 10,249 | 0.873× |
| 16,384 | load | 2 | 1,820.1 | 1,628.4 | 111.8% | 41.12 | 40.60 | 101.3% | 18,023 | 20,147 | 0.895× |
| 16,384 | load | 5 | 1,731.1 | 1,606.7 | 107.7% | 53.77 | 63.79 | 84.3% | 47,014 | 51,036 | 0.921× |
| 16,384 | load | 10 | 1,416.2 | OOM | – | 33.67 | OOM | – | 88,782 | OOM | – |
| 16,384 | reuse | 1 | 968.6 | 999.2 | 96.9% | 24.21 | 23.50 | 103.0% | 2,159 | 2,060 | 1.048× |
| 16,384 | reuse | 2 | 997.6 | 991.4 | 100.6% | 39.40 | 39.01 | 101.0% | 4,106 | 4,132 | 0.994× |
| 16,384 | reuse | 5 | 948.0 | 997.7 | 95.0% | 56.02 | 59.47 | 94.2% | 10,821 | 10,263 | 1.054× |
| 16,384 | reuse | 10 | 335.0 | OOM | – | 22.91 | OOM | – | 24,972 | OOM | – |
| 32,768 | load | 1 | 1,304.7 | 1,104.5 | 118.1% | 20.37 | 19.04 | 107.0% | 25,176 | 29,693 | 0.848× |
| 32,768 | load | 2 | 1,277.9 | OOM | – | 30.26 | OOM | – | 51,310 | OOM | – |
| 32,768 | load | 5 | 1,113.8 | OOM | – | 12.85 | OOM | – | 113,034 | OOM | – |
| 32,768 | load | 10 | 1,081.4 | OOM | – | 6.14 | OOM | – | 190,291 | OOM | – |
| 32,768 | reuse | 1 | 611.0 | 645.8 | 94.6% | 19.96 | 18.59 | 107.4% | 3,411 | 3,182 | 1.072× |
| 32,768 | reuse | 2 | 603.3 | OOM | – | 27.55 | OOM | – | 6,816 | OOM | – |
| 32,768 | reuse | 5 | 114.1 | OOM | – | 12.46 | OOM | – | 54,438 | OOM | – |
| 32,768 | reuse | 10 | 83.1 | OOM | – | 5.46 | OOM | – | 119,948 | OOM | – |

OOM marks cells where MLX-LM's server stopped with `[METAL] Command buffer
execution failed: Insufficient Memory` (`generation thread died`); a second
run on 2026-11-16 failed the same way. mirmir completed them on the same
machine. They are left out of the ratios above, which cover only cells both
engines finished (8 of 36 cells have no MLX-LM result).
