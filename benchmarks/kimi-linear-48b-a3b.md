# Kimi Linear 48B-A3B Instruct

## Model

| Property | Value |
|:---|:---|
| Hugging Face | `moonshotai/Kimi-Linear-48B-A3B-Instruct` |
| Snapshot | `e1df551a447157d4658b573f9a695d57658590e9` |
| Parameters | 48B total, 3B active |
| Architecture | Hybrid MoE: Kimi Delta Attention (KDA) and latent attention (MLA) |
| Checkpoint | BF16 SafeTensors, 20 shards |
| Weight size | 91.50 GiB |
| Layers | 27: 20 KDA, 7 MLA |
| MLA | 32 heads, 512-wide latent, 128-wide keys and values, no rotary embedding |
| KDA | 32 heads, 128-wide keys and values |
| Routed experts | 256, 8 active, 1 shared |
| Hidden size | 2,304 |
| Context | 1,048,576 |

## Matrix

| Property | Value |
|:---|:---|
| Harness | `llama-benchy` `0.4.1.dev1+ge9be34457` |
| Harness revision | `e9be344578cec17745066b220798b80a0d2686d3` |
| PP | 2,048 |
| TG | Exactly 128 (`min_tokens` and `ignore_eos`) |
| Concurrency | 1 / 2 / 5 / 10 |
| Depth | 0 / 4,096 / 8,192 / 16,384 / 32,768 / 65,535 / 100,000 |
| Cache | Prefix |
| Latency | API |
| Runs | 1 warm-up + 3 measured |

## CUDA — NVIDIA GX10 (GB10)

| Property | Value |
|:---|:---|
| Machine | NVIDIA GX10 (GB10), 121 GiB unified memory |
| Driver | 580.173.02 |
| mirmir | 0.7.0 with libmir `ff192ca4` (2026-12-05) |
| Reference | vLLM 0.31.0 |
| K/V cache | BF16 on both engines; mirmir 64,512 blocks of 16 tokens (1,032,192 tokens, set explicitly), vLLM 1,216,348 tokens at 85% memory utilization |
| Token budget | 2,096 on both engines |
| mirmir cells | 52 |
| Reference cells | 52 |

| Metric | mirmir | vLLM | Ratio | Cell wins |
|:---|---:|---:|---:|---:|
| PP tok/s | 2,182.9 | 1,921.5 | 113.6% | 40/52 |
| TG tok/s | 26.47 | 24.40 | 108.5% | 34/52 |
| TTFT ms | 6,476 | 7,209 | 0.898× | 37/52 |

| Depth | Phase | PP mirmir | PP vLLM | PP % | TG mirmir | TG vLLM | TG % | TTFT mirmir ms | TTFT vLLM ms | TTFT × |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | plain | 3,106.5 | 2,459.7 | 126.3% | 44.72 | 42.40 | 105.5% | 1,474 | 2,037 | 0.724× |
| 4,096 | load | 2,937.9 | 2,496.2 | 117.7% | 41.76 | 35.01 | 119.3% | 3,384 | 3,669 | 0.922× |
| 4,096 | reuse | 2,486.2 | 1,907.5 | 130.3% | 43.65 | 38.66 | 112.9% | 1,944 | 2,409 | 0.807× |
| 8,192 | load | 2,915.9 | 2,705.9 | 107.8% | 32.98 | 28.80 | 114.5% | 6,565 | 6,757 | 0.972× |
| 8,192 | reuse | 2,380.2 | 1,752.6 | 135.8% | 43.02 | 37.74 | 114.0% | 2,001 | 2,621 | 0.763× |
| 16,384 | load | 2,818.8 | 2,763.4 | 102.0% | 23.52 | 21.61 | 108.9% | 13,275 | 13,218 | 1.004× |
| 16,384 | reuse | 2,118.8 | 1,515.8 | 139.8% | 41.27 | 36.08 | 114.4% | 2,234 | 3,030 | 0.737× |
| 32,768 | load | 2,574.5 | 2,605.6 | 98.8% | 14.99 | 14.45 | 103.7% | 28,668 | 28,203 | 1.016× |
| 32,768 | reuse | 1,792.2 | 1,516.0 | 118.2% | 38.67 | 35.25 | 109.7% | 2,638 | 3,035 | 0.869× |
| 65,535 | load | 2,175.3 | 2,275.3 | 95.6% | 8.44 | 8.39 | 100.5% | 67,505 | 64,124 | 1.053× |
| 65,535 | reuse | 1,355.9 | 1,182.2 | 114.7% | 34.01 | 31.87 | 106.7% | 3,475 | 3,890 | 0.893× |
| 100,000 | load | 1,868.0 | 2,002.8 | 93.3% | 5.53 | 5.62 | 98.4% | 119,587 | 111,331 | 1.074× |
| 100,000 | reuse | 1,068.8 | 983.0 | 108.7% | 30.39 | 29.14 | 104.3% | 4,400 | 4,680 | 0.940× |

Both engines serve ten sequences with prefix caching enabled; every one of
the 702 measured responses per engine has 128 tokens by usage count. With
the model's weights taking 91.5 GiB of the 121 GiB device, both engines run
close to the memory limit, and the run stops if free host memory falls under
4 GiB. vLLM needed `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`: without
it its allocator grew past that limit during 65,535-token prefills. mirmir's
K/V cache is set to 64,512 blocks, enough for ten 102k-token sequences. The
host stayed above 8.8 GiB free under both engines; 41 MB of swap was written
during mirmir's run and 1.4 GB before vLLM's measurements started.

mirmir leads prompt processing and first-token latency at depth 0, whenever
a cached prefix is reused, and when loading a prefix of up to 8,192 tokens; at
16,384 it is level. Loading a deeper prefix is where it trails: prompt
processing is at 98–99% of vLLM at 32,768 tokens, 95–96% at 65,535 and 93–94%
at 100,000, at every concurrency, so its first token there comes 2–7% later.
Decode is 8% ahead overall: 9–14% ahead with one sequence and up to 44% at
five, but behind in some cells at two sequences (up to 6%), at five when
loading 100,000 tokens (5%) and at ten (up to 11%).

Responses count tokens only when they reach the stream. Before mirmir kept
the stop tokens from being sampled under `min_tokens`, as vLLM does, Kimi
often ended its answer early and generated the rest out of sight, which
understated mirmir's decode several-fold in the load rows; this table was
measured with that fixed.

### Every cell

| Depth | Phase | C | PP mirmir | PP vLLM | TG mirmir | TG vLLM | TTFT mirmir ms | TTFT vLLM ms |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 0 | plain | 1 | 3,179.7 | 1,892.7 | 35.35 | 31.38 | 646 | 1,089 |
| 0 | plain | 2 | 3,096.8 | 2,278.5 | 40.24 | 42.71 | 998 | 1,462 |
| 0 | plain | 5 | 3,087.5 | 2,816.7 | 49.21 | 37.55 | 1,992 | 2,585 |
| 0 | plain | 10 | 3,063.0 | 3,013.3 | 57.16 | 64.23 | 3,680 | 4,183 |
| 4,096 | load | 1 | 2,873.1 | 2,492.5 | 35.02 | 30.72 | 1,428 | 1,647 |
| 4,096 | load | 2 | 2,933.0 | 2,506.3 | 40.48 | 36.16 | 2,414 | 2,467 |
| 4,096 | load | 5 | 2,960.3 | 2,503.1 | 44.07 | 30.60 | 4,664 | 4,927 |
| 4,096 | load | 10 | 2,986.3 | 2,483.1 | 48.67 | 44.22 | 8,160 | 9,057 |
| 4,096 | reuse | 1 | 2,444.1 | 1,901.6 | 34.88 | 30.91 | 840 | 1,080 |
| 4,096 | reuse | 2 | 2,400.3 | 1,903.4 | 39.16 | 39.82 | 1,348 | 1,633 |
| 4,096 | reuse | 5 | 2,563.9 | 1,919.0 | 47.96 | 34.12 | 2,574 | 3,232 |
| 4,096 | reuse | 10 | 2,540.3 | 1,906.1 | 55.42 | 53.20 | 4,905 | 5,911 |
| 8,192 | load | 1 | 2,871.2 | 2,707.9 | 34.78 | 30.50 | 2,855 | 3,029 |
| 8,192 | load | 2 | 2,896.6 | 2,717.1 | 32.68 | 29.81 | 4,567 | 4,539 |
| 8,192 | load | 5 | 2,947.2 | 2,710.9 | 31.71 | 24.54 | 8,902 | 9,077 |
| 8,192 | load | 10 | 2,949.5 | 2,687.7 | 32.83 | 30.85 | 15,997 | 16,704 |
| 8,192 | reuse | 1 | 2,277.7 | 1,747.7 | 34.61 | 30.76 | 901 | 1,175 |
| 8,192 | reuse | 2 | 2,291.3 | 1,755.5 | 38.68 | 39.03 | 1,406 | 1,769 |
| 8,192 | reuse | 5 | 2,457.9 | 1,763.8 | 47.24 | 33.29 | 2,650 | 3,512 |
| 8,192 | reuse | 10 | 2,502.3 | 1,743.4 | 54.16 | 50.75 | 4,772 | 6,469 |
| 16,384 | load | 1 | 2,806.8 | 2,777.4 | 34.27 | 30.06 | 5,839 | 5,902 |
| 16,384 | load | 2 | 2,807.6 | 2,773.0 | 23.41 | 22.39 | 9,104 | 8,884 |
| 16,384 | load | 5 | 2,824.5 | 2,762.7 | 19.66 | 17.12 | 18,014 | 17,775 |
| 16,384 | load | 10 | 2,836.2 | 2,740.5 | 19.41 | 18.91 | 32,425 | 32,754 |
| 16,384 | reuse | 1 | 2,034.4 | 1,505.9 | 34.10 | 30.44 | 1,008 | 1,363 |
| 16,384 | reuse | 2 | 2,073.7 | 1,518.2 | 37.64 | 37.47 | 1,549 | 2,048 |
| 16,384 | reuse | 5 | 2,150.8 | 1,521.5 | 44.76 | 31.71 | 2,990 | 4,066 |
| 16,384 | reuse | 10 | 2,221.1 | 1,517.4 | 50.47 | 46.86 | 5,333 | 7,425 |
| 32,768 | load | 1 | 2,565.2 | 2,585.1 | 33.33 | 29.19 | 12,776 | 12,682 |
| 32,768 | load | 2 | 2,572.6 | 2,618.4 | 14.22 | 14.42 | 19,466 | 19,009 |
| 32,768 | load | 5 | 2,585.6 | 2,620.6 | 10.65 | 10.34 | 38,579 | 37,808 |
| 32,768 | load | 10 | 2,574.7 | 2,598.5 | 9.99 | 10.01 | 70,396 | 69,413 |
| 32,768 | reuse | 1 | 1,733.2 | 1,498.2 | 33.20 | 29.61 | 1,183 | 1,372 |
| 32,768 | reuse | 2 | 1,776.8 | 1,517.8 | 35.78 | 36.49 | 1,810 | 2,056 |
| 32,768 | reuse | 5 | 1,843.8 | 1,529.6 | 41.30 | 31.19 | 3,502 | 4,052 |
| 32,768 | reuse | 10 | 1,817.0 | 1,518.3 | 45.56 | 45.81 | 6,452 | 7,422 |
| 65,535 | load | 1 | 2,170.3 | 2,292.8 | 31.49 | 28.42 | 30,198 | 28,586 |
| 65,535 | load | 2 | 2,181.7 | 2,286.6 | 7.24 | 7.36 | 45,571 | 42,972 |
| 65,535 | load | 5 | 2,180.8 | 2,267.3 | 4.93 | 5.10 | 90,717 | 86,412 |
| 65,535 | load | 10 | 2,168.6 | 2,254.8 | 4.51 | 4.65 | 166,333 | 159,278 |
| 65,535 | reuse | 1 | 1,342.9 | 1,158.5 | 31.35 | 28.50 | 1,527 | 1,771 |
| 65,535 | reuse | 2 | 1,354.8 | 1,189.2 | 32.31 | 33.04 | 2,374 | 2,624 |
| 65,535 | reuse | 5 | 1,376.2 | 1,195.9 | 35.00 | 28.03 | 4,683 | 5,185 |
| 65,535 | reuse | 10 | 1,350.0 | 1,185.7 | 37.74 | 39.09 | 8,595 | 9,508 |
| 100,000 | load | 1 | 1,877.4 | 2,017.4 | 29.84 | 26.93 | 53,268 | 49,575 |
| 100,000 | load | 2 | 1,868.7 | 2,005.4 | 4.28 | 4.52 | 80,564 | 74,904 |
| 100,000 | load | 5 | 1,870.3 | 1,989.9 | 2.85 | 3.00 | 160,843 | 150,480 |
| 100,000 | load | 10 | 1,855.7 | 1,998.6 | 2.57 | 2.74 | 296,295 | 274,929 |
| 100,000 | reuse | 1 | 1,054.4 | 960.7 | 29.72 | 27.31 | 1,944 | 2,138 |
| 100,000 | reuse | 2 | 1,080.1 | 987.1 | 29.72 | 30.41 | 2,984 | 3,165 |
| 100,000 | reuse | 5 | 1,079.4 | 995.8 | 30.47 | 25.42 | 5,954 | 6,230 |
| 100,000 | reuse | 10 | 1,061.3 | 989.0 | 31.68 | 34.12 | 10,848 | 11,379 |
