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
| mirmir | 0.7.0 with libmir `d612620f` (2026-12-04) |
| Reference | vLLM 0.31.0 |
| K/V cache | BF16 on both engines; mirmir 64,512 blocks of 16 tokens (1,032,192 tokens, set explicitly), vLLM 1,216,348 tokens at 85% memory utilization |
| Token budget | 2,096 on both engines |
| mirmir cells | 52 |
| Reference cells | 52 |

| Metric | mirmir | vLLM | Ratio | Cell wins |
|:---|---:|---:|---:|---:|
| PP tok/s | 1,851.6 | 1,921.5 | 96.4% | 22/52 |
| TG tok/s | 24.64 | 24.40 | 101.0% | 28/52 |
| TTFT ms | 7,618 | 7,209 | 1.057× | 17/52 |

| Depth | Phase | PP mirmir | PP vLLM | PP % | TG mirmir | TG vLLM | TG % | TTFT mirmir ms | TTFT vLLM ms | TTFT × |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | plain | 2,526.6 | 2,459.7 | 102.7% | 42.60 | 42.40 | 100.5% | 1,817 | 2,037 | 0.892× |
| 4,096 | load | 2,441.7 | 2,496.2 | 97.8% | 39.23 | 35.01 | 112.0% | 4,087 | 3,669 | 1.114× |
| 4,096 | reuse | 2,136.8 | 1,907.5 | 112.0% | 41.83 | 38.66 | 108.2% | 2,225 | 2,409 | 0.924× |
| 8,192 | load | 2,417.3 | 2,705.9 | 89.3% | 30.32 | 28.80 | 105.3% | 7,928 | 6,757 | 1.173× |
| 8,192 | reuse | 2,036.2 | 1,752.6 | 116.2% | 41.12 | 37.74 | 109.0% | 2,323 | 2,621 | 0.886× |
| 16,384 | load | 2,339.6 | 2,763.4 | 84.7% | 21.17 | 21.61 | 98.0% | 16,001 | 13,218 | 1.211× |
| 16,384 | reuse | 1,825.1 | 1,515.8 | 120.4% | 39.45 | 36.08 | 109.3% | 2,587 | 3,030 | 0.854× |
| 32,768 | load | 2,145.9 | 2,605.6 | 82.4% | 13.28 | 14.45 | 91.9% | 34,400 | 28,203 | 1.220× |
| 32,768 | reuse | 1,546.1 | 1,516.0 | 102.0% | 36.98 | 35.25 | 104.9% | 3,045 | 3,035 | 1.003× |
| 65,535 | load | 1,828.8 | 2,275.3 | 80.4% | 7.44 | 8.39 | 88.6% | 80,320 | 64,124 | 1.253× |
| 65,535 | reuse | 1,189.2 | 1,182.2 | 100.6% | 32.50 | 31.87 | 102.0% | 3,941 | 3,890 | 1.013× |
| 100,000 | load | 1,590.4 | 2,002.8 | 79.4% | 4.91 | 5.62 | 87.2% | 140,513 | 111,331 | 1.262× |
| 100,000 | reuse | 945.7 | 983.0 | 96.2% | 29.14 | 29.14 | 100.0% | 4,962 | 4,680 | 1.060× |

Both engines serve ten sequences with prefix caching enabled; every one of
the 702 measured responses per engine has 128 tokens by usage count. With
the model's weights taking 91.5 GiB of the 121 GiB device, both engines run
close to the memory limit, and the run stops if free host memory falls under
4 GiB. vLLM needed `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`: without
it its allocator grew past that limit during 65,535-token prefills. mirmir's
K/V cache is set to 64,512 blocks, enough for ten 102k-token sequences,
because its automatic sizing leaves no room for a transient of about 2 GiB at
high concurrency; that is a mirmir issue to fix. The host stayed above
5.0 GiB free under mirmir and 8.8 GiB under vLLM; 0.6 MB of swap was written
during mirmir's run and 1.4 GB before vLLM's measurements started.

mirmir leads prompt processing and first-token latency at depth 0 and when a
cached prefix is reused up to 16,384 tokens; from 32,768 its prompt processing
is within 4% of vLLM's and its first token up to 6% later. Loading a deep
prefix is where it trails: prompt processing falls from 98% of vLLM at
4,096 tokens to 79% at 100,000, at every concurrency, so its first-token
latency there is 11–26% longer. Decode is at parity overall:
mirmir is 8–10% ahead with one sequence and 27% ahead at five without a
prefix to load, and up to 12% behind at two and ten sequences.

Responses count tokens only when they reach the stream. Before mirmir kept
the stop tokens from being sampled under `min_tokens`, as vLLM does, Kimi
often ended its answer early and generated the rest out of sight, which
understated mirmir's decode several-fold in the load rows; this table was
measured with that fixed.

### Every cell

| Depth | Phase | C | PP mirmir | PP vLLM | TG mirmir | TG vLLM | TTFT mirmir ms | TTFT vLLM ms |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 0 | plain | 1 | 2,578.4 | 1,892.7 | 34.02 | 31.38 | 797 | 1,089 |
| 0 | plain | 2 | 2,522.0 | 2,278.5 | 38.38 | 42.71 | 1,226 | 1,462 |
| 0 | plain | 5 | 2,495.0 | 2,816.7 | 46.81 | 37.55 | 2,469 | 2,585 |
| 0 | plain | 10 | 2,511.6 | 3,013.3 | 53.88 | 64.23 | 4,518 | 4,183 |
| 4,096 | load | 1 | 2,400.7 | 2,492.5 | 33.89 | 30.72 | 1,709 | 1,647 |
| 4,096 | load | 2 | 2,432.1 | 2,506.3 | 37.95 | 36.16 | 2,925 | 2,467 |
| 4,096 | load | 5 | 2,459.8 | 2,503.1 | 40.82 | 30.60 | 5,653 | 4,927 |
| 4,096 | load | 10 | 2,474.9 | 2,483.1 | 45.11 | 44.22 | 9,871 | 9,057 |
| 4,096 | reuse | 1 | 2,096.8 | 1,901.6 | 33.68 | 30.91 | 979 | 1,080 |
| 4,096 | reuse | 2 | 2,048.1 | 1,903.4 | 37.36 | 39.82 | 1,569 | 1,633 |
| 4,096 | reuse | 5 | 2,175.3 | 1,919.0 | 45.90 | 34.12 | 2,999 | 3,232 |
| 4,096 | reuse | 10 | 2,231.5 | 1,906.1 | 53.00 | 53.20 | 5,319 | 5,911 |
| 8,192 | load | 1 | 2,395.3 | 2,707.9 | 33.64 | 30.50 | 3,423 | 3,029 |
| 8,192 | load | 2 | 2,400.5 | 2,717.1 | 30.25 | 29.81 | 5,523 | 4,539 |
| 8,192 | load | 5 | 2,431.6 | 2,710.9 | 28.57 | 24.54 | 10,809 | 9,077 |
| 8,192 | load | 10 | 2,441.9 | 2,687.7 | 29.07 | 30.85 | 19,330 | 16,704 |
| 8,192 | reuse | 1 | 1,967.3 | 1,747.7 | 33.51 | 30.76 | 1,044 | 1,175 |
| 8,192 | reuse | 2 | 1,962.9 | 1,755.5 | 37.02 | 39.03 | 1,629 | 1,769 |
| 8,192 | reuse | 5 | 2,098.5 | 1,763.8 | 45.05 | 33.29 | 3,066 | 3,512 |
| 8,192 | reuse | 10 | 2,121.5 | 1,743.4 | 51.17 | 50.75 | 5,584 | 6,469 |
| 16,384 | load | 1 | 2,330.3 | 2,777.4 | 33.16 | 30.06 | 7,034 | 5,902 |
| 16,384 | load | 2 | 2,331.2 | 2,773.0 | 21.08 | 22.39 | 10,967 | 8,884 |
| 16,384 | load | 5 | 2,340.8 | 2,762.7 | 17.17 | 17.12 | 21,765 | 17,775 |
| 16,384 | load | 10 | 2,356.2 | 2,740.5 | 16.71 | 18.91 | 39,043 | 32,754 |
| 16,384 | reuse | 1 | 1,784.3 | 1,505.9 | 33.03 | 30.44 | 1,150 | 1,363 |
| 16,384 | reuse | 2 | 1,782.0 | 1,518.2 | 35.99 | 37.47 | 1,796 | 2,048 |
| 16,384 | reuse | 5 | 1,846.5 | 1,521.5 | 42.52 | 31.71 | 3,471 | 4,066 |
| 16,384 | reuse | 10 | 1,889.9 | 1,517.4 | 47.91 | 46.86 | 6,248 | 7,425 |
| 32,768 | load | 1 | 2,138.2 | 2,585.1 | 32.29 | 29.19 | 15,328 | 12,682 |
| 32,768 | load | 2 | 2,142.7 | 2,618.4 | 12.44 | 14.42 | 23,374 | 19,009 |
| 32,768 | load | 5 | 2,160.4 | 2,620.6 | 9.14 | 10.34 | 46,178 | 37,808 |
| 32,768 | load | 10 | 2,142.2 | 2,598.5 | 8.47 | 10.01 | 84,636 | 69,413 |
| 32,768 | reuse | 1 | 1,508.7 | 1,498.2 | 32.16 | 29.61 | 1,360 | 1,372 |
| 32,768 | reuse | 2 | 1,544.3 | 1,517.8 | 34.23 | 36.49 | 2,072 | 2,056 |
| 32,768 | reuse | 5 | 1,584.7 | 1,529.6 | 39.40 | 31.19 | 4,062 | 4,052 |
| 32,768 | reuse | 10 | 1,547.6 | 1,518.3 | 43.09 | 45.81 | 7,505 | 7,422 |
| 65,535 | load | 1 | 1,819.5 | 2,292.8 | 30.65 | 28.42 | 36,020 | 28,586 |
| 65,535 | load | 2 | 1,834.4 | 2,286.6 | 6.24 | 7.36 | 54,236 | 42,972 |
| 65,535 | load | 5 | 1,834.5 | 2,267.3 | 4.20 | 5.10 | 107,811 | 86,412 |
| 65,535 | load | 10 | 1,826.6 | 2,254.8 | 3.82 | 4.65 | 197,603 | 159,278 |
| 65,535 | reuse | 1 | 1,178.5 | 1,158.5 | 30.50 | 28.50 | 1,740 | 1,771 |
| 65,535 | reuse | 2 | 1,193.8 | 1,189.2 | 30.86 | 33.04 | 2,683 | 2,624 |
| 65,535 | reuse | 5 | 1,198.5 | 1,195.9 | 33.24 | 28.03 | 5,300 | 5,185 |
| 65,535 | reuse | 10 | 1,186.0 | 1,185.7 | 35.65 | 39.09 | 9,749 | 9,508 |
| 100,000 | load | 1 | 1,595.3 | 2,017.4 | 29.07 | 26.93 | 62,689 | 49,575 |
| 100,000 | load | 2 | 1,592.3 | 2,005.4 | 3.71 | 4.52 | 94,604 | 74,904 |
| 100,000 | load | 5 | 1,591.0 | 1,989.9 | 2.44 | 3.00 | 189,177 | 150,480 |
| 100,000 | load | 10 | 1,583.2 | 1,998.6 | 2.20 | 2.74 | 347,449 | 274,929 |
| 100,000 | reuse | 1 | 927.8 | 960.7 | 28.97 | 27.31 | 2,210 | 2,138 |
| 100,000 | reuse | 2 | 954.9 | 987.1 | 28.45 | 30.41 | 3,358 | 3,165 |
| 100,000 | reuse | 5 | 959.8 | 995.8 | 29.26 | 25.42 | 6,677 | 6,230 |
| 100,000 | reuse | 10 | 940.5 | 989.0 | 29.92 | 34.12 | 12,237 | 11,379 |
