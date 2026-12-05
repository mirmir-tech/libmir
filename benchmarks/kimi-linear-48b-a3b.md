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
| mirmir | 0.7.0 with libmir `c325057e` (2026-12-05) |
| Reference | vLLM 0.31.0 |
| K/V cache | BF16 on both engines; mirmir 64,512 blocks of 16 tokens (1,032,192 tokens, set explicitly), vLLM 1,216,348 tokens at 85% memory utilization |
| Token budget | 2,096 on both engines |
| mirmir cells | 52 |
| Reference cells | 52 |

| Metric | mirmir | vLLM | Ratio | Cell wins |
|:---|---:|---:|---:|---:|
| PP tok/s | 2,165.7 | 1,921.5 | 112.7% | 39/52 |
| TG tok/s | 26.22 | 24.40 | 107.4% | 33/52 |
| TTFT ms | 6,535 | 7,209 | 0.906× | 36/52 |

| Depth | Phase | PP mirmir | PP vLLM | PP % | TG mirmir | TG vLLM | TG % | TTFT mirmir ms | TTFT vLLM ms | TTFT × |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | plain | 3,082.2 | 2,459.7 | 125.3% | 44.56 | 42.40 | 105.1% | 1,488 | 2,037 | 0.731× |
| 4,096 | load | 2,946.2 | 2,496.2 | 118.0% | 41.28 | 35.01 | 117.9% | 3,377 | 3,669 | 0.920× |
| 4,096 | reuse | 2,475.3 | 1,907.5 | 129.8% | 43.56 | 38.66 | 112.7% | 1,940 | 2,409 | 0.805× |
| 8,192 | load | 2,909.5 | 2,705.9 | 107.5% | 32.60 | 28.80 | 113.2% | 6,580 | 6,757 | 0.974× |
| 8,192 | reuse | 2,361.1 | 1,752.6 | 134.7% | 42.69 | 37.74 | 113.1% | 2,021 | 2,621 | 0.771× |
| 16,384 | load | 2,815.0 | 2,763.4 | 101.9% | 23.40 | 21.61 | 108.3% | 13,302 | 13,218 | 1.006× |
| 16,384 | reuse | 2,094.5 | 1,515.8 | 138.2% | 40.82 | 36.08 | 113.1% | 2,262 | 3,030 | 0.747× |
| 32,768 | load | 2,564.2 | 2,605.6 | 98.4% | 14.85 | 14.45 | 102.8% | 28,797 | 28,203 | 1.021× |
| 32,768 | reuse | 1,772.8 | 1,516.0 | 116.9% | 38.27 | 35.25 | 108.6% | 2,676 | 3,035 | 0.882× |
| 65,535 | load | 2,165.3 | 2,275.3 | 95.2% | 8.36 | 8.39 | 99.6% | 67,814 | 64,124 | 1.058× |
| 65,535 | reuse | 1,334.6 | 1,182.2 | 112.9% | 33.47 | 31.87 | 105.0% | 3,518 | 3,890 | 0.904× |
| 100,000 | load | 1,869.0 | 2,002.8 | 93.3% | 5.49 | 5.62 | 97.7% | 119,532 | 111,331 | 1.074× |
| 100,000 | reuse | 1,031.4 | 983.0 | 104.9% | 29.70 | 29.14 | 101.9% | 4,623 | 4,680 | 0.988× |

Both engines serve ten sequences with prefix caching enabled; every one of
the 702 measured responses per engine has 128 tokens by usage count. With
the model's weights taking 91.5 GiB of the 121 GiB device, both engines run
close to the memory limit, and the run stops if free host memory falls under
4 GiB. vLLM needed `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`: without
it its allocator grew past that limit during 65,535-token prefills. mirmir's
K/V cache is set to 64,512 blocks, enough for ten 102k-token sequences. The
host stayed above 8.2 GiB free under mirmir and 8.8 GiB under vLLM; 1.4 MB of
swap was written during mirmir's run and 1.4 GB before vLLM's measurements
started.

mirmir leads prompt processing and first-token latency at depth 0, when a
cached prefix is reused (all but 100,000 tokens at ten sequences, 96%), and
when loading a prefix of up to 8,192 tokens; at 16,384 it is level. Loading a deeper prefix is where it trails: prompt processing is at 98% of
vLLM at 32,768 tokens, 95% at 65,535 and 93% at 100,000, at every
concurrency, so its first token there comes 2–7% later. Decode is 7% ahead
overall: 5–14% ahead with one sequence and up to 44% at five, but up to 8%
behind at two sequences and up to 10% at ten.

Responses count tokens only when they reach the stream. Before mirmir kept
the stop tokens from being sampled under `min_tokens`, as vLLM does, Kimi
often ended its answer early and generated the rest out of sight, which
understated mirmir's decode several-fold in the load rows; this table was
measured with that fixed.

### Every cell

| Depth | Phase | C | PP mirmir | PP vLLM | TG mirmir | TG vLLM | TTFT mirmir ms | TTFT vLLM ms |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 0 | plain | 1 | 3,160.8 | 1,892.7 | 35.19 | 31.38 | 651 | 1,089 |
| 0 | plain | 2 | 3,089.8 | 2,278.5 | 39.26 | 42.71 | 1,000 | 1,462 |
| 0 | plain | 5 | 3,064.7 | 2,816.7 | 49.33 | 37.55 | 2,009 | 2,585 |
| 0 | plain | 10 | 3,015.1 | 3,013.3 | 57.84 | 64.23 | 3,754 | 4,183 |
| 4,096 | load | 1 | 2,890.2 | 2,492.5 | 34.88 | 30.72 | 1,421 | 1,647 |
| 4,096 | load | 2 | 2,935.1 | 2,506.3 | 38.92 | 36.16 | 2,414 | 2,467 |
| 4,096 | load | 5 | 2,964.2 | 2,503.1 | 43.92 | 30.60 | 4,658 | 4,927 |
| 4,096 | load | 10 | 2,996.1 | 2,483.1 | 48.70 | 44.22 | 8,146 | 9,057 |
| 4,096 | reuse | 1 | 2,452.5 | 1,901.6 | 34.71 | 30.91 | 838 | 1,080 |
| 4,096 | reuse | 2 | 2,262.2 | 1,903.4 | 38.15 | 39.82 | 1,445 | 1,633 |
| 4,096 | reuse | 5 | 2,544.6 | 1,919.0 | 48.14 | 34.12 | 2,594 | 3,232 |
| 4,096 | reuse | 10 | 2,659.2 | 1,906.1 | 56.47 | 53.20 | 4,511 | 5,911 |
| 8,192 | load | 1 | 2,879.6 | 2,707.9 | 34.41 | 30.50 | 2,848 | 3,029 |
| 8,192 | load | 2 | 2,888.3 | 2,717.1 | 31.65 | 29.81 | 4,576 | 4,539 |
| 8,192 | load | 5 | 2,933.9 | 2,710.9 | 31.47 | 24.54 | 8,951 | 9,077 |
| 8,192 | load | 10 | 2,936.5 | 2,687.7 | 32.95 | 30.85 | 16,068 | 16,704 |
| 8,192 | reuse | 1 | 2,276.4 | 1,747.7 | 34.34 | 30.76 | 903 | 1,175 |
| 8,192 | reuse | 2 | 2,262.5 | 1,755.5 | 37.70 | 39.03 | 1,421 | 1,769 |
| 8,192 | reuse | 5 | 2,434.9 | 1,763.8 | 47.15 | 33.29 | 2,675 | 3,512 |
| 8,192 | reuse | 10 | 2,478.2 | 1,743.4 | 54.42 | 50.75 | 4,855 | 6,469 |
| 16,384 | load | 1 | 2,801.6 | 2,777.4 | 33.88 | 30.06 | 5,852 | 5,902 |
| 16,384 | load | 2 | 2,804.2 | 2,773.0 | 23.08 | 22.39 | 9,129 | 8,884 |
| 16,384 | load | 5 | 2,824.6 | 2,762.7 | 19.81 | 17.12 | 18,024 | 17,775 |
| 16,384 | load | 10 | 2,829.6 | 2,740.5 | 19.36 | 18.91 | 32,517 | 32,754 |
| 16,384 | reuse | 1 | 2,012.9 | 1,505.9 | 33.80 | 30.44 | 1,021 | 1,363 |
| 16,384 | reuse | 2 | 2,055.9 | 1,518.2 | 36.53 | 37.47 | 1,567 | 2,048 |
| 16,384 | reuse | 5 | 2,126.7 | 1,521.5 | 44.35 | 31.71 | 2,989 | 4,066 |
| 16,384 | reuse | 10 | 2,186.6 | 1,517.4 | 50.72 | 46.86 | 5,481 | 7,425 |
| 32,768 | load | 1 | 2,554.3 | 2,585.1 | 32.68 | 29.19 | 12,832 | 12,682 |
| 32,768 | load | 2 | 2,557.5 | 2,618.4 | 14.05 | 14.42 | 19,583 | 19,009 |
| 32,768 | load | 5 | 2,577.9 | 2,620.6 | 10.63 | 10.34 | 38,694 | 37,808 |
| 32,768 | load | 10 | 2,567.2 | 2,598.5 | 9.97 | 10.01 | 70,727 | 69,413 |
| 32,768 | reuse | 1 | 1,721.1 | 1,498.2 | 32.53 | 29.61 | 1,193 | 1,372 |
| 32,768 | reuse | 2 | 1,767.5 | 1,517.8 | 34.96 | 36.49 | 1,822 | 2,056 |
| 32,768 | reuse | 5 | 1,849.9 | 1,529.6 | 41.62 | 31.19 | 3,493 | 4,052 |
| 32,768 | reuse | 10 | 1,755.1 | 1,518.3 | 45.31 | 45.81 | 6,759 | 7,422 |
| 65,535 | load | 1 | 2,156.8 | 2,292.8 | 30.85 | 28.42 | 30,390 | 28,586 |
| 65,535 | load | 2 | 2,176.6 | 2,286.6 | 7.19 | 7.36 | 45,693 | 42,972 |
| 65,535 | load | 5 | 2,167.1 | 2,267.3 | 4.90 | 5.10 | 91,182 | 86,412 |
| 65,535 | load | 10 | 2,160.8 | 2,254.8 | 4.49 | 4.65 | 167,030 | 159,278 |
| 65,535 | reuse | 1 | 1,333.8 | 1,158.5 | 30.69 | 28.50 | 1,539 | 1,771 |
| 65,535 | reuse | 2 | 1,341.2 | 1,189.2 | 31.52 | 33.04 | 2,401 | 2,624 |
| 65,535 | reuse | 5 | 1,342.8 | 1,195.9 | 34.70 | 28.03 | 4,725 | 5,185 |
| 65,535 | reuse | 10 | 1,320.8 | 1,185.7 | 37.37 | 39.09 | 8,780 | 9,508 |
| 100,000 | load | 1 | 1,875.4 | 2,017.4 | 28.91 | 26.93 | 53,325 | 49,575 |
| 100,000 | load | 2 | 1,873.8 | 2,005.4 | 4.29 | 4.52 | 80,377 | 74,904 |
| 100,000 | load | 5 | 1,868.1 | 1,989.9 | 2.85 | 3.00 | 161,014 | 150,480 |
| 100,000 | load | 10 | 1,858.5 | 1,998.6 | 2.57 | 2.74 | 295,809 | 274,929 |
| 100,000 | reuse | 1 | 1,053.5 | 960.7 | 28.80 | 27.31 | 1,947 | 2,138 |
| 100,000 | reuse | 2 | 1,056.3 | 987.1 | 29.07 | 30.41 | 3,062 | 3,165 |
| 100,000 | reuse | 5 | 1,074.6 | 995.8 | 30.41 | 25.42 | 5,988 | 6,230 |
| 100,000 | reuse | 10 | 946.5 | 989.0 | 30.56 | 34.12 | 12,790 | 11,379 |
