# Qwen3.6-35B-A3B FP8

## Model

| Property | Value |
|:---|:---|
| Hugging Face | `Qwen/Qwen3.6-35B-A3B-FP8` |
| Snapshot | `c653bba46dfa06e9658dcc0b0dc87fe4685f14a2` |
| Parameters | 35B total / 3B active |
| Architecture | Hybrid linear/full-attention sparse MoE VLM with one MTP layer |
| Checkpoint | Block-scaled FP8 SafeTensors: E4M3 with 128 × 128 BF16 `weight_scale_inv`, dynamic activations; BF16 `lm_head` and embeddings |
| Weight size | 35 GiB |

## Matrix

| Property | Value |
|:---|:---|
| Harness | `llama-benchy` `0.4.1.dev1+ge9be34457` |
| PP | 2,048 |
| TG | 128 |
| Concurrency | 1 / 4 |
| Depth | 0 / 8,192 |
| Cache | Prefix |
| Latency | API |
| Runs | 1 warm-up + 3 measured |

This matrix is smaller than the five-depth, four-concurrency matrix of the
other pages: it measures the FP8 release's first support on both backends.
The 8-bit columns use the opt-in `runtime.output_head = 8bit`, which runs the
release's BF16 `lm_head` in 8 bits; the headline rows use the checkpoint's own
head.

## CUDA — NVIDIA GX10 (GB10)

| Property | Value |
|:---|:---|
| Machine | NVIDIA GX10 (GB10) |
| Driver | 580.173.02, CUDA 13.0.3 |
| mirmir | develop `e750c65`, libmir `3e749b86` (8-bit head: `279c0825`), mircuda `931a6d3` (2026-12-11) |
| Reference | vLLM 0.31.0 (torch 2.13.0+cu130) |
| K/V cache | BF16 on both engines |
| Token budget | mirmir 1,024 / vLLM 2,096 |
| Cells | 6 on both engines |

| Metric | mirmir | vLLM | Ratio | Cell wins |
|:---|---:|---:|---:|---:|
| PP tok/s | 4,042.3 | 3,377.4 | 119.7% | 5/6 |
| TG tok/s | 63.94 | 55.38 | 115.5% | 6/6 |
| TTFT ms | 1,289 | 1,627 | 0.792× | 6/6 |

| Depth | Phase | C | PP mirmir | PP vLLM | PP % | TG mirmir | TG 8-bit head | TG vLLM | TG % | TTFT mirmir ms | TTFT vLLM ms | TTFT × |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | plain | 1 | 4,378.2 | 3,664.1 | 119.5% | 56.03 | 63.49 | 47.16 | 118.8% | 470 | 561 | 0.838× |
| 0 | plain | 4 | 4,361.3 | 4,743.6 | 91.9% | 92.75 | 98.36 | 87.99 | 105.4% | 1,171 | 1,346 | 0.870× |
| 8,192 | load | 1 | 4,260.8 | 3,598.5 | 118.4% | 54.66 | 61.33 | 45.75 | 119.5% | 1,925 | 2,278 | 0.845× |
| 8,192 | reuse | 1 | 3,442.6 | 2,304.1 | 149.4% | 54.10 | 60.61 | 45.47 | 119.0% | 596 | 890 | 0.670× |
| 8,192 | load | 4 | 4,228.5 | 3,786.6 | 111.7% | 51.55 | 53.65 | 45.85 | 112.4% | 5,013 | 5,633 | 0.890× |
| 8,192 | reuse | 4 | 3,683.6 | 2,720.0 | 135.4% | 86.27 | 90.90 | 72.91 | 118.3% | 1,450 | 2,152 | 0.674× |

With the 8-bit head the geometric means become PP 122.2%, TG 125.6% and TTFT
0.777× of vLLM.

## Metal — Apple M5 Pro, 64 GiB

| Property | Value |
|:---|:---|
| Machine | Apple M5 Pro |
| Memory | 64 GiB unified |
| macOS | 27.2.1 |
| mirmir | mirmir `ff9e16d`, libmir `f7f52a34` (2026-12-11), MLX 0.32.4 |
| Reference | MLX-LM 0.32.2, MLX 0.32.4, on its 8-bit conversion of the same release |
| Cells | 6 on both engines |

MLX-LM 0.32.2 cannot load this release: it reads FP8 only with power-of-two
scales in 32 × 32 blocks, and its Qwen3.5 MoE loader neither applies these
multiplier scales nor stacks per-expert tensors. The reference therefore runs
the release dequantized, restacked and converted with `mlx_lm.convert -q
--q-bits 8 --q-group-size 64` (8.5 bits per weight, 34 GB). mirmir runs the
FP8 release itself; on Metal it quantizes the release's E4M3 experts and
projections again to the same 8-bit affine format and keeps its BF16 router,
`lm_head` and embeddings.

| Metric | mirmir | MLX-LM | Ratio | Cell wins |
|:---|---:|---:|---:|---:|
| PP tok/s | 2,394.9 | 2,268.8 | 105.6% | 4/6 |
| TG tok/s | 77.02 | 88.16 | 87.4% | 0/6 |
| TTFT ms | 2,723 | 2,883 | 0.945× | 4/6 |

| Depth | Phase | C | PP mirmir | PP MLX | PP % | TG mirmir | TG 8-bit head | TG MLX | TG % | TTFT mirmir ms | TTFT MLX ms | TTFT × |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | plain | 1 | 2,759 | 2,338 | 118.0% | 55.3 | 66.0 | 61.5 | 89.9% | 746 | 889 | 0.839× |
| 0 | plain | 4 | 2,750 | 2,425 | 113.4% | 113.6 | 120.4 | 137.2 | 82.8% | 2,995 | 3,393 | 0.883× |
| 8,192 | load | 1 | 2,370 | 2,219 | 106.8% | 54.5 | 63.9 | 58.7 | 92.8% | 3,464 | 3,709 | 0.934× |
| 8,192 | reuse | 1 | 2,016 | 2,121 | 95.0% | 54.1 | 63.4 | 58.7 | 92.2% | 1,017 | 975 | 1.043× |
| 8,192 | load | 4 | 2,606 | 2,298 | 113.4% | 107.4 | 113.9 | 128.4 | 83.6% | 12,598 | 14,291 | 0.882× |
| 8,192 | reuse | 4 | 1,997 | 2,224 | 89.8% | 104.9 | 109.6 | 125.8 | 83.4% | 4,114 | 3,683 | 1.117× |

With the 8-bit head the geometric means become PP 105.3%, TG 97.4% and TTFT
0.947× of MLX-LM. On the 8-bit conversion itself mirmir reaches PP 109.1%,
TG 107.8% and TTFT 0.914× of MLX-LM; the remaining decode gap at concurrency 4
lies in the release's BF16 tensors, not in the shared 8-bit format.

Raw results, the conversion scripts and a single-request prefill test are in
Workmir's `benchmarks/runs/20261211T061518Z-qwen36-fp8-gb10` and
`benchmarks/runs/20261211T064319Z-qwen36-fp8-m5`.
