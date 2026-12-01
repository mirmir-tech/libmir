# GGUF on Metal

mirmir serving llama.cpp's GGUF files directly on Apple Silicon, against
llama.cpp's own `llama-server` on the same files.

Measured on 2026-12-01 with the 0.7 candidate (libmir `7cf4a42`). llama.cpp's
cells are its 2026-11-17 run of the same files and settings; llama.cpp is
unchanged since.

## Matrix

| Property | Value |
|:---|:---|
| Machine | Apple M5 Pro, 64 GiB, macOS 27.2.1 |
| Harness | `llama-benchy` `0.4.1.dev1+ge9be34457` |
| PP | 2,048 |
| TG | 128 |
| Concurrency | 1 / 2 / 10 (Qwen3-8B Q4_K_M: 1 / 2 / 5 / 10) |
| Depth | 0 / 4,096 (Qwen3-8B Q4_K_M: 0 / 4,096 / 8,192 / 16,384 / 32,768) |
| Cache | Prefix |
| Latency | API |
| Runs | 1 warm-up + 3 measured |
| mirmir | 0.7 candidate, libmir `7cf4a42`, mirtal `1cb944b`, MLX 0.32.4 |
| Reference | llama.cpp `b1b770d90` `llama-server -ngl 99 -fa on --kv-unified -ctk bf16 -ctv bf16`, one slot per concurrent request, sharing a unified K/V pool of the capacity mirmir resolved for the model |
| K/V cache | BF16 on both engines |
| Aggregation | Geometric mean over cells both engines completed |

| Model | PP tok/s ↑<br>mirmir / llama.cpp | TG tok/s ↑<br>mirmir / llama.cpp | TTFT ms ↓<br>mirmir / llama.cpp |
|:---|---:|---:|---:|
| [Qwen3-30B-A3B Q4_K_M](#qwen3-30b-a3b-q4_k_m) | 1,855.9 / 1,196.2<br>155.1% · 6/6 wins | 97.19 / 71.09<br>136.7% · 5/6 wins | 3,023 / 4,283<br>0.706× · 6/6 wins |
| [Qwen3-30B-A3B Q8_0](#qwen3-30b-a3b-q8_0) | 1,805.6 / 1,104.5<br>163.5% · 6/6 wins | 82.62 / 53.47<br>154.5% · 6/6 wins | 3,110 / 4,639<br>0.670× · 6/6 wins |
| [GPT-OSS-20B MXFP4](#gpt-oss-20b-mxfp4) | 2,585.2 / 1,711.0<br>151.1% · 4/4 wins | 109.17 / 97.00<br>112.5% · 1/4 wins | 1,753 / 2,549<br>0.688× · 4/4 wins |
| [Gemma 3 12B IT Q4_K_M](#gemma-3-12b-it-q4_k_m) | 863.9 / 640.4<br>134.9% · 6/6 wins | 50.74 / 33.27<br>152.5% · 5/6 wins | 6,460 / 7,544<br>0.856× · 5/6 wins |
| [Qwen3-8B Q4_K_M](#qwen3-8b-q4_k_m) | 962.9 / 639.1<br>150.7% · 17/17 wins | 62.31 / 42.27<br>147.4% · 15/17 wins | 5,750 / 7,993<br>0.719× · 16/17 wins |
| [Qwen3-8B Q8_0](#qwen3-8b-q8_0) | 1,317.3 / 1,058.3<br>124.5% · 6/6 wins | 59.71 / 43.94<br>135.9% · 5/6 wins | 4,289 / 4,884<br>0.878× · 4/6 wins |
| [Llama 3.1 8B Instruct Q4_K_M](#llama-31-8b-instruct-q4_k_m) | 1,361.6 / 1,038.6<br>131.1% · 6/6 wins | 79.92 / 53.70<br>148.8% · 5/6 wins | 4,120 / 4,601<br>0.895× · 4/6 wins |
| [Mistral 7B Instruct v0.3 Q4_K_M](#mistral-7b-instruct-v03-q4_k_m) | 1,432.9 / 1,047.9<br>136.7% · 6/6 wins | 84.39 / 56.41<br>149.6% · 4/6 wins | 3,885 / 4,545<br>0.855× · 4/6 wins |

## Quality

Perplexity over the wikitext-2 test set with llama.cpp's protocol
(`llama-perplexity`: 40 chunks of 512 tokens, scoring each chunk's second
half), on the same GGUF files; Llama 4 Scout scores one 16,384-token chunk.
Lower is better; the two engines should agree to within numerical noise.

| Model | mirmir | llama.cpp | Difference |
|:---|---:|---:|---:|
| Qwen3-8B Q4_K_M | 9.3373 | 9.3337 | +0.04% |
| Qwen3-8B Q2_K | 10.2599 | 10.2460 | +0.14% |
| Qwen3-8B UD-IQ2_M | 10.3405 | 10.3253 | +0.15% |
| Qwen3-8B GSQ Q2_K | 9.9076 | 9.9086 | −0.01% |
| Qwen3-8B GSQ Q3_K_M | 9.3678 | 9.3626 | +0.06% |
| Qwen3-4B GSQ Q2_K | 14.6766 | 14.6545 | +0.15% |
| Qwen3-4B GSQ Q3_K_M | 13.3448 | 13.3352 | +0.07% |
| Qwen3-30B-A3B Q4_K_M | 8.2927 | 8.2981 | −0.07% |
| Llama 3.1 8B Instruct Q4_K_M | 7.3039 | 7.2984 | +0.08% |
| Mistral 7B Instruct v0.3 Q4_K_M | 5.8202 | 5.8378 | −0.30% |
| Mixtral 8x7B Q4_K_M | 4.0979 | 4.1003 | −0.06% |
| Gemma 3 12B IT Q4_K_M | 8.5756 | 8.5568 | +0.22% |
| Gemma 3 27B IT Q4_K_M | 7.3353 | 7.3297 | +0.08% |
| Llama 4 Scout Q2_K, 16,384-token context | 5.4990 | 5.5554 | −1.02% |

Where llama.cpp and MLX-LM disagree, mirmir follows MLX-LM:

- Phi-3.5 uses LongRoPE's long factors at every length, as MLX-LM's
  `SuScaledRoPE` does. llama.cpp switches to the short factors within 4,096
  tokens. At an 8,192-token context, where both use the long factors,
  Phi-3.5-mini Q4_K_M measures 5.3297 against llama.cpp's 5.3126.
- On Phi-3.5-MoE's MLX 4-bit checkpoint, mirmir measures 2.0710 and MLX-LM
  0.32.2 2.0814 (4 × 1,024 tokens). On the Q4_K_M GGUF, mirmir measures
  1.9115 and llama.cpp 3.2798.

GPT-OSS-20B (about 210 on both engines) and Gemma 4 instruct checkpoints
score far above their chat-format quality on raw wikitext; both engines
agree, and those values are not a quality comparison.

## Memory

Llama 4's chunked layers keep only one chunk of K/V: Scout's per-token K/V
on Metal falls from 196,608 to 49,152 bytes, and a 131,072-token session
from about 25 GB to 7.5 GB.

## Qwen3-30B-A3B Q4_K_M

GGUF file `Qwen3-30B-A3B-Q4_K_M.gguf`; 6 of 6 cells completed on both engines.

| Depth | Concurrency | PP tok/s ↑<br>mirmir / llama.cpp | TG tok/s ↑<br>mirmir / llama.cpp | TTFT ms ↓<br>mirmir / llama.cpp |
|---:|---:|---:|---:|---:|
| 0 | 1 | 1,879.1 / 1,456.9 | 80.11 / 81.38 | 1,108 / 1,442 |
| 0 | 2 | 2,445.0 / 1,420.8 | 108.30 / 103.49 | 1,682 / 2,884 |
| 0 | 10 | 2,235.9 / 1,478.6 | 138.75 / 71.41 | 9,376 / 10,668 |
| 4,096 | 1 | 1,332.7 / 1,074.4 | 71.13 / 62.77 | 1,553 / 1,942 |
| 4,096 | 2 | 1,723.4 / 1,011.6 | 90.31 / 78.20 | 2,378 / 4,039 |
| 4,096 | 10 | 1,731.7 / 880.7 | 108.95 / 43.73 | 11,826 / 17,739 |

## Qwen3-30B-A3B Q8_0

GGUF file `Qwen3-30B-A3B-Q8_0.gguf`; 6 of 6 cells completed on both engines.

| Depth | Concurrency | PP tok/s ↑<br>mirmir / llama.cpp | TG tok/s ↑<br>mirmir / llama.cpp | TTFT ms ↓<br>mirmir / llama.cpp |
|---:|---:|---:|---:|---:|
| 0 | 1 | 1,788.2 / 1,267.1 | 62.42 / 55.46 | 1,168 / 1,666 |
| 0 | 2 | 2,379.4 / 1,312.2 | 86.90 / 68.57 | 1,728 / 3,119 |
| 0 | 10 | 2,119.6 / 1,401.0 | 136.82 / 56.92 | 9,890 / 11,213 |
| 4,096 | 1 | 1,294.9 / 943.8 | 56.52 / 47.69 | 1,601 / 2,220 |
| 4,096 | 2 | 1,652.6 / 942.2 | 77.07 / 58.01 | 2,480 / 4,329 |
| 4,096 | 10 | 1,795.7 / 876.4 | 98.42 / 39.00 | 11,407 / 17,807 |

## GPT-OSS-20B MXFP4

GGUF file `gpt-oss-20b-MXFP4.gguf`; 4 of 6 cells completed on both engines.
At depth 4,096, concurrency 2, one response held 124 tokens instead of 128:
mirmir stopped a detected reasoning loop, and the harness counts only the
tokens its streamed content chunks carry. The 0.7 candidate's 2026-11-23 run
returned such responses too, before the harness checked exact lengths. The
cell is incomplete, and the cell after it at concurrency 10 was not run.

| Depth | Concurrency | PP tok/s ↑<br>mirmir / llama.cpp | TG tok/s ↑<br>mirmir / llama.cpp | TTFT ms ↓<br>mirmir / llama.cpp |
|---:|---:|---:|---:|---:|
| 0 | 1 | 2,622.1 / 1,815.7 | 85.06 / 87.68 | 842 / 1,202 |
| 0 | 2 | 2,687.9 / 1,777.9 | 120.43 / 122.02 | 1,574 / 2,371 |
| 0 | 10 | 2,711.5 / 1,666.8 | 170.70 / 101.07 | 7,803 / 11,180 |
| 4,096 | 1 | 2,337.2 / 1,592.9 | 81.24 / 81.87 | 913 / 1,324 |
| 4,096 | 2 | – / 1,452.1 | – / 111.15 | – / 2,814 |
| 4,096 | 10 | – / 1,302.1 | – / 80.98 | – / 13,782 |

## Gemma 3 12B IT Q4_K_M

GGUF file `gemma-3-12b-it-Q4_K_M.gguf`; 6 of 6 cells completed on both engines.

| Depth | Concurrency | PP tok/s ↑<br>mirmir / llama.cpp | TG tok/s ↑<br>mirmir / llama.cpp | TTFT ms ↓<br>mirmir / llama.cpp |
|---:|---:|---:|---:|---:|
| 0 | 1 | 1,024.1 / 692.4 | 30.17 / 29.93 | 2,010 / 2,971 |
| 0 | 2 | 942.7 / 743.7 | 53.70 / 43.21 | 4,367 / 5,497 |
| 0 | 10 | 874.3 / 751.5 | 100.11 / 38.89 | 23,524 / 19,532 |
| 4,096 | 1 | 852.5 / 702.9 | 29.36 / 29.74 | 2,405 / 2,914 |
| 4,096 | 2 | 791.2 / 653.5 | 49.20 / 41.60 | 5,178 / 6,008 |
| 4,096 | 10 | 730.3 / 387.9 | 72.81 / 21.79 | 28,256 / 33,004 |

## Qwen3-8B Q4_K_M

GGUF file `Qwen3-8B-Q4_K_M.gguf`; 17 of 20 cells completed on both engines.

| Depth | Concurrency | PP tok/s ↑<br>mirmir / llama.cpp | TG tok/s ↑<br>mirmir / llama.cpp | TTFT ms ↓<br>mirmir / llama.cpp |
|---:|---:|---:|---:|---:|
| 0 | 1 | 1,704.1 / 1,018.0 | 47.39 / 48.15 | 1,228 / 2,065 |
| 0 | 2 | 1,565.5 / 1,078.3 | 84.53 / 70.50 | 2,630 / 3,799 |
| 0 | 5 | 1,355.0 / 1,162.8 | 144.34 / 93.71 | 7,589 / 8,389 |
| 0 | 10 | 1,373.7 / 1,115.5 | 159.17 / 64.86 | 14,967 / 14,308 |
| 4,096 | 1 | 1,296.4 / 962.8 | 42.96 / 42.64 | 1,607 / 2,177 |
| 4,096 | 2 | 1,126.4 / 854.1 | 68.79 / 61.33 | 3,637 / 4,780 |
| 4,096 | 5 | 1,133.8 / 831.6 | 104.16 / 65.45 | 9,032 / 11,646 |
| 4,096 | 10 | 1,070.0 / 793.4 | 114.12 / 44.28 | 19,262 / 19,927 |
| 8,192 | 1 | 905.5 / 761.0 | 37.57 / 37.82 | 2,291 / 2,749 |
| 8,192 | 2 | 959.6 / 693.2 | 58.29 / 52.44 | 4,268 / 5,890 |
| 8,192 | 5 | 946.3 / 660.6 | 84.65 / 51.72 | 10,823 / 14,635 |
| 8,192 | 10 | 935.3 / 326.6 | 82.82 / 19.76 | 21,911 / 38,607 |
| 16,384 | 1 | 680.0 / 507.5 | 32.15 / 29.63 | 3,044 / 4,107 |
| 16,384 | 2 | 731.5 / 492.7 | 46.74 / 39.26 | 5,599 / 8,292 |
| 16,384 | 5 | 705.5 / 228.6 | 54.26 / 21.44 | 14,520 / 36,306 |
| 16,384 | 10 | 208.6 / failed | 18.15 / failed | 48,415 / failed |
| 32,768 | 1 | 454.4 / 322.0 | 24.47 / 21.88 | 4,554 / 6,459 |
| 32,768 | 2 | 487.1 / 306.0 | 32.51 / 25.43 | 8,414 / 13,349 |
| 32,768 | 5 | 86.3 / failed | 9.85 / failed | 71,715 / failed |
| 32,768 | 10 | 57.7 / missing | 3.96 / missing | 171,575 / missing |

## Qwen3-8B Q8_0

GGUF file `Qwen3-8B-Q8_0.gguf`; 6 of 6 cells completed on both engines.

| Depth | Concurrency | PP tok/s ↑<br>mirmir / llama.cpp | TG tok/s ↑<br>mirmir / llama.cpp | TTFT ms ↓<br>mirmir / llama.cpp |
|---:|---:|---:|---:|---:|
| 0 | 1 | 1,510.3 / 1,334.6 | 32.05 / 32.17 | 1,394 / 1,605 |
| 0 | 2 | 1,420.2 / 1,269.6 | 59.94 / 55.94 | 2,895 / 3,222 |
| 0 | 10 | 1,454.6 / 1,159.8 | 145.10 / 66.18 | 14,135 / 13,750 |
| 4,096 | 1 | 1,317.2 / 997.1 | 29.90 / 28.34 | 1,589 / 2,125 |
| 4,096 | 2 | 1,223.3 / 883.1 | 52.12 / 47.77 | 3,348 / 4,618 |
| 4,096 | 10 | 1,039.5 / 811.9 | 104.31 / 44.64 | 20,509 / 19,457 |

## Llama 3.1 8B Instruct Q4_K_M

GGUF file `Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf`; 6 of 6 cells completed on both engines.

| Depth | Concurrency | PP tok/s ↑<br>mirmir / llama.cpp | TG tok/s ↑<br>mirmir / llama.cpp | TTFT ms ↓<br>mirmir / llama.cpp |
|---:|---:|---:|---:|---:|
| 0 | 1 | 1,649.6 / 1,262.0 | 48.70 / 50.62 | 1,263 / 1,652 |
| 0 | 2 | 1,573.6 / 1,241.5 | 86.49 / 79.34 | 2,651 / 3,302 |
| 0 | 10 | 1,401.3 / 1,122.4 | 165.89 / 55.11 | 14,866 / 11,593 |
| 4,096 | 1 | 1,295.2 / 983.2 | 44.70 / 44.11 | 1,584 / 2,085 |
| 4,096 | 2 | 1,148.3 / 885.8 | 71.34 / 62.10 | 3,568 / 4,584 |
| 4,096 | 10 | 1,177.7 / 819.6 | 116.89 / 39.56 | 17,390 / 15,710 |

## Mistral 7B Instruct v0.3 Q4_K_M

GGUF file `Mistral-7B-Instruct-v0.3-Q4_K_M.gguf`; 6 of 6 cells completed on both engines.

| Depth | Concurrency | PP tok/s ↑<br>mirmir / llama.cpp | TG tok/s ↑<br>mirmir / llama.cpp | TTFT ms ↓<br>mirmir / llama.cpp |
|---:|---:|---:|---:|---:|
| 0 | 1 | 1,728.5 / 1,284.2 | 51.84 / 53.88 | 1,188 / 1,599 |
| 0 | 2 | 1,664.6 / 1,255.4 | 92.49 / 85.63 | 2,467 / 3,247 |
| 0 | 10 | 1,430.9 / 1,123.5 | 177.17 / 56.68 | 14,342 / 11,534 |
| 4,096 | 1 | 1,398.9 / 994.8 | 46.63 / 46.65 | 1,466 / 2,060 |
| 4,096 | 2 | 1,233.1 / 900.3 | 75.56 / 66.25 | 3,322 / 4,528 |
| 4,096 | 10 | 1,219.0 / 816.3 | 120.72 / 39.87 | 16,801 / 15,776 |

`failed`: llama-benchy exited with an error against llama-server; `missing`:
the cell did not run after that failure. Qwen3-8B Q4_K_M's 16,384- and
32,768-token cells at concurrency 5 and 10 are where mirmir is weakest; they
are left out of the ratios where llama.cpp has no value.
