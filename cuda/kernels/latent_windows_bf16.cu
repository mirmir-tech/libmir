#include <cuda_bf16.h>

// Expanded latent attention over a context longer than the expansion holds
// runs once per context window; these kernels combine the windows. Each
// window's attention leaves `[tokens, heads, head_dim]` outputs normalized
// over its keys and their log-sum-exp `[heads, tokens]`; the running result
// keeps FP32 outputs `[tokens, heads, value_dim]` and log-sum-exps.

// One block per (token, head) row: folds a window into the running result,
// or starts it from the first window.
extern "C" __global__ void libmir_cuda_latent_window_merge_bf16(
    const __nv_bfloat16* window, const float* window_lse, float* merged,
    float* merged_lse, unsigned int tokens, unsigned int heads,
    unsigned int value_dim, unsigned int head_dim, unsigned int first) {
  const unsigned int row = blockIdx.x;
  if (row >= tokens * heads) return;
  const unsigned int token = row / heads;
  const unsigned int head = row % heads;
  const unsigned int statistic = head * tokens + token;
  const float incoming = window_lse[statistic];
  float keep = 0.0f;
  float take = 1.0f;
  if (first == 0u) {
    const float current = merged_lse[statistic];
    const float peak = fmaxf(current, incoming);
    float total = peak;
    if (isfinite(peak)) {
      total = peak + logf(expf(current - peak) + expf(incoming - peak));
      keep = expf(current - total);
      take = expf(incoming - total);
    } else if (current == peak) {
      keep = 1.0f;
      take = 0.0f;
    } else {
      keep = 0.0f;
      take = 1.0f;
    }
    __syncthreads();
    if (threadIdx.x == 0u) merged_lse[statistic] = total;
  } else if (threadIdx.x == 0u) {
    merged_lse[statistic] = incoming;
  }
  const size_t source = size_t(row) * head_dim;
  const size_t target = size_t(row) * value_dim;
  for (unsigned int column = threadIdx.x; column < value_dim; column += blockDim.x) {
    const float value = __bfloat162float(window[source + column]);
    merged[target + column] =
        first == 0u ? fmaf(merged[target + column], keep, value * take) : value;
  }
}

// The merged outputs as BF16 `[tokens, heads * value_dim]` rows.
extern "C" __global__ void libmir_cuda_latent_window_finish_bf16(
    const float* merged, __nv_bfloat16* output, unsigned int elements) {
  const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < elements) output[index] = __float2bfloat16_rn(merged[index]);
}
