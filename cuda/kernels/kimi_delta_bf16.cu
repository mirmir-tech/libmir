#include <cuda_bf16.h>

// Kimi Delta Attention (Kimi Linear): Gated DeltaNet's delta rule whose state
// decays per key channel instead of per head. Per head, with state S
// [value_dim, key_dim]:
//   S <- diag(exp g_t) S;  v' = v_t - S k_t;  S += beta_t v' k_t^T;  o_t = S q_t
// Queries and keys arrive convolved and normalized as for Gated DeltaNet;
// equal query, key and value heads; `[tokens, heads, dim]` row-major.

// mixed[t] = [query[t] | key[t] | value[t]], queries and keys `key_width`
// wide, values `value_width`: the layout the shared Gated DeltaNet
// convolution reads.
extern "C" __global__ void libmir_cuda_kimi_delta_interleave_bf16(
    const __nv_bfloat16* query, const __nv_bfloat16* key,
    const __nv_bfloat16* value, __nv_bfloat16* mixed, unsigned int tokens,
    unsigned int key_width, unsigned int value_width) {
  const unsigned long long row =
      2ull * static_cast<unsigned long long>(key_width) + value_width;
  const unsigned long long index =
      static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= static_cast<unsigned long long>(tokens) * row) return;
  const unsigned long long token = index / row;
  const unsigned long long column = index % row;
  const unsigned long long double_key = 2ull * static_cast<unsigned long long>(key_width);
  mixed[index] = column < key_width ? query[token * key_width + column]
      : column < double_key         ? key[token * key_width + (column - key_width)]
                                    : value[token * value_width + (column - double_key)];
}

// The decay exp(-exp(A_log[h]) * softplus(f + dt_bias[c])) of every key
// channel `c` of head `h` (`f` the low-rank decay projection, `[tokens,
// heads * key_dim]`) and the update sigmoid(b) of every head (`b` `[tokens,
// heads]`). One thread per (token, channel); a head's first channel also
// writes its update.
extern "C" __global__ void libmir_cuda_kimi_delta_gates_bf16(
    const __nv_bfloat16* decay_projection, const __nv_bfloat16* beta,
    const float* a_log, const float* dt_bias, float* decay, float* update,
    unsigned int tokens, unsigned int heads, unsigned int key_dim) {
  const unsigned long long channels =
      static_cast<unsigned long long>(heads) * key_dim;
  const unsigned long long index =
      static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= static_cast<unsigned long long>(tokens) * channels) return;
  const unsigned long long channel = index % channels;
  const unsigned long long head = channel / key_dim;
  const float parameter = __bfloat162float(decay_projection[index]) + dt_bias[channel];
  const float softplus = fmaxf(parameter, 0.0f) + log1pf(expf(-fabsf(parameter)));
  decay[index] = expf(-expf(a_log[head]) * softplus);
  if (channel % key_dim == 0u) {
    const unsigned long long gate = index / channels * heads + head;
    update[gate] = 1.0f / (1.0f + expf(-__bfloat162float(beta[gate])));
  }
}

// The update sigmoid(b) of every head (`b` `[tokens, heads]`), without
// materializing per-channel decay when the chunked prefill computes decay
// directly from `decay_projection`.
extern "C" __global__ void libmir_cuda_kimi_delta_update_bf16(
    const __nv_bfloat16* beta, float* update, unsigned int tokens,
    unsigned int heads) {
  const unsigned long long index =
      static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= static_cast<unsigned long long>(tokens) * heads) return;
  update[index] = 1.0f / (1.0f + expf(-__bfloat162float(beta[index])));
}

__device__ __forceinline__ float kimi_delta_warp_sum(float value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffffu, value, offset);
  }
  return value;
}

// One warp per (row, head, `value_slots` value columns); every lane keeps
// `key_slots` key channels of those state rows in registers, and the keys,
// queries and decays it loads once per token serve every column. `rows`
// sequences of `tokens` tokens each, packed `[rows * tokens, heads, dim]`,
// with states `[rows, heads, value_dim, key_dim]`.
template <unsigned int key_slots, unsigned int value_slots>
__device__ __forceinline__ void kimi_delta_recurrence(
    const __nv_bfloat16* __restrict__ query, const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value, const float* __restrict__ decay,
    const float* __restrict__ update, float* __restrict__ state,
    __nv_bfloat16* __restrict__ output, unsigned int rows, unsigned int tokens,
    unsigned int heads, unsigned int key_dim, unsigned int value_dim) {
  const unsigned int row = blockIdx.x;
  const unsigned int lane = threadIdx.x;
  const unsigned int value_base = (blockIdx.y * blockDim.y + threadIdx.y) * value_slots;
  const unsigned int head = blockIdx.z;
  if (row >= rows || value_base >= value_dim || head >= heads) return;
  const size_t state_base = (size_t(row) * heads + head) * value_dim * key_dim;
  float memory[value_slots][key_slots];
#pragma unroll
  for (unsigned int column = 0; column < value_slots; ++column) {
#pragma unroll
    for (unsigned int slot = 0; slot < key_slots; ++slot) {
      const unsigned int value_index = value_base + column;
      memory[column][slot] = value_index < value_dim
          ? state[state_base + size_t(value_index) * key_dim + lane + slot * 32u]
          : 0.0f;
    }
  }
  for (unsigned int time = 0; time < tokens; ++time) {
    const size_t packed = size_t(row) * tokens + time;
    const size_t key_base = (packed * heads + head) * key_dim;
    float keys[key_slots];
    float queries[key_slots];
    float decays[key_slots];
#pragma unroll
    for (unsigned int slot = 0; slot < key_slots; ++slot) {
      const unsigned int dimension = lane + slot * 32u;
      keys[slot] = __bfloat162float(key[key_base + dimension]);
      queries[slot] = __bfloat162float(query[key_base + dimension]);
      decays[slot] = decay[key_base + dimension];
    }
    const float step_update = update[packed * heads + head];
    const size_t value_row = (packed * heads + head) * value_dim;
#pragma unroll
    for (unsigned int column = 0; column < value_slots; ++column) {
      float projection = 0.0f;
#pragma unroll
      for (unsigned int slot = 0; slot < key_slots; ++slot) {
        memory[column][slot] *= decays[slot];
        projection = fmaf(memory[column][slot], keys[slot], projection);
      }
      projection = kimi_delta_warp_sum(projection);
      const unsigned int value_index = value_base + column;
      const float target =
          value_index < value_dim ? __bfloat162float(value[value_row + value_index]) : 0.0f;
      const float delta =
          __shfl_sync(0xffffffffu, (target - projection) * step_update, 0);
      float result = 0.0f;
#pragma unroll
      for (unsigned int slot = 0; slot < key_slots; ++slot) {
        memory[column][slot] = fmaf(keys[slot], delta, memory[column][slot]);
        result = fmaf(memory[column][slot], queries[slot], result);
      }
      result = kimi_delta_warp_sum(result);
      if (lane == 0u && value_index < value_dim) {
        output[value_row + value_index] = __float2bfloat16_rn(result);
      }
    }
  }
#pragma unroll
  for (unsigned int column = 0; column < value_slots; ++column) {
    const unsigned int value_index = value_base + column;
    if (value_index >= value_dim) continue;
#pragma unroll
    for (unsigned int slot = 0; slot < key_slots; ++slot) {
      state[state_base + size_t(value_index) * key_dim + lane + slot * 32u] =
          memory[column][slot];
    }
  }
}

// One kernel per value tile: one column per warp for decode, where rows
// supply the parallelism, and several for prefill.
#define LIBMIR_KIMI_DELTA_CASE(key_slots, value_slots)                              \
  case 32u * key_slots:                                                             \
    return kimi_delta_recurrence<key_slots, value_slots>(                           \
        query, key, value, decay, update, state, output, rows, tokens, heads,      \
        key_dim, value_dim);
#define LIBMIR_KIMI_DELTA_KERNEL(name, value_slots)                                 \
  extern "C" __global__ void name(                                                  \
      const __nv_bfloat16* query, const __nv_bfloat16* key,                         \
      const __nv_bfloat16* value, const float* decay, const float* update,           \
      float* state, __nv_bfloat16* output, unsigned int rows, unsigned int tokens,  \
      unsigned int heads, unsigned int key_dim, unsigned int value_dim) {           \
    switch (key_dim) {                                                               \
      LIBMIR_KIMI_DELTA_CASE(1, value_slots)                                         \
      LIBMIR_KIMI_DELTA_CASE(2, value_slots)                                         \
      LIBMIR_KIMI_DELTA_CASE(3, value_slots)                                         \
      LIBMIR_KIMI_DELTA_CASE(4, value_slots)                                         \
      LIBMIR_KIMI_DELTA_CASE(5, value_slots)                                         \
      LIBMIR_KIMI_DELTA_CASE(6, value_slots)                                         \
      LIBMIR_KIMI_DELTA_CASE(7, value_slots)                                         \
      LIBMIR_KIMI_DELTA_CASE(8, value_slots)                                         \
    }                                                                                \
  }

LIBMIR_KIMI_DELTA_KERNEL(libmir_cuda_kimi_delta_recurrence_bf16, 1)
LIBMIR_KIMI_DELTA_KERNEL(libmir_cuda_kimi_delta_recurrence_tiled_2_bf16, 2)
#undef LIBMIR_KIMI_DELTA_KERNEL
#undef LIBMIR_KIMI_DELTA_CASE

// The output RMSNorm(o) * weight * sigmoid(gate) of every `[columns]` head
// row (`rows` = tokens * heads); the gate has the output's layout.
extern "C" __global__ void libmir_cuda_kimi_delta_norm_gate_bf16(
    const __nv_bfloat16* input, const __nv_bfloat16* gate,
    const __nv_bfloat16* weight, __nv_bfloat16* output, unsigned int rows,
    unsigned int columns, float epsilon) {
  const unsigned int row = blockIdx.x;
  if (row >= rows) return;
  __shared__ float warps[32];
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int warp = threadIdx.x >> 5u;
  const size_t base = size_t(row) * columns;
  float sum = 0.0f;
  for (unsigned int column = threadIdx.x; column < columns; column += blockDim.x) {
    const float value = __bfloat162float(input[base + column]);
    sum = fmaf(value, value, sum);
  }
  sum = kimi_delta_warp_sum(sum);
  if (lane == 0u) warps[warp] = sum;
  __syncthreads();
  if (warp == 0u) {
    sum = lane < (blockDim.x + 31u) / 32u ? warps[lane] : 0.0f;
    sum = kimi_delta_warp_sum(sum);
    if (lane == 0u) warps[0] = rsqrtf(sum / columns + epsilon);
  }
  __syncthreads();
  for (unsigned int column = threadIdx.x; column < columns; column += blockDim.x) {
    const __nv_bfloat16 normalized = __float2bfloat16_rn(
        __bfloat162float(input[base + column]) * warps[0] * __bfloat162float(weight[column]));
    const float activated = 1.0f / (1.0f + __expf(-__bfloat162float(gate[base + column])));
    output[base + column] = __float2bfloat16_rn(activated * __bfloat162float(normalized));
  }
}
