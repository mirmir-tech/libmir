// Activations of block-scaled E4M3 experts: compact rows quantized to E4M3
// with one F32 multiplier per 128 columns (the 1x128 granularity of the
// grouped product), and the gated activation over `[gate | up]` rows.
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace {
constexpr unsigned int kGroup = 128u;
constexpr unsigned int kPerLane = kGroup / 32u;
constexpr float kE4M3Max = 448.0f;
constexpr float kMinScale = 1.0f / (kE4M3Max * 512.0f);

__device__ __forceinline__ float activate(float gate, float up,
                                          unsigned int activation) {
  if (activation == 0u) {
    const float inner = 0.7978845608f * (gate + 0.044715f * gate * gate * gate);
    return 0.5f * gate * (1.0f + tanhf(inner)) * up;
  }
  return gate / (1.0f + __expf(-gate)) * up;
}

// One warp quantizes one 128-column group: every lane holds four values.
__device__ __forceinline__ void quantize_group(const float (&values)[kPerLane],
                                               unsigned char* output,
                                               float* scale) {
  const unsigned int lane = threadIdx.x & 31u;
  float maximum = 0.0f;
#pragma unroll
  for (unsigned int index = 0; index < kPerLane; ++index) {
    maximum = fmaxf(maximum, fabsf(values[index]));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, offset));
  }
  const float multiplier = fmaxf(maximum / kE4M3Max, kMinScale);
  const float inverse = 1.0f / multiplier;
  unsigned int packed = 0u;
#pragma unroll
  for (unsigned int index = 0; index < kPerLane; ++index) {
    const float value =
        fminf(kE4M3Max, fmaxf(-kE4M3Max, values[index] * inverse));
    packed |= static_cast<unsigned int>(__nv_fp8_e4m3(value).__x)
              << (8u * index);
  }
  reinterpret_cast<unsigned int*>(output)[lane] = packed;
  if (lane == 0u) *scale = multiplier;
}

// The warp's (row, group) pair; false past the last row.
__device__ __forceinline__ bool locate(unsigned int features, unsigned int rows,
                                       unsigned int* row, unsigned int* group) {
  const unsigned int groups = features / kGroup;
  const unsigned long long warp =
      (static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x) /
      32u;
  if (warp >= static_cast<unsigned long long>(rows) * groups) return false;
  *row = static_cast<unsigned int>(warp / groups);
  *group = static_cast<unsigned int>(warp % groups);
  return true;
}
}  // namespace

// Compact row `r` copies token `assignments[r] / selected_count`; a row
// without a token (past the routed ones) quantizes zeros.
extern "C" __global__ void libmir_cuda_float8_experts_quantize_compact(
    const __nv_bfloat16* input, const unsigned int* assignments,
    unsigned char* output, float* scales, unsigned int features,
    unsigned int tokens, unsigned int selected_count, unsigned int routes) {
  unsigned int row, group;
  if (!locate(features, routes, &row, &group)) return;
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int token = assignments[row] / selected_count;
  const unsigned int column = group * kGroup + lane * kPerLane;
  float values[kPerLane] = {};
  if (token < tokens) {
    const __nv_bfloat16* source =
        input + static_cast<unsigned long long>(token) * features + column;
#pragma unroll
    for (unsigned int index = 0; index < kPerLane; ++index) {
      values[index] = __bfloat162float(source[index]);
    }
  }
  const unsigned long long base =
      static_cast<unsigned long long>(row) * features + group * kGroup;
  quantize_group(values, output + base,
                 scales + static_cast<unsigned long long>(row) *
                              (features / kGroup) + group);
}

// `fused` rows are `[gate (features) | up (features)]`.
extern "C" __global__ void libmir_cuda_float8_experts_activate_quantize(
    const __nv_bfloat16* fused, unsigned char* output, float* scales,
    unsigned int features, unsigned int routes, unsigned int activation) {
  unsigned int row, group;
  if (!locate(features, routes, &row, &group)) return;
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int column = group * kGroup + lane * kPerLane;
  const __nv_bfloat16* gate =
      fused + static_cast<unsigned long long>(row) * features * 2u + column;
  float values[kPerLane];
#pragma unroll
  for (unsigned int index = 0; index < kPerLane; ++index) {
    values[index] = activate(__bfloat162float(gate[index]),
                             __bfloat162float(gate[features + index]),
                             activation);
  }
  const unsigned long long base =
      static_cast<unsigned long long>(row) * features + group * kGroup;
  quantize_group(values, output + base,
                 scales + static_cast<unsigned long long>(row) *
                              (features / kGroup) + group);
}

extern "C" __global__ void libmir_cuda_float8_experts_activate_bf16(
    const __nv_bfloat16* fused, __nv_bfloat16* output, unsigned int features,
    unsigned int routes, unsigned int activation) {
  const unsigned long long index =
      static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= static_cast<unsigned long long>(routes) * features) return;
  const unsigned long long row = index / features;
  const unsigned long long column = index - row * features;
  const __nv_bfloat16* gate = fused + row * features * 2u + column;
  output[index] = __float2bfloat16(activate(
      __bfloat162float(gate[0]), __bfloat162float(gate[features]), activation));
}

// Rows quantized in place order, for dense block-scaled projections.
extern "C" __global__ void libmir_cuda_float8_quantize_rows(
    const __nv_bfloat16* input, unsigned char* output, float* scales,
    unsigned int features, unsigned int rows) {
  unsigned int row, group;
  if (!locate(features, rows, &row, &group)) return;
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned long long base =
      static_cast<unsigned long long>(row) * features + group * kGroup;
  const __nv_bfloat16* source = input + base + lane * kPerLane;
  float values[kPerLane];
#pragma unroll
  for (unsigned int index = 0; index < kPerLane; ++index) {
    values[index] = __bfloat162float(source[index]);
  }
  quantize_group(values, output + base,
                 scales + static_cast<unsigned long long>(row) *
                              (features / kGroup) + group);
}

extern "C" __global__ void libmir_cuda_float8_scales_bf16_to_f32(
    const __nv_bfloat16* input, float* output, unsigned int count) {
  const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count) output[index] = __bfloat162float(input[index]);
}
