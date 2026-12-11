// Few-token products with block-scaled E4M3 weights (one scale per
// `scale_row_size x scale_group_size` tile, DeepSeek-style
// `weight_scale_inv`): decode reads every weight byte once, so one warp
// owns one output row and streams it in 16-byte runs while every token's
// BF16 activations come from L1.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace {
constexpr unsigned int kWarps = 8;
constexpr unsigned int kMaxTokens = 8;
constexpr unsigned int kRunBytes = 16;
constexpr unsigned int kUnroll = 4;

template <typename Scale>
__device__ __forceinline__ float scale_value(Scale value);

template <>
__device__ __forceinline__ float scale_value(float value) {
  return value;
}

template <>
__device__ __forceinline__ float scale_value(__nv_bfloat16 value) {
  return __bfloat162float(value);
}

__device__ __forceinline__ uint4 stream_load(const uint4* address) {
  uint4 value;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
               : "l"(address));
  return value;
}

// Sixteen E4M3 codes widened to F32.
__device__ __forceinline__ void widen(uint4 packed, float* values) {
  const unsigned int words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
  for (unsigned int word = 0; word < 4; ++word) {
#pragma unroll
    for (unsigned int half = 0; half < 2; ++half) {
      const __half2_raw raw = __nv_cvt_fp8x2_to_halfraw2(
          static_cast<__nv_fp8x2_storage_t>(words[word] >> (half * 16u)),
          __NV_E4M3);
      const float2 pair = __half22float2(*reinterpret_cast<const __half2*>(&raw));
      values[word * 4u + half * 2u] = pair.x;
      values[word * 4u + half * 2u + 1u] = pair.y;
    }
  }
}

// Dot product of sixteen widened weights with sixteen BF16 activations.
__device__ __forceinline__ float dot16(const float* weights,
                                       const __nv_bfloat16* input) {
  const uint4* packed = reinterpret_cast<const uint4*>(input);
  float sum = 0.0f;
#pragma unroll
  for (unsigned int part = 0; part < 2; ++part) {
    const uint4 bits = __ldg(packed + part);
    const unsigned int words[4] = {bits.x, bits.y, bits.z, bits.w};
#pragma unroll
    for (unsigned int word = 0; word < 4; ++word) {
      const float2 pair = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162*>(&words[word]));
      sum = fmaf(weights[part * 8u + word * 2u], pair.x, sum);
      sum = fmaf(weights[part * 8u + word * 2u + 1u], pair.y, sum);
    }
  }
  return sum;
}

template <typename Scale>
__device__ __forceinline__ void block_vector(
    const __nv_bfloat16* __restrict__ input,
    const unsigned char* __restrict__ weight, const Scale* __restrict__ scales,
    const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ output,
    unsigned int tokens, unsigned int rows, unsigned int columns,
    unsigned int scale_columns, unsigned int scale_row_size,
    unsigned int scale_group_size, unsigned int has_bias) {
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int row = blockIdx.x * kWarps + (threadIdx.x >> 5u);
  if (row >= rows) return;
  const uint4* row_weight =
      reinterpret_cast<const uint4*>(weight + static_cast<size_t>(row) * columns);
  const Scale* row_scales = scales + (row / scale_row_size) * scale_columns;
  const unsigned int runs = columns / kRunBytes;
  float sums[kMaxTokens] = {};
  for (unsigned int first = lane; first < runs; first += 32u * kUnroll) {
    uint4 packed[kUnroll];
#pragma unroll
    for (unsigned int step = 0; step < kUnroll; ++step) {
      const unsigned int run = first + step * 32u;
      packed[step] = run < runs ? stream_load(row_weight + run) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (unsigned int step = 0; step < kUnroll; ++step) {
      const unsigned int run = first + step * 32u;
      if (run >= runs) break;
      const unsigned int column = run * kRunBytes;
      float widened[kRunBytes];
      widen(packed[step], widened);
      const float scale = scale_value(row_scales[column / scale_group_size]);
#pragma unroll
      for (unsigned int token = 0; token < kMaxTokens; ++token) {
        if (token < tokens) {
          sums[token] = fmaf(
              scale,
              dot16(widened, input + static_cast<size_t>(token) * columns + column),
              sums[token]);
        }
      }
    }
  }
#pragma unroll
  for (unsigned int token = 0; token < kMaxTokens; ++token) {
    if (token >= tokens) break;
    float sum = sums[token];
#pragma unroll
    for (unsigned int offset = 16u; offset > 0u; offset >>= 1u) {
      sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    if (lane == token) {
      if (has_bias != 0u) sum += __bfloat162float(bias[row]);
      output[static_cast<size_t>(token) * rows + row] = __float2bfloat16_rn(sum);
    }
  }
}
}  // namespace

extern "C" __global__ void __launch_bounds__(kWarps * 32)
    libmir_cuda_direct_fp8_block_vector_f32_scale(
        const __nv_bfloat16* input, const unsigned char* weight,
        const float* scales, const __nv_bfloat16* bias,
        __nv_bfloat16* output, unsigned int tokens, unsigned int rows,
        unsigned int columns, unsigned int scale_columns,
        unsigned int scale_row_size, unsigned int scale_group_size,
        unsigned int has_bias) {
  block_vector(input, weight, scales, bias, output, tokens, rows, columns,
               scale_columns, scale_row_size, scale_group_size, has_bias);
}

extern "C" __global__ void __launch_bounds__(kWarps * 32)
    libmir_cuda_direct_fp8_block_vector_bf16_scale(
        const __nv_bfloat16* input, const unsigned char* weight,
        const __nv_bfloat16* scales, const __nv_bfloat16* bias,
        __nv_bfloat16* output, unsigned int tokens, unsigned int rows,
        unsigned int columns, unsigned int scale_columns,
        unsigned int scale_row_size, unsigned int scale_group_size,
        unsigned int has_bias) {
  block_vector(input, weight, scales, bias, output, tokens, rows, columns,
               scale_columns, scale_row_size, scale_group_size, has_bias);
}
