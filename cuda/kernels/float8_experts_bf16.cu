// Gathered BF16-by-E4M3 projections from a bank of block-scaled FP8
// experts: every assignment multiplies its input row by the matrix its
// router selected. Model values are stored E4M3 values times one F32 scale
// per `row_block x column_block` tile (DeepSeek-style `weight_scale_inv`).
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace {
constexpr unsigned int kWarps = 8;
constexpr unsigned int kRowsPerWarp = 4;
constexpr unsigned int kBytesPerLane = 16;

__device__ __forceinline__ float e4m3(unsigned int bits) {
  __nv_fp8_e4m3 value;
  value.__x = static_cast<__nv_fp8_storage_t>(bits & 0xffu);
  return static_cast<float>(value);
}

// Dot product of 16 E4M3 bytes with 16 staged input values.
__device__ __forceinline__ float dot16(uint4 packed, const float* input) {
  const unsigned int words[4] = {packed.x, packed.y, packed.z, packed.w};
  float sum = 0.0f;
#pragma unroll
  for (unsigned int word = 0; word < 4; ++word) {
#pragma unroll
    for (unsigned int byte = 0; byte < 4; ++byte) {
      sum += e4m3(words[word] >> (byte * 8u)) * input[word * 4u + byte];
    }
  }
  return sum;
}
}  // namespace

extern "C" __global__ void libmir_cuda_float8_experts_gathered_bf16(
    const __nv_bfloat16* input, const unsigned char* weight,
    const float* scales, const unsigned int* selected,
    __nv_bfloat16* output, unsigned int assignments, unsigned int experts,
    unsigned int rows, unsigned int columns,
    unsigned int selections_per_input, unsigned int scale_rows,
    unsigned int scale_columns, unsigned int row_block,
    unsigned int column_block) {
  extern __shared__ float staged[];
  const unsigned int assignment = blockIdx.y;
  if (assignment >= assignments) return;
  const unsigned int expert = selected[assignment];
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int warp = threadIdx.x >> 5u;
  const unsigned int first_row =
      (blockIdx.x * kWarps + warp) * kRowsPerWarp;
  if (expert >= experts) {
    // A masked selection contributes nothing.
    if (lane < kRowsPerWarp && first_row + lane < rows) {
      output[static_cast<size_t>(assignment) * rows + first_row + lane] =
          __float2bfloat16(0.0f);
    }
    return;
  }
  const __nv_bfloat16* row_input =
      input + static_cast<size_t>(assignment / selections_per_input) * columns;
  for (unsigned int column = threadIdx.x; column < columns;
       column += blockDim.x) {
    staged[column] = __bfloat162float(row_input[column]);
  }
  __syncthreads();

  const unsigned char* matrix =
      weight + static_cast<size_t>(expert) * rows * columns;
  const float* matrix_scales =
      scales + static_cast<size_t>(expert) * scale_rows * scale_columns;
#pragma unroll
  for (unsigned int item = 0; item < kRowsPerWarp; ++item) {
    const unsigned int row = first_row + item;
    if (row >= rows) break;
    const uint4* row_weight =
        reinterpret_cast<const uint4*>(matrix + static_cast<size_t>(row) * columns);
    const float* row_scales = matrix_scales + (row / row_block) * scale_columns;
    float sum = 0.0f;
    for (unsigned int chunk = lane; chunk * kBytesPerLane < columns;
         chunk += 32u) {
      const unsigned int column = chunk * kBytesPerLane;
      sum += dot16(__ldg(row_weight + chunk), staged + column) *
             row_scales[column / column_block];
    }
#pragma unroll
    for (unsigned int offset = 16u; offset > 0u; offset >>= 1u) {
      sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0u) {
      output[static_cast<size_t>(assignment) * rows + row] =
          __float2bfloat16(sum);
    }
  }
}
