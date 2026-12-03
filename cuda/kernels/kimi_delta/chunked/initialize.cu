#include <cuda_bf16.h>

// The chunked Kimi Delta kernels write only the lower block triangles of the
// key-key and query-key matrices and of the inverse; their consumers load
// whole 64 x 64 tiles, so every other entry must be zero. One thread per
// entry of the `elements` shared by all three.
extern "C" __global__ void libmir_cuda_kimi_delta_chunked_initialize(
    float* key_key, float* query_key, __nv_bfloat16* inverse, unsigned int elements) {
  const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= elements) return;
  key_key[index] = 0.0f;
  query_key[index] = 0.0f;
  inverse[index] = __float2bfloat16(0.0f);
}
