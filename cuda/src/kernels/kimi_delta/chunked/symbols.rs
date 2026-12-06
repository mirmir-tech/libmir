//! Launch signatures of the ahead-of-time chunked KDA kernels: vLLM's FLA
//! kernels with `None` arguments and compile-time constants removed, ending
//! in Triton's two scratch pointers.

use mircuda::{DeviceBuffer, bf16, cuda_export};

cuda_export!(pub(super) Gate = "kda_gate_cumsum_fwd_kernel"(
    decay_projection: &DeviceBuffer<bf16>, a_log: &DeviceBuffer<f32>,
    cumulative: &mut DeviceBuffer<f32>, dt_bias: &DeviceBuffer<f32>,
    lengths: &DeviceBuffer<i32>, chunk_indices: &DeviceBuffer<i32>,
    cumsum_scale: f32, lower_bound: f32, softplus_beta: f32, softplus_threshold: f32,
    tokens: u32, global_scratch: u64, profile_scratch: u64,
));

cuda_export!(pub(super) KktInter = "chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_inter"(
    query: &DeviceBuffer<bf16>, key: &DeviceBuffer<bf16>, cumulative: &DeviceBuffer<f32>,
    update: &DeviceBuffer<f32>, key_key: &mut DeviceBuffer<f32>,
    query_key: &mut DeviceBuffer<f32>, scale: f32, lengths: &DeviceBuffer<i32>,
    chunk_indices: &DeviceBuffer<i32>, tokens: u32, global_scratch: u64, profile_scratch: u64,
));

cuda_export!(pub(super) KktIntra = "chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra"(
    query: &DeviceBuffer<bf16>, key: &DeviceBuffer<bf16>, cumulative: &DeviceBuffer<f32>,
    update: &DeviceBuffer<f32>, key_key: &mut DeviceBuffer<f32>,
    query_key: &mut DeviceBuffer<f32>, scale: f32, lengths: &DeviceBuffer<i32>,
    chunk_indices: &DeviceBuffer<i32>, tokens: u32, global_scratch: u64, profile_scratch: u64,
));

cuda_export!(pub(super) Solve = "merge_16x16_to_64x64_inverse_kernel"(
    key_key: &DeviceBuffer<f32>, inverse: &mut DeviceBuffer<bf16>,
    lengths: &DeviceBuffer<i32>, chunk_indices: &DeviceBuffer<i32>, tokens: u32,
    global_scratch: u64, profile_scratch: u64,
));

cuda_export!(pub(super) Uw = "recompute_w_u_fwd_kernel"(
    key: &DeviceBuffer<bf16>, decayed_key: &mut DeviceBuffer<bf16>,
    value: &DeviceBuffer<bf16>, update: &DeviceBuffer<f32>, w: &mut DeviceBuffer<bf16>,
    u: &mut DeviceBuffer<bf16>, inverse: &DeviceBuffer<bf16>, cumulative: &DeviceBuffer<f32>,
    lengths: &DeviceBuffer<i32>, chunk_indices: &DeviceBuffer<i32>, tokens: u32,
    global_scratch: u64, profile_scratch: u64,
));

cuda_export!(pub(super) H = "chunk_gated_delta_rule_fwd_kernel_h_blockdim64"(
    decayed_key: &DeviceBuffer<bf16>, u: &DeviceBuffer<bf16>, w: &DeviceBuffer<bf16>,
    value: &mut DeviceBuffer<bf16>, cumulative: &DeviceBuffer<f32>,
    chunks: &mut DeviceBuffer<bf16>, initial_state: &DeviceBuffer<f32>,
    final_state: &mut DeviceBuffer<f32>, lengths: &DeviceBuffer<i32>,
    chunk_offsets: &DeviceBuffer<i32>, tokens: u32, global_scratch: u64, profile_scratch: u64,
));

cuda_export!(pub(super) O = "chunk_gla_fwd_kernel_o"(
    query: &DeviceBuffer<bf16>, value: &DeviceBuffer<bf16>, cumulative: &DeviceBuffer<f32>,
    chunks: &DeviceBuffer<bf16>, output: &mut DeviceBuffer<bf16>,
    query_key: &DeviceBuffer<f32>, lengths: &DeviceBuffer<i32>,
    chunk_indices: &DeviceBuffer<i32>, scale: f32, tokens: u32,
    global_scratch: u64, profile_scratch: u64,
));

cuda_export!(pub(super) Initialize = "libmir_cuda_kimi_delta_chunked_initialize"(
    key_key: &mut DeviceBuffer<f32>, query_key: &mut DeviceBuffer<f32>,
    inverse: &mut DeviceBuffer<bf16>, elements: u32,
));
