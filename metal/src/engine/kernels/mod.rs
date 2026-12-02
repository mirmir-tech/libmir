mod awq;
mod bitsandbytes;
mod direct_fp8;
pub(super) mod expert;
pub(super) mod gated_delta;
pub use gated_delta::RecurrenceStates;
pub(super) mod ggml;
mod gptq;
mod mxfp4;
mod nvfp4;
pub mod page;
mod paged_attention;
pub(super) use paged_attention::{PagedExecution, partial_blocks, two_pass_supported};
mod quantized_kv;
mod registry;
mod state_space;
mod template;

pub use direct_fp8::DirectFp8Spec;
pub(super) use direct_fp8::embedding::DirectFp8EmbeddingSpec;
pub(super) use mxfp4::MxFp4Shape;
pub(super) use page::write::{PageRowsOptions, PageWriteOptions, PreparedPageWrite};
pub(super) use quantized_kv::{PreparedQuantizedPageWrite, QuantizedPageWriteOptions};
pub(super) use template::template;

use super::Result;
pub(super) const BATCHED_PAGED_ROWS: usize = 12;

mirtal::metal_kernel! {
    fn mxfp4_gate_up {
        name: "mirmir_mxfp4_gate_up",
        templates: [
            T: dtype = bf16, HIDDEN: int = 2880, INTERMEDIATE: int = 2880,
            TOP_K: int = 4,
        ],
        inputs: [
            input: T, blocks: u8, scales: u8, bias: T, indices: u32,
            limit: scalar<f32>,
        ],
        outputs: [output: T],
        source: file "kernels/mxfp4_gate_up.metal",
        header: inline "",
        row_contiguous: true,
        atomic_outputs: false,
    }
}

mirtal::metal_kernel! {
    fn mxfp4_down {
        name: "mirmir_mxfp4_down",
        templates: [
            T: dtype = bf16, HIDDEN: int = 2880, INTERMEDIATE: int = 2880,
            TOP_K: int = 4,
        ],
        inputs: [input: T, blocks: u8, scales: u8, bias: T, indices: u32, routing: T],
        outputs: [output: T],
        source: file "kernels/mxfp4_down.metal",
        header: inline "",
        row_contiguous: true,
        atomic_outputs: false,
    }
}

mirtal::metal_kernel! {
    fn mxfp4_split_gate_up {
        name: "mirmir_mxfp4_split_gate_up",
        templates: [
            T: dtype = bf16, HIDDEN: int = 2880, INTERMEDIATE: int = 2880,
            TOP_K: int = 4,
        ],
        inputs: [
            input: T, gate_blocks: u32, gate_scales: u8, gate_bias: T,
            up_blocks: u32, up_scales: u8, up_bias: T, indices: u32,
            limit: scalar<f32>,
        ],
        outputs: [output: T],
        source: file "kernels/mxfp4_split_gate_up.metal",
        header: inline "",
        row_contiguous: true,
        atomic_outputs: false,
    }
}

mirtal::metal_kernel! {
    fn mxfp4_u32_down {
        name: "mirmir_mxfp4_u32_down",
        templates: [
            T: dtype = bf16, HIDDEN: int = 2880, INTERMEDIATE: int = 2880,
            TOP_K: int = 4,
        ],
        inputs: [
            input: T, blocks: u32, scales: u8, bias: T, indices: u32,
            routing: T,
        ],
        outputs: [output: T],
        source: file "kernels/mxfp4_u32_down.metal",
        header: inline "",
        row_contiguous: true,
        atomic_outputs: false,
    }
}

mirtal::metal_library! {
    fn paged_kv_library {
        name: "mirmir_paged_kv",
        source: file "kernels/paged_kv.metal",
    }
}

mirtal::metal_kernel! {
    fn gated_delta_recurrence {
        name: "mirmir_gated_delta",
        templates: [
            InT: dtype = bf16, StT: dtype = f32, DK: int = 128, DV: int = 128,
            HK: int = 8, HV: int = 16, STEPS: int = 4, TRAIL: bool = false, STATES: int = 16,
            CHANNEL_DECAY: bool = false,
        ],
        inputs: [query: InT, key: InT, value: InT, decay: f32, update: f32, state: StT],
        outputs: [output: InT, next_state: StT],
        source: file "kernels/gated_delta_recurrence.metal",
        header: inline "",
        row_contiguous: true,
        atomic_outputs: false,
    }
}

mirtal::metal_kernel! {
    fn gated_delta_decode {
        name: "mirmir_gated_delta_decode_headwide_gates",
        templates: [
            InT: dtype = bf16, StT: dtype = f32, DK: int = 128, DV: int = 128,
            HK: int = 8, HV: int = 16, NORMALIZE: bool = true,
        ],
        inputs: [
            query: InT, key: InT, value: InT, alpha: float, beta: float,
            a_log: float, dt_bias: float, state: StT,
        ],
        outputs: [output: InT, next_state: StT],
        source: file "kernels/gated_delta_decode.metal",
        header: inline "",
        row_contiguous: true,
        atomic_outputs: false,
    }
}

mirtal::metal_kernel! {
    fn paged_attention {
        name: "mirmir_paged_sdpa",
        templates: [
            T: dtype = bf16, QUERY_HEADS: int = 32, KV_HEADS: int = 16,
            PAGE_CAPACITY: int = 128, HEAD_DIM: int = 128,
            QK_PER_THREAD: int = 4, V_PER_THREAD: int = 4, PAGE_SIZE: int = 64,
        ],
        inputs: [
            queries: T, key_pages: T, value_pages: T, page_table: u32,
            page_dependency: u32, attention_scale: scalar<f32>,
        ],
        outputs: [output: T],
        source: file "kernels/paged_attention.metal",
        header: inline "",
        row_contiguous: true,
        atomic_outputs: false,
    }
}

mirtal::metal_library! {
    fn paged_attention_partial_library {
        name: "mirmir_paged_sdpa_partial",
        source: file "kernels/paged_attention/partial.metal",
    }
}

mirtal::metal_kernel! {
    fn paged_attention_reduce {
        name: "mirmir_paged_sdpa_reduce",
        templates: [
            T: dtype = bf16, HEAD_DIM: int = 128, BLOCKS: int = 64,
            REDUCTION_GROUPS: int = 32,
        ],
        inputs: [partials: T, sums: f32, maximums: f32],
        outputs: [output: T],
        source: file "kernels/paged_attention/reduce.metal",
        header: inline "",
        row_contiguous: true,
        atomic_outputs: false,
    }
}

#[derive(Debug)]
pub(super) struct Kernels {
    pub(crate) history_append: crate::engine::persistent_history::Append,
    #[cfg(test)]
    pub(crate) page_gather: page::gather::Gather,
    #[cfg(test)]
    pub(in crate::engine) gdn_experiment: gated_delta::experiment::Recurrence,
    awq_repack: awq::AwqRepackKernel,
    bitsandbytes_4bit: bitsandbytes::BitsAndBytes4BitKernel,
    direct_fp8: direct_fp8::DirectFp8Kernel,
    direct_fp8_embedding: direct_fp8::embedding::DirectFp8EmbeddingKernel,
    gated_delta_gates: mirtal::MetalKernel<4, 2>,
    kimi_delta_gates: mirtal::MetalKernel<3, 1>,
    expert_group: expert::group::ExpertGroupKernel,
    #[cfg(test)]
    expert_group_aligned: expert::group::aligned::AlignedGroup,
    #[cfg(test)]
    expert_tiles: expert::group::tiles::TilePlan,
    expert_reduce: expert::reduce::ExpertReduceKernel,
    gated_delta_recurrence: mirtal::MetalKernel<6, 2>,
    gated_delta_decode: mirtal::MetalKernel<8, 2>,
    ggml: ggml::GgmlKernels,
    state_space_decode: mirtal::MetalKernel<7, 2>,
    gptq: gptq::GptqKernels,
    paged_attention: mirtal::MetalKernel<6, 1>,
    paged_attention_batched: mirtal::MetalKernel<29, 1>,
    #[cfg(test)]
    paged_attention_batched_partial: mirtal::MetalKernel<27, 3>,
    paged_attention_partial: mirtal::MetalLibrary,
    paged_attention_reduce: mirtal::MetalKernel<3, 1>,
    paged_kv: mirtal::MetalLibrary,
    page_rows: page::write::PageRowsWrite,
    mxfp4_gate_up: mirtal::MetalKernel<6, 1>,
    mxfp4_embedding: mxfp4::embedding::MxFp4EmbeddingKernel,
    #[cfg(test)]
    mxfp4_gathered_linear: mxfp4::gathered_linear::MxFp4GatheredLinearKernel,
    #[cfg(test)]
    mxfp4_linear: mxfp4::linear::MxFp4LinearKernel,
    mxfp4_down: mirtal::MetalKernel<6, 1>,
    mxfp4_split_gate_up: mirtal::MetalKernel<9, 1>,
    mxfp4_u32_down: mirtal::MetalKernel<6, 1>,
    nvfp4_convert: nvfp4::convert::NvFp4ConvertKernel,
    nvfp4_gathered_linear: nvfp4::gathered_linear::NvFp4GatheredLinearKernel,
    quantized_kv: quantized_kv::QuantizedKvKernels,
}
