use super::{
    Kernels, Result, awq, bitsandbytes, direct_fp8, expert, gated_delta, gated_delta_decode,
    gated_delta_recurrence, ggml, gptq, mxfp4, mxfp4_down, mxfp4_gate_up, mxfp4_split_gate_up,
    mxfp4_u32_down, nvfp4, paged_attention, paged_attention_partial_library,
    paged_attention_reduce, paged_kv_library, quantized_kv, state_space,
};

impl Kernels {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self {
            history_append: crate::engine::persistent_history::Append::new()?,
            #[cfg(test)]
            page_gather: super::page::gather::Gather::new()?,
            #[cfg(test)]
            gdn_experiment: gated_delta::experiment::Recurrence::new()?,
            awq_repack: awq::AwqRepackKernel::new()?,
            bitsandbytes_4bit: bitsandbytes::BitsAndBytes4BitKernel::new()?,
            direct_fp8: direct_fp8::DirectFp8Kernel::new()?,
            direct_fp8_embedding: direct_fp8::embedding::DirectFp8EmbeddingKernel::new()?,
            gated_delta_gates: gated_delta::new_gated_delta_gates_kernel()?,
            kimi_delta_gates: gated_delta::new_kimi_delta_gates_kernel()?,
            expert_group: expert::group::ExpertGroupKernel::new()?,
            #[cfg(test)]
            expert_group_aligned: expert::group::aligned::AlignedGroup::new()?,
            #[cfg(test)]
            expert_tiles: expert::group::tiles::TilePlan::with_columns(
                expert::group::tiles::ColumnTile::Width64,
            )?,
            expert_reduce: expert::reduce::ExpertReduceKernel::new()?,
            gated_delta_recurrence: gated_delta_recurrence()?,
            gated_delta_decode: gated_delta_decode()?,
            ggml: ggml::GgmlKernels::new()?,
            state_space_decode: state_space::new_state_space_decode_kernel()?,
            gptq: gptq::GptqKernels::new()?,
            paged_attention: paged_attention()?,
            paged_attention_batched: paged_attention::batched::new()?,
            #[cfg(test)]
            paged_attention_batched_partial: paged_attention::batched::partial::new()?,
            paged_attention_partial: paged_attention_partial_library()?,
            paged_attention_reduce: paged_attention_reduce()?,
            paged_kv: paged_kv_library()?,
            page_rows: super::page::write::PageRowsWrite::default(),
            mxfp4_gate_up: mxfp4_gate_up()?,
            mxfp4_embedding: mxfp4::embedding::MxFp4EmbeddingKernel::new()?,
            #[cfg(test)]
            mxfp4_gathered_linear: mxfp4::gathered_linear::MxFp4GatheredLinearKernel::new()?,
            #[cfg(test)]
            mxfp4_linear: mxfp4::linear::MxFp4LinearKernel::new()?,
            mxfp4_down: mxfp4_down()?,
            mxfp4_split_gate_up: mxfp4_split_gate_up()?,
            mxfp4_u32_down: mxfp4_u32_down()?,
            nvfp4_convert: nvfp4::convert::NvFp4ConvertKernel::new()?,
            nvfp4_gathered_linear: nvfp4::gathered_linear::NvFp4GatheredLinearKernel::new()?,
            quantized_kv: quantized_kv::QuantizedKvKernels::new()?,
        })
    }
}
