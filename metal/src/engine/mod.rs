mod array;
mod attention;
mod decode;
pub(crate) mod expert;
mod fused;
pub mod hybrid;
#[cfg(test)]
pub(crate) use attention::tuning::batch::BatchAttentionExecution;
mod binding;
pub mod clamped_routed;
mod compiled;
mod decision;
mod decoder;
pub mod dense;
pub(crate) mod diagnostics;
mod embedding;
mod error;
mod fusion_planner;
mod gate_up_tuning;
mod gated_delta;
mod gated_full_attention;
mod graph;
mod kernels;
mod kimi_delta;
mod kv;
mod latent_attention;
mod layer_norm;
mod linear;
pub mod lowering;
mod memory;
mod metadata;
mod mlp_gate;
mod model;
mod moe;
mod norm;
mod quantized;
mod route_tuning;
mod sampling;
mod scalar;
mod sequence_scoring;
mod shared_expert_moe;
mod snapshot;
pub mod state_space_hybrid;
mod stream;
mod tensors;
#[cfg(test)]
mod tests;
mod text_embedding;
pub mod vision;

pub use array::Array;
pub use attention::{ImageTokenSpan, PagedAttention, RopeOptions, prefix_attention_mask};
pub use decision::MetalDecisionModel;
pub(crate) use decode::plan_tuning::{
    DecodePlan, DecodePlanAction, DecodePlanKey, context_bucket as decode_context_bucket,
};
pub use decoder::DecoderCache;
pub(crate) use decoder::DecoderModel;
#[cfg(test)]
pub(crate) use decoder::{DecoderExecution, probe};
pub use dense::{DenseEmbedding, DenseLinear};
pub use embedding::QuantizedEmbedding;
pub use error::{BlockMoveError, Error, Result};
pub(crate) use expert::fusion::{ExpertFusion, ExpertFusionDecision, configure_expert_fusion};
pub(crate) use fused::{
    attention::FusedAttention, expert_gate_up::FusedExpertGateUp, gate_up::FusedGateUp,
    key_value::FusedKeyValue,
};
pub use gated_delta::{GatedDeltaInputs, GatedDeltaLayer, GatedDeltaLayerConfig, GatedDeltaState};
pub use gated_full_attention::{GatedFullAttention, GatedFullAttentionConfig};
pub use kimi_delta::KimiDeltaLayer;
pub use kv::{KvCache, KvContext, PageLayout, PagedKvContext, PagedScales};
pub(crate) use kv::{
    KvPageFormat, NATIVE_PAGED_ATTENTION_MIN_CONTEXT, PagedArenaPool, PagedContextMode,
    history as persistent_history, native_paged_attention_mode, paged_attention_enabled,
    paged_attention_min_context,
};
pub(crate) use latent_attention::prefers_expanded_attention;
pub use layer_norm::LayerNorm;
pub use linear::QuantizedLinear;
pub(crate) use memory::{MemoryStats, configure_recommended_wired_limit, memory_stats};
pub use metadata::Dtype;
pub use model::ModelTensors;
pub use moe::{RouterOutput, SortedExpertInputs};
pub(crate) use norm::NormWeight;
pub use quantized::QuantizedArrays;
pub use sampling::TopK;
pub(crate) use sampling::{
    DeviceSampling, MaskedSampling, TokenAllowlist, sample, sample_rows, sample_u32,
};
pub use sequence_scoring::SequenceScoringModel;
pub use shared_expert_moe::{
    ExpertRouter, ScoredRouter, ScoredRouting, SharedExpertMoe, SharedExpertMoeConfig,
};
pub use stream::Stream;
pub use tensors::TensorFile;
pub use text_embedding::TextEmbeddingModel;
pub use vision::{
    pixel_shuffle::PixelShuffleVisionTower, pooled::PooledVisionTower,
    spatial_merge::SpatialMergeVisionTower,
};

pub fn version() -> Result<String> {
    Ok(mirtal::version()?)
}

pub fn clear_memory_cache() -> Result<()> {
    Ok(mirtal::memory::clear_cache()?)
}
