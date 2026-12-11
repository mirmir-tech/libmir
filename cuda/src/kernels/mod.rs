//! CUDA inference kernels owned by libmir.
//!
//! Mircuda supplies compilation and typed dispatch; this module owns model
//! mathematics, quantization formats, launch geometry, and numerical policy.
mod packed;

mod attention_transform;
pub(crate) use attention_transform::AttentionTransform;
mod affine;
mod awq;
mod bitsandbytes;
mod clamped_routed;
mod concat;
mod decision;
mod decoder;
mod dense_cast;
mod direct_fp8;
mod elementwise;
mod embedding;
mod encoder;
#[cfg(feature = "diagnostics")]
mod fingerprint;
mod float8_experts;
mod gated_attention;
mod gated_delta;
mod geometry;
mod ggml;
mod gptq;
mod kimi_delta;
mod latent_moe;
mod linear_fp8;
mod logit_shaping;
mod mamba2;
mod mla;
mod mrope;
mod mxfp4;
mod nvfp4;
mod output_fp8;
mod paged;
mod per_layer_input;
mod projection_pack;
mod qkv;
mod qmm;
mod rms_norm_shift;
mod rope_rows;
mod router;
mod row;
mod sampling;
mod selected;
mod sigmoid;
#[cfg(test)]
mod tests;
mod text;
mod tuning;
mod vision;
mod windowed_prefill;

pub use affine::{
    AffineEmbedding, AffineEmbeddingSpec, AffineGemvLaunch, AffineGemvSpec, AffineQuantizedGemv,
};
pub use awq::{AwqLaunch, AwqLinear, AwqSpec};
pub use bitsandbytes::{BitsAndBytes4BitLaunch, BitsAndBytes4BitLinear, BitsAndBytes4BitSpec};
pub(crate) use clamped_routed::{
    ClampedRoutedAttention, ClampedRoutedBatchSplitDecode, ClampedRoutedFmhaWorkspace,
    ClampedRoutedKernels, ClampedRoutedMarlinEpilogue, ClampedRoutedMarlinGeometry,
    ClampedRoutedSpec, ClampedRoutedSplitDecode,
};
pub use concat::ConcatColumnsBf16;
pub use decision::{
    DecisionAttention, DecisionAttentionInput, DecisionElement, DecisionElementwise,
    DecisionLayout, DecisionWindow, HeadLayout, RopeTables, ScoreRows,
};
pub use decoder::{NormFormula, RmsNorm, RmsNormUnit, Rope, RopeSpec};
pub(crate) use dense_cast::DenseCast;
pub(crate) use direct_fp8::{
    DirectE5M2WeightOnlyTensorCoreLinear, DirectFp8BlockScales, DirectFp8BlockVector,
    DirectFp8CachedLinear, DirectFp8CublasLtLinear, DirectFp8TensorCoreLinear,
};
pub use direct_fp8::{
    DirectFp8Activation, DirectFp8Embedding, DirectFp8EmbeddingBatch, DirectFp8EmbeddingSpec,
    DirectFp8Format, DirectFp8Linear, DirectFp8NormGate, DirectFp8Scale, DirectFp8Scales,
    DirectFp8Spec,
};
pub use elementwise::ElementwiseBf16;
pub use embedding::Embedding;
pub use encoder::{
    EncoderAttentionF16, EncoderAttentionSpec, EncoderElementwiseF16, EncoderElementwiseSpec,
};
#[cfg(feature = "diagnostics")]
pub(crate) use fingerprint::ActivationFingerprint;
pub use float8_experts::{
    FLOAT8_ACTIVATION_GROUP, Float8ExpertActivations, Float8ExpertOperands, Float8ExpertSpec,
    Float8GatheredExperts, Float8Rows, Float8ScaleBlock,
};
pub use gated_attention::GatedAttentionSplit;
pub use gated_delta::{
    GatedDeltaAlphaBeta, GatedDeltaAlphaBetaSplit, GatedDeltaBatchConvolution,
    GatedDeltaBatchConvolutionSpec, GatedDeltaBatchRecurrence, GatedDeltaBatchSpec,
    GatedDeltaChunked, GatedDeltaChunkedScratch, GatedDeltaConvolution, GatedDeltaConvolutionSpec,
    GatedDeltaInputs as GatedDeltaKernelInputs, GatedDeltaLaunch, GatedDeltaLlamaCpp,
    GatedDeltaRecurrence, GatedDeltaRecurrenceMode, GatedDeltaSpec, GatedDeltaTiledValues,
    GatedDeltaTransformSpec, GatedDeltaTransforms,
};
pub use ggml::{
    GGML_GEMV_MAX_TOKENS, GgmlActivations, GgmlBankRows, GgmlBlocks, GgmlDequantize, GgmlEmbedding,
    GgmlEmbeddingOperands, GgmlExpertSpec, GgmlGatheredLinear, GgmlGroupedMmq, GgmlKernelType,
    GgmlLinear, GgmlMmqGroups, GgmlMmqInput, GgmlMmqPlacement, GgmlMxFp4Repack, GgmlOutputScaling,
    GgmlRouteCombine, GgmlRowPlacement, GgmlScaledRows, GgmlSelections, GgmlSpec,
};
pub use gptq::{GptqLaunch, GptqLinear, GptqSpec};
pub use kimi_delta::{
    KimiDeltaChunked, KimiDeltaChunkedInputs, KimiDeltaChunkedScratch, KimiDeltaGateInputs,
    KimiDeltaKernels, KimiDeltaRecurrenceInputs, KimiDeltaSpec,
};
pub use latent_moe::{ReluSquaredBf16, SigmoidRouter, SigmoidRouterOutputs, SigmoidRouterSpec};
pub use linear_fp8::{BlockFp8LinearKernels, BlockFp8LinearSpec};
pub(crate) use logit_shaping::{LogitShaping, LogitShapingBf16};
pub use mamba2::{
    MAMBA2_CHUNK, MAMBA2_SCAN_ROWS, Mamba2DecodeBatch, Mamba2Geometry, Mamba2Kernels, Mamba2Launch,
    Mamba2Parameters,
};
pub use mla::{
    LatentAbsorption, LatentAttention, LatentAttentionInputs, LatentAttentionLayer,
    LatentAttentionSpec, LatentAttentionWorkspace, LatentCacheView, LatentExpandedMetadata,
    LatentExpandedRow, LatentExpandedRows, LatentExpansion, LatentExpansionBuffers, LatentRotary,
    LatentSegment, LatentSegmentPlans, LatentSegmentedLaunch, LatentUpLayout, LatentUpWeights,
    latent_segments,
};
pub use mrope::{Mrope, MropeSpec};
pub use mxfp4::{
    MxFp4Embedding, MxFp4EmbeddingOperands, MxFp4EmbeddingSpec, MxFp4GatheredLinear,
    MxFp4GatheredOperands, MxFp4GatheredSpec, MxFp4Linear, MxFp4Spec,
};
pub use nvfp4::{
    BankScaleGeometry, BucketGeometry, BucketQuantize, GroupedQuantize, NvFp4BucketPreparation,
    NvFp4Dequant, NvFp4DequantLaunch, NvFp4Gated, NvFp4GroupedPreparation, NvFp4MicroBanks,
    NvFp4MicroDownKernels, NvFp4MicroDownLaunch, NvFp4MicroDownWorkspace, NvFp4MicroGateLaunch,
    NvFp4MicroGateWorkspace, NvFp4MicroKernels, NvFp4MicroLaunch, NvFp4MicroSpec,
    NvFp4MicroWorkspace, NvFp4Preparation, NvFp4RmsNorm, NvFp4SelectedWeightLaunch,
    NvFp4SelectedWeightPreparation, NvFp4Spec, NvFp4WeightOnly, NvFp4WeightOnlyLaunch,
    NvFp4WeightOnlyTensorCore, scale_elements,
};
pub use output_fp8::{
    Fp8OutputKernels, Fp8OutputSpec, Fp8RefinementKernels, Fp8ResidualWeightBuffers,
};
pub(crate) use packed::gated::PackedGatedBf16;
pub use packed::int8::{
    PackedInt8Embedding, PackedInt8EmbeddingLaunch, PackedInt8EmbeddingSpec, PackedInt8Launch,
    PackedInt8Linear, PackedInt8Spec,
};
pub(crate) use paged::{
    AttentionKernel, BatchedPagedPrefillAttention, KvStoreKernel, MergeAttentionArguments,
    SplitAttentionArguments, SplitAttentionConfigs, SplitAttentionKernels, SplitAttentionNodes,
    window as attention_window,
};
pub use paged::{
    BatchedPagedAttention, BatchedPagedKvGather, BatchedSplitAttentionWorkspace,
    BatchedSplitPagedAttention, PagedAttention, PagedAttentionSpec, PagedKvGather, PagedKvSpec,
    PagedKvStore, PagedPrefillAttention, ScoreSoftcap, SplitAttentionWorkspace,
    SplitPagedAttention,
};
pub(crate) use per_layer_input::{PerLayerInputBf16, PerLayerInputSpec};
pub use projection_pack::ProjectionPackSplit;
pub(crate) use qkv::{
    BatchedQkvPostprocess, QkNormWeights, QkvNormalization, QkvPostprocess,
    QkvPostprocessArguments, QkvPostprocessKernel, QkvPostprocessSpec, QueryTemperatureScale,
};
pub use qkv::{RotaryEmbedding, RotaryPeriods, RotaryScaling};
pub use qmm::{AffineQmmLaunch, AffineQmmSpec, AffineQuantizedQmm};
pub use rms_norm_shift::ShiftedRmsNorm;
pub use rope_rows::RopeRows;
pub(crate) use router::{RoutePattern, RoutePatternGenerator, RoutePatternSpec};
pub use router::{
    RouterInputScale, RouterJitter, RouterSpec, RouterTopK, RouterUnitScoring, RouterUnitSpec,
    RouterUnitTopK, RouterUnitWeighting,
};
pub use row::{CopyRowsBf16, GatherRowsBf16, SelectRowBf16};
pub use sampling::{MAX_TOP_K, Sampling, SamplingSpec, SamplingWorkspace};
pub use selected::{
    DenseExpertCanonicalizer, DenseExpertInterleave, DenseGateUpLayout, DenseGatedActivation,
    GatedActivation, NvFp4BankView, SelectedAffineGated, SelectedAffineGatedLaunch,
    SelectedAffineGatedSpec, SelectedAffinePair, SelectedAffinePairLaunch, SelectedAffinePairSpec,
    SelectedAffineReduce, SelectedAffineReduceLaunch, SelectedAffineReduceSpec,
    SelectedDenseDispatch, SelectedDenseGateLaunch, SelectedDenseMoe, SelectedDenseMoeSpec,
    SelectedDenseReduceLaunch, SelectedNvFp4Gated, SelectedNvFp4Reduce, SelectedNvFp4Spec,
    SelectedNvFp4TensorCoreGated, SelectedNvFp4TensorCoreLinear, SelectedNvFp4TiledGated,
    SelectedNvFp4TiledReduce, SelectedNvFp4TiledRows,
};
pub use sigmoid::{SigmoidElementwiseBf16, SigmoidMultiplyBf16};
pub use text::{L2NormalizeBf16, TextAttention, TextAttentionSpec};
pub(crate) use tuning::CacheEviction;
pub(crate) use vision::VisionEmbeddingSplice;
pub use vision::{
    PixelShuffleGeometry, PixelShuffleKernels, SpatialMergeKernels, VisionAttention,
    VisionAttentionSpec, VisionClip, VisionClipSpec, VisionElementwise, VisionElementwiseSpec,
    VisionPatchLayout, VisionPool, VisionPoolSpec, VisionSpatialRope,
};
pub(crate) use windowed_prefill::{WindowedPrefillStage, WindowedPrefillStageArgs};
