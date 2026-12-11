mod attention;
mod block;
mod clamped_routed;
mod decoder;
mod dense;
mod embedding;
mod feed_forward;
mod gated_delta;
mod gated_full_attention;
mod hybrid_layer;
mod init;
mod kv;
mod latent_moe;
mod layer_scratch;
mod linear;
mod mamba2;
mod mla;
mod model;
mod output;
mod planning;
mod prepare;
mod profile;
mod recurrent;
mod router;
mod runtime;
mod sampling;
mod scratch_pool;
mod shared;
mod state_space_hybrid;
mod task;
mod tuning;
mod vision;

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

pub use attention::{
    AttentionLayerPolicy, BatchedDecodeAttentionBf16, CapturedDecodeAttentionBf16,
    DecodeAttentionBf16, DecodeAttentionConfig, DecodeAttentionOutputWeight,
    DecodeAttentionWeights, DecodeQkvWeights, PrefillAttentionBf16,
};
pub use block::{
    BatchedDecodeMoeBlockBf16, BatchedDecodeMoeLayer, CapturedDecodeMoeBlockBf16,
    DecodeGraphAction, DecodeMoeBlockBf16, DecodeMoeBlockConfig, DecodeMoeBlockExecutor,
    DecodeMoeBlockWeights, DecodeMoeLayerTemplate, PrefillMoeBlockBf16,
};
pub use clamped_routed::{CudaClampedRoutedModelSession, CudaClampedRoutedModelTemplate};
pub use decoder::{RmsNormBf16, RopeBf16};
pub use dense::{
    DecodeDenseSwiGlu, DenseDownSource, DenseDownWeight, DenseFeedForwardSource,
    DenseFeedForwardWeights, DenseGateUpSource, DenseGateUpWeights, DenseOutputSource,
    DenseQkvSource, DenseRoutedExperts, DenseSandwichWeights, DenseSwiGluConfig,
    DenseSwiGluLayerTemplate, DenseSwiGluWeights, DenseWeightSource, FeedForwardInput,
    PerLayerInputWeights, PrefillDenseSwiGlu, RoutedExpertWeights, RoutedExpertsConfig,
};
pub use embedding::{AffineQuantizedEmbedding, Bf16Embedding};
use gated_delta::workspace::CudaGatedDeltaWorkspace;
pub use gated_delta::{
    AffineGatedDeltaLayerConfig, AffineGatedDeltaLayerWeights, CudaAffineGatedDeltaExecution,
    CudaAffineGatedDeltaLayer, CudaGatedDeltaState, CudaKimiDeltaExecution, CudaKimiDeltaLayer,
    GatedDeltaInputs, GatedDeltaStateConfig, KimiDeltaLayerConfig, KimiDeltaLayerWeights,
};
pub use gated_full_attention::{
    AffineGatedFullAttentionConfig, AffineGatedFullAttentionMoeLayerConfig,
    AffineGatedFullAttentionWeights, CudaAffineGatedFullAttention,
    CudaAffineGatedFullAttentionExecution, CudaAffineGatedFullAttentionMoeExecution,
    CudaAffineGatedFullAttentionMoeLayer, CudaAffineGatedFullAttentionState,
};
pub use hybrid_layer::{
    AffineGatedDeltaMoeLayerConfig, CudaAffineGatedDeltaMoeExecution, CudaAffineGatedDeltaMoeLayer,
};
pub use kv::{
    AttentionSplitMeasurement, BatchedPagedAttentionBf16, BatchedPrefillPagedAttentionBf16,
    PagedAttentionBf16, PagedDecodeBatch, PagedKvCache, PagedPrefillBatch, WindowedPrefillStaging,
    attention_execution_average, candidate_partitions, sample_contexts, select_attention_execution,
};
pub use latent_moe::{CudaLatentMoe, CudaLatentMoeExecution, LatentMoeConfig, LatentMoeWeights};
pub use linear::{
    AffineQuantizedBf16Linear, AffineQuantizedBf16Qmm, AffineQuantizedConfig,
    AffineQuantizedPairTensors, AffineQuantizedTensors, AffineQuantizedWeight, Bf16Linear,
    Bf16LinearPack, Bf16LinearPackWeights, Bf16LinearPair, Bf16LinearPairWeights, Bf16Projection,
    Bf16VectorLinear, Bf16VendorLinear, BlockFp8LinearWeight, BucketedNvFp4MoeBf16,
    CheckpointProjectionWeight, CompressedInt8Bf16Linear, CompressedInt8Weight, DenseExpertWeights,
    DirectFp8Bf16Linear, DirectFp8CheckpointWeight, DirectFp8EmbeddingLookup, DirectNvFp4MoeBf16,
    Fp8ResidualLinearWeight, GatedActivation, GgmlBf16Linear, GgmlCheckpointWeight,
    GgmlEmbeddingLookup, GroupedNvFp4MoeBf16, HybridNvFp4MoeBf16, MxFp4Bf16Linear,
    MxFp4CheckpointWeight, MxFp4EmbeddingLookup, MxFp4ExpertWeights, MxFp4GatheredBf16Linear,
    MxFp4GatheredMoeBf16, MxFp8Bf16Linear, MxFp8CheckpointWeight, MxFp8EmbeddingLookup,
    MxFp8ExpertWeights, MxFp8GatheredBf16Linear, MxFp8GatheredMoeBf16, NvFp4Bf16Linear,
    NvFp4Bf16Pack, NvFp4Config, NvFp4ExpertBank, NvFp4ExpertBankConfig, NvFp4ExpertSource,
    NvFp4LinearWeight, NvFp4ScaleMode, NvFp4Tensors, NvFp4WeightOnlyBf16Linear,
    NvFp4WeightOnlyWeight, PackedIntegerBf16Linear, PackedIntegerWeight, ProjectionFormat,
    SelectedAffineGatedBf16Linear, SelectedAffinePairBf16Linear, SelectedAffineReduceBf16Linear,
    SelectedNvFp4LinearBf16, SelectedNvFp4MoeBf16, SelectedNvFp4TensorCoreMoeBf16,
};
use linear::{
    BucketedNvFp4Scratch, BucketedNvFp4ScratchConfig, MarlinNvFp4Scratch, MarlinNvFp4ScratchConfig,
};
pub use mamba2::{
    CudaMamba2BatchState, CudaMamba2Checkpoint, CudaMamba2State, CudaMamba2VerifyState,
    Mamba2ScanPath, Mamba2Workspace,
};
use mircuda::{Compiler, Context, DeviceInfo, MemoryPool, Stream};
pub use mla::{CudaLatentAttentionExecution, CudaLatentAttentionLayer, LatentAttentionState};
pub use model::{
    CudaDecodeBatch, CudaModelSessionConfig, CudaMoeModelSession, CudaMoeModelTemplate,
    DEFAULT_PREFILL_CHUNK_TOKENS, PerLayerInputTensors, PerLayerInputsTemplate,
    RETAINED_CHUNK_SLACK_TOKENS, SMALL_PLAN_TOKENS,
};
pub use output::{CudaAffineOutputHead, CudaOutputHead};
pub use planning::{
    AttentionExecution, AttentionPlan, AttentionPlanRequest, CudaAttentionPolicy,
    CudaDenseVectorPolicy, CudaDenseVendorPolicy, CudaDenseWeightPolicy, CudaExecutionPlanner,
    CudaHardwareProfile, CudaKernelAdmission, CudaMemoryArchitecture, CudaMoeBatchPolicy,
    CudaMoeFusionPolicy, CudaNumericalPolicy, CudaOutputHeadPolicy, CudaPlanningPolicy,
    DenseExecution, DensePlan, DensePlanRequest, DenseRole, ExecutionPhase, MoeExecution, MoePlan,
    MoePlanRequest, MoeQuantization, OutputHeadExecution, OutputHeadPlan, OutputHeadPlanRequest,
    PlanSource,
};
pub use profile::{DeviceTimer, ProfilerCapture};
pub use router::{AffineRouterBf16, RouterBf16, RouterSelection, RouterTensors};
pub use sampling::{DeviceBatchSamplerBf16, DeviceSamplerBf16};
pub use shared::{
    moe::{
        AffineSharedExpertMoeConfig, AffineSharedExpertMoeWeights, CudaAffineSharedExpertMoe,
        CudaAffineSharedExpertMoeExecution,
    },
    routed::{
        CudaSharedRoutedDecodeBatch, CudaSharedRoutedLayerState, CudaSharedRoutedModelSession,
        CudaSharedRoutedModelTemplate, CudaSharedRoutedPrefillBatch, DraftRow, DraftingRow,
        SharedRoutedCheckpoint, SpeculativeStep,
    },
};
pub use state_space_hybrid::{
    CudaAttentionHybridExecution, CudaAttentionHybridLayer, CudaMamba2HybridExecution,
    CudaMamba2HybridLayer,
};
pub use task::{
    CudaDecisionModel, CudaSequenceScoringModel, CudaTextEmbeddingModel, DecisionPrecision,
};
pub use tuning::{AttentionFamily, AttentionProfileRequest, CudaTuningConfig, CudaTuningMode};
pub use vision::{CudaPixelShuffleVisionTower, CudaPooledVisionTower, CudaSpatialMergeVisionTower};

use crate::{Error, Result};

/// Initialized native CUDA backend resources.
#[derive(Clone, Debug)]
pub struct CudaBackend {
    inner: Arc<CudaRuntime>,
}

#[derive(Debug)]
struct CudaRuntime {
    dense_scratch: feed_forward::DenseScratchPool,
    layer_scratch: layer_scratch::LayerScratchPool,
    gated_delta_scratch: scratch_pool::ScratchPool<
        gated_delta::GatedDeltaScratchKey,
        gated_delta::GatedDeltaScratch,
    >,
    gated_attention_scratch: scratch_pool::ScratchPool<
        gated_full_attention::GatedAttentionScratchKey,
        gated_full_attention::GatedAttentionScratch,
    >,
    kimi_delta_scratch:
        scratch_pool::ScratchPool<gated_delta::KimiDeltaScratchKey, gated_delta::KimiDeltaScratch>,
    selected_dense_scratch:
        scratch_pool::ScratchPool<linear::SelectedDenseScratchKey, linear::SelectedDenseScratch>,
    float8_expert_scratch:
        scratch_pool::ScratchPool<linear::Float8ExpertScratchKey, linear::Float8ExpertScratch>,
    direct_fp8_blockwise_scratch:
        scratch_pool::ScratchPool<linear::BlockwiseScratchKey, linear::BlockwiseScratch>,
    shared_moe_scratch: scratch_pool::ScratchPool<
        shared::moe::AffineSharedMoeScratchKey,
        shared::moe::AffineSharedMoeScratch,
    >,
    gated_delta_batches: scratch_pool::ScratchPool<
        gated_delta::GatedDeltaBatchKey,
        gated_delta::CudaGatedDeltaBatchState,
    >,
    latent_moe_scratch:
        scratch_pool::ScratchPool<latent_moe::LatentMoeScratchKey, latent_moe::LatentMoeScratch>,
    latent_attention_scratch: scratch_pool::ScratchPool<mla::LatentScratchKey, mla::LatentScratch>,
    mamba2_scratch: scratch_pool::ScratchPool<
        state_space_hybrid::MixerScratchKey,
        state_space_hybrid::MixerScratch,
    >,
    decode_workspaces: scratch_pool::ScratchPool<
        shared::routed::DecodeWorkspaceKey,
        crate::kernels::BatchedSplitAttentionWorkspace,
    >,
    device: DeviceInfo,
    context: Context,
    stream: Stream,
    auxiliary_stream: Stream,
    pool: MemoryPool,
    pool_release_slack: u64,
    compiler: Arc<Compiler>,
    mxfp8_scratch: Mutex<HashMap<(usize, usize), Arc<mircuda::MxFp8TensorCoreScratch>>>,
    nvfp4_bucket_scratch:
        Mutex<HashMap<BucketedNvFp4ScratchConfig, std::sync::Weak<Mutex<BucketedNvFp4Scratch>>>>,
    nvfp4_marlin_scratch:
        Mutex<HashMap<MarlinNvFp4ScratchConfig, std::sync::Weak<Mutex<MarlinNvFp4Scratch>>>>,
    gated_delta_workspace: Mutex<Option<CudaGatedDeltaWorkspace>>,
    ggml_scratch:
        Mutex<HashMap<usize, std::sync::Weak<Mutex<mircuda::DeviceBuffer<mircuda::bf16>>>>>,
    ggml_activations: GgmlActivationCache,
    planner: CudaExecutionPlanner,
    tuner: tuning::CudaAutoTuner,
}

/// Shared quantized decode activations by batch and input width.
type GgmlActivationCache =
    Mutex<HashMap<(usize, usize), std::sync::Weak<Mutex<crate::kernels::GgmlActivations>>>>;

impl CudaBackend {
    fn mxfp8_tensor_core_scratch(
        &self,
        spec: mircuda::MxFp8Spec,
    ) -> Result<Arc<mircuda::MxFp8TensorCoreScratch>> {
        let key = (spec.tokens(), spec.input_features());
        let mut cache = self
            .inner
            .mxfp8_scratch
            .lock()
            .map_err(|_| Error::InvalidExecutionPlan("MXFP8 scratch cache lock is poisoned"))?;
        if let Some(scratch) = cache.get(&key) {
            return Ok(scratch.clone());
        }
        let scratch = Arc::new(mircuda::MxFp8TensorCoreScratch::new(
            &self.inner.context,
            &self.inner.pool,
            &self.inner.stream,
            spec,
        )?);
        cache.insert(key, scratch.clone());
        drop(cache);
        Ok(scratch)
    }
}
