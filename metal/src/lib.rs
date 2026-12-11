mod admission;
mod config;
pub mod engine;
mod native;
mod progress;

pub use admission::{MetalArchitecture, admit_architecture};
pub use config::{
    DecodeReservation, DenseBatchMode, DenseHistoryMode, FeatureToggle, FusionMode,
    MetalBatchConfig, MetalCacheConfig, MetalConfig, MetalDiagnosticsConfig, MetalFusionConfig,
    MetalOutputHead, MetalTuningConfig, MetalTuningMode,
};
use mirtal::memory::SparseBuffer;
pub use native::{
    MetalBackend, MetalGenerationStepOutput, MetalMemoryStats, MetalPrefillBatch,
    MetalPrefillCohort, MetalPrefillSchedule,
};
pub use progress::{MetalProgressEvent, MetalProgressStage, MetalProgressUnit};

/// Whether K/V arenas on this device map the blocks written into reserved
/// address space (placement sparse buffers) instead of growing by copying.
#[must_use]
pub fn kv_arenas_mapped() -> bool {
    SparseBuffer::supported()
}
