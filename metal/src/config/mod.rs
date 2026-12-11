mod batch;
mod cache;
mod diagnostics;
mod fusion;
mod output_head;

pub use cache::{DecodeReservation, MetalCacheConfig};
pub use diagnostics::MetalDiagnosticsConfig;
#[cfg(test)]
pub use diagnostics::{
    GatedDeltaPrefill, GdnExecution, HistoryBatching, KeyValueProjection, MoeDecodeProbe,
    MoePrefill, PrefillMaterialization, PrefillOutput, PrefixRetention, RopeBatching,
    RouterPrecision,
};
pub use fusion::{FeatureToggle, FusionMode, MetalFusionConfig};
pub use output_head::MetalOutputHead;
pub use runtime::tuning::{TuningConfig as MetalTuningConfig, TuningMode as MetalTuningMode};

#[derive(Debug, Clone)]
pub struct MetalConfig {
    pub batch: MetalBatchConfig,
    pub cache: MetalCacheConfig,
    pub diagnostics: MetalDiagnosticsConfig,
    pub fusion: MetalFusionConfig,
    pub kv_cache: runtime::kv::CacheConfig,
    pub tuning: MetalTuningConfig,
    pub output_head: MetalOutputHead,
    pub(crate) expert_fusion_reserve_bytes: Option<usize>,
    max_batch_requests: usize,
    /// Speculative decoding with a checkpoint's prediction modules; `None`
    /// leaves them unloaded.
    speculation: Option<runtime::speculation::Speculation>,
}

impl Default for MetalConfig {
    fn default() -> Self {
        Self {
            batch: MetalBatchConfig::default(),
            cache: MetalCacheConfig::default(),
            diagnostics: MetalDiagnosticsConfig::default(),
            fusion: MetalFusionConfig::default(),
            kv_cache: runtime::kv::CacheConfig::new(4_096),
            tuning: MetalTuningConfig::default(),
            output_head: MetalOutputHead::default(),
            expert_fusion_reserve_bytes: None,
            max_batch_requests: runtime::scheduler::SchedulerConfig::default().max_batch_requests,
            speculation: None,
        }
    }
}

impl MetalConfig {
    pub fn set_max_batch_requests(&mut self, max_batch_requests: usize) {
        self.max_batch_requests = max_batch_requests.max(1);
    }

    pub const fn set_speculation(
        &mut self,
        speculation: Option<runtime::speculation::Speculation>,
    ) {
        self.speculation = speculation;
    }

    pub(crate) const fn speculation(&self) -> Option<runtime::speculation::Speculation> {
        self.speculation
    }
}
pub use batch::{DenseBatchMode, DenseHistoryMode, MetalBatchConfig};
