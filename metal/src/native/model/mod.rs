use std::collections::HashMap;

use foundation::model::ModelManifest;
use models::{
    execution::{DecoderExecutionContract, TaskExecutionPlan},
    layout::{DecoderConfig, EncoderConfig, ModelLayout, ModelMetadata, VisionConfig},
    tokenizer::TokenizerInfo,
    weights::TensorReadiness,
};
use runtime::backend::SamplingLogits;
use uuid::Uuid;

use super::{
    error::{Error, Result},
    prefix::PrefixCache,
    session::SessionState,
};
use crate::engine::{
    Array, DecoderModel, MemoryStats, PixelShuffleVisionTower, PooledVisionTower,
    SequenceScoringModel, SpatialMergeVisionTower, Stream, TextEmbeddingModel,
};

mod batch;
#[allow(clippy::self_named_module_files)]
mod load;
mod memory;
mod prefill;
pub(super) mod recovery;

#[cfg(test)]
pub(super) use batch::profile::Profile as DecodeProfile;
pub(super) use batch::{DecodeExecution, DecodeInput};
pub(super) use memory::{PrefillReserve, cache_prefix_checkpoint, cache_prefix_snapshot};
use prefill::prefill_step;

pub(super) const KV_CACHE_STEP: usize = 256;

#[derive(Debug)]
pub(super) struct ModelInfo {
    pub manifest: ModelManifest,
    pub layout: ModelLayout,
    pub metadata: ModelMetadata,
    pub decoder: Option<DecoderConfig>,
    pub encoder: Option<EncoderConfig>,
    pub vision: Option<VisionConfig>,
    pub vision_readiness: Option<TensorReadiness>,
    pub contract: Option<DecoderExecutionContract>,
    pub cache_layout: Option<architecture::CacheLayout>,
    pub task_plan: TaskExecutionPlan,
    pub tensor_count: usize,
    pub weight_bytes: u64,
    pub cache_step: usize,
    pub prefill_step: usize,
    pub tokenizer: Option<TokenizerInfo>,
    pub tokenizer_error: Option<String>,
    pub metal_memory: MemoryStats,
}

#[derive(Debug)]
pub(super) struct LoadedModel {
    pub info: ModelInfo,
    pub(super) stream: Stream,
    pub(super) execution: LoadedExecution,
    pub(super) vision_model: Option<LoadedVisionModel>,
    pub(super) prefixes: PrefixCache,
    pub(super) sessions: HashMap<Uuid, SessionState>,
    recovery: recovery::ExecutionRecovery,
    pub(super) active_prefills: super::prefill::ActivePrefills,
    /// Whether the history limit holds room for a prefill still in flight.
    pub(super) history_prefill_reserved: bool,
}

#[derive(Debug)]
pub(super) enum LoadedExecution {
    Generation(DecoderModel),
    Embedding(TextEmbeddingModel),
    SequenceScoring(Box<SequenceScoringModel>),
}

impl LoadedExecution {
    pub(super) fn decoder(&self) -> Result<&DecoderModel> {
        match self {
            Self::Generation(model) => Ok(model),
            Self::Embedding(_) | Self::SequenceScoring(_) => {
                Err(Error::UnsupportedModel("loaded task does not support generation".into()))
            },
        }
    }
}

#[derive(Debug)]
pub(super) enum LoadedVisionModel {
    Pooled(PooledVisionTower),
    SpatialMerge(SpatialMergeVisionTower),
    PixelShuffle(PixelShuffleVisionTower),
}

#[derive(Debug)]
pub(super) enum NativeOutput {
    Greedy(u32),
    Logits(Array),
    /// A speculative step's token after the drafts it kept.
    Verified {
        next: u32,
        accepted: Vec<u32>,
    },
}

impl LoadedModel {
    pub(super) fn decode_admitted(
        &mut self,
        session: Uuid,
        token: u32,
        sampling: &SamplingLogits,
        bounds: Option<&runtime::speculation::DraftBounds>,
    ) -> Result<NativeOutput> {
        let model = self.execution.decoder()?;
        let stream = &self.stream;
        let state = self.sessions.get_mut(&session).ok_or_else(|| Error::Session {
            model: self.info.manifest.id.clone(),
            session,
        })?;
        if state.pending.is_none() && state.speculation.is_some() {
            return super::speculation::step::decode(model, stream, state, token, sampling, bounds);
        }
        if state.pending.is_some() {
            if *sampling == SamplingLogits::None && model.has_decode_plan_candidates() {
                let key = crate::engine::DecodePlanKey {
                    model: self.info.manifest.id.to_string(),
                    weight_bytes: self.info.weight_bytes,
                    context_bucket: crate::engine::decode_context_bucket(state.position),
                    batch: 1,
                };
                return super::decode_tuning::decode_pending(
                    model,
                    stream,
                    state,
                    key,
                    token,
                    sampling,
                    &mut self.recovery,
                );
            }
            return super::step::decode_pending(model, stream, state, token, sampling);
        }
        let position = state.model_position()?;
        let logits = super::step::forward_token(model, stream, state, token, position, false)?;
        state.position += 1;
        super::step::output(model, stream, state, logits, sampling)
    }

    pub(super) fn session_cached_tokens(&self, session: Uuid) -> Result<usize> {
        self.sessions.get(&session).map_or_else(
            || {
                Err(Error::Session {
                    model: self.info.manifest.id.clone(),
                    session,
                })
            },
            |state| Ok(state.position),
        )
    }

    pub(super) fn resident_cached_tokens(&self) -> usize {
        self.sessions.values().map(|state| state.position).sum()
    }

    pub(super) fn release_session(&mut self, session: Uuid) -> Result<()> {
        self.recover_execution()?;
        if self.sessions.contains_key(&session) {
            self.flush_decode_graphs()?;
        }
        let _removed = self.sessions.remove(&session);
        let _reclaimed = Self::reclaim_prefill_allocator_cache()?;
        Ok(())
    }

    pub(super) fn has_non_paged_state(&self) -> bool {
        self.info
            .cache_layout
            .as_ref()
            .is_some_and(architecture::CacheLayout::has_non_paged_state)
    }

    pub(super) const fn prefix_cache_enabled(&self) -> bool {
        self.prefixes.enabled()
    }

    pub(super) const fn prefix_cache_capacity(&self) -> usize {
        self.prefixes.capacity()
    }

    pub(super) const fn prefix_cache_byte_capacity(&self) -> usize {
        self.prefixes.byte_capacity()
    }

    pub(super) fn prefix_cache_resident_bytes(&self) -> usize {
        self.prefixes.resident_bytes()
    }

    pub(super) fn clear_prefix_cache(&mut self) {
        self.prefixes.clear();
    }

    pub fn stream(&self) -> &Stream {
        &self.stream
    }

    pub fn embed(&self, token_ids: &[u32], dimensions: usize) -> Result<Vec<f32>> {
        let LoadedExecution::Embedding(model) = &self.execution else {
            return Err(Error::UnsupportedModel("loaded task does not expose embeddings".into()));
        };
        Ok(model.embed(token_ids, dimensions, &self.stream)?)
    }

    pub fn score(&self, token_ids: &[u32]) -> Result<f32> {
        let LoadedExecution::SequenceScoring(model) = &self.execution else {
            return Err(Error::UnsupportedModel(
                "loaded task does not expose sequence scores".into(),
            ));
        };
        Ok(model.score(token_ids, &self.stream)?)
    }

    #[must_use]
    pub(super) fn fusion_summary(&self) -> (usize, usize, usize, usize) {
        self.execution.decoder().map_or((0, 0, 0, 0), DecoderModel::fusion_summary)
    }

    pub(super) fn expert_fusion_summary(&self) -> String {
        self.execution.decoder().map_or_else(
            |_| "expert fusion is not applicable to this task".into(),
            DecoderModel::expert_fusion_summary,
        )
    }

    pub(super) fn prefill_chunk_len(&self, position: usize, remaining: usize) -> usize {
        #[cfg(test)]
        if let Some(limit) = self.stream.config().diagnostics.prefill_chunk_limit {
            return prefill::bounded_step_with_limit(
                self.info.prefill_step,
                position,
                remaining,
                limit.get(),
            );
        }
        prefill::bounded_prefill_step(self.info.prefill_step, position, remaining)
    }
}
