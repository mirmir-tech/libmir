use std::{num::NonZeroUsize, time::Duration};

use async_trait::async_trait;
use foundation::model::{ModelId, ModelManifest};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::{DecodeBatchOutput, DecodeBatchRequest, DeviceSampling, TokenMask};
use crate::{
    error::Result,
    kv::{BlockMove, BlockTable, FreedBlock},
    trace::ModelTrace,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelHandle {
    pub id: ModelId,
    pub backend: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenEvent {
    pub token_id: Option<u32>,
    pub text: String,
    pub finished: bool,
}

#[derive(Debug, Clone)]
pub struct LogitsTrace {
    pub shape: Vec<i32>,
    pub values: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct CandidateLogitsTrace {
    pub token_ids: Vec<u32>,
    pub scores: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SamplingLogits {
    None,
    Masked {
        mask: TokenMask,
        sampling: DeviceSampling,
    },
    Full,
    TopK {
        k: usize,
        vocab_size: usize,
    },
    SampleTopK {
        k: usize,
        vocab_size: usize,
        temperature: f32,
        draw: f32,
    },
    Sample {
        vocab_size: usize,
        temperature: f32,
        top_p: f32,
        top_k: usize,
        draw: f32,
    },
}

impl SamplingLogits {
    #[must_use]
    pub const fn requires_history(&self) -> bool {
        matches!(self, Self::Full | Self::TopK { .. })
    }
}

impl LogitsTrace {
    #[must_use]
    pub fn finite_count(&self) -> usize {
        self.values.iter().filter(|value| value.is_finite()).count()
    }

    #[must_use]
    pub fn non_finite_count(&self) -> usize {
        self.values.len().saturating_sub(self.finite_count())
    }

    #[must_use]
    pub fn finite_min_max(&self) -> Option<(f32, f32)> {
        let mut finite = self.values.iter().copied().filter(|value| value.is_finite());
        let first = finite.next()?;
        Some(finite.fold((first, first), |(min, max), value| (min.min(value), max.max(value))))
    }
}

impl CandidateLogitsTrace {
    #[must_use]
    pub fn len(&self) -> usize {
        self.token_ids.len().min(self.scores.len())
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Debug, Clone)]
pub struct PrefillRequest {
    pub model: ModelHandle,
    pub session_id: Uuid,
    pub prompt_tokens: Vec<u32>,
    pub cache_checkpoints: Vec<usize>,
    pub block_table: BlockTable,
    /// Cached blocks the runtime moved out of the table's way, whose K/V the
    /// backend copies from `from` to `to` before the prefill writes.
    pub block_moves: Vec<BlockMove>,
    /// Blocks freed across the cache since the previous request, whose
    /// storage a backend mapping blocks individually may give back.
    pub freed_blocks: Vec<FreedBlock>,
    pub cached_tokens: usize,
    /// Maximum generated tokens, including the first prefill prediction;
    /// unknown for raw prefill.
    pub generation_tokens: Option<NonZeroUsize>,
    pub sampling_logits: SamplingLogits,
}

impl PrefillRequest {
    /// Last complete K/V block whose recurrent state can be reused safely.
    #[must_use]
    pub fn terminal_cache_checkpoint(&self) -> Option<usize> {
        let block = self.block_table.block_size().filter(|block| *block > 0)?;
        let before_tail = self.prompt_tokens.len().checked_sub(block)?;
        let checkpoint = before_tail / block * block;
        (checkpoint > 0).then_some(checkpoint)
    }
}

#[derive(Debug, Clone)]
pub struct PrefillOutput {
    pub accepted_tokens: usize,
    pub next_token: Option<u32>,
    pub trace: Option<String>,
    pub logits: Option<LogitsTrace>,
    pub candidates: Option<CandidateLogitsTrace>,
    pub timings: Option<PrefillTimings>,
}

#[derive(Debug, Clone, Copy, Default, Eq, PartialEq)]
pub struct PrefillTimings {
    pub cache_prepare: Duration,
    pub scheduler_queue: Duration,
    pub backend_wait: Duration,
    pub backend_execution: Duration,
}

#[derive(Debug, Clone)]
pub struct DecodeRequest {
    pub model: ModelHandle,
    pub session_id: Uuid,
    pub token_id: u32,
    pub block_table: BlockTable,
    pub sampling_logits: SamplingLogits,
    /// Set when the caller takes the backend's tokens as they are, so a
    /// backend with a prediction module may verify drafts after `token_id`
    /// within these bounds.
    pub speculation: Option<crate::speculation::DraftBounds>,
}

#[derive(Debug, Clone)]
pub struct DecodeOutput {
    /// Speculative drafts the backend verified and processed after the fed
    /// token, before `event`'s token; empty without speculation.
    pub accepted: Vec<u32>,
    /// The drafts the backend holds for the next step, after a masked
    /// speculative step: the host masks them before that step verifies them
    /// (see [`crate::speculation::DraftBounds::masked`]). Empty otherwise.
    pub drafts: Vec<u32>,
    pub event: TokenEvent,
    pub logits: Option<LogitsTrace>,
    pub candidates: Option<CandidateLogitsTrace>,
    pub timings: Option<DecodeTimings>,
}

#[derive(Debug, Clone, Copy, Default, Eq, PartialEq)]
pub struct DecodeTimings {
    pub scheduler_queue: Duration,
    pub backend_wait: Duration,
    pub backend_execution: Duration,
    pub device_execution: Option<Duration>,
    pub batch_rows: usize,
}

#[derive(Debug, Clone)]
pub struct EmbeddingRequest {
    pub model: ModelHandle,
    pub inputs: Vec<Vec<u32>>,
    pub dimensions: usize,
}

#[derive(Debug, Clone)]
pub struct EmbeddingOutput {
    pub embeddings: Vec<Vec<f32>>,
    pub prompt_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct SequenceScoringRequest {
    pub model: ModelHandle,
    pub pairs: Vec<Vec<u32>>,
}

#[derive(Debug, Clone)]
pub struct SequenceScoringOutput {
    pub scores: Vec<f32>,
    pub prompt_tokens: usize,
}

#[async_trait]
pub trait Backend: Send + Sync {
    #[must_use]
    fn info(&self) -> super::BackendInfo;
    async fn load_model(&self, manifest: &ModelManifest) -> Result<ModelHandle>;
    async fn model_trace(&self, model: &ModelHandle) -> Result<ModelTrace>;
    async fn prefill(&self, request: PrefillRequest) -> Result<PrefillOutput>;
    async fn decode(&self, request: DecodeRequest) -> Result<DecodeOutput>;
    async fn decode_batch(&self, request: DecodeBatchRequest) -> Result<DecodeBatchOutput>;
    async fn embed(&self, request: EmbeddingRequest) -> Result<EmbeddingOutput>;
    async fn score_sequences(
        &self,
        request: SequenceScoringRequest,
    ) -> Result<SequenceScoringOutput>;
}
