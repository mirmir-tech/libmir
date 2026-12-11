use super::step::MaskBias;
use crate::engine::{Array, DecoderCache};

#[derive(Debug)]
pub(super) struct SessionState {
    pub(super) cache: DecoderCache,
    pub(super) position: usize,
    pub(super) rope_position_delta: i32,
    pub(super) pending: Option<PendingDecode>,
    /// Multi-token prediction rows and K/V of a speculating session.
    pub(super) speculation: Option<super::speculation::SpeculativeState>,
    /// The device bias of the token mask this session last sampled under.
    pub(super) mask_bias: Option<Box<MaskBias>>,
}

impl SessionState {
    pub(super) const fn new(cache: DecoderCache) -> Self {
        Self {
            cache,
            position: 0,
            rope_position_delta: 0,
            pending: None,
            speculation: None,
            mask_bias: None,
        }
    }

    pub(super) const fn from_prefix(cache: DecoderCache, position: usize) -> Self {
        Self {
            cache,
            position,
            rope_position_delta: 0,
            pending: None,
            speculation: None,
            mask_bias: None,
        }
    }

    pub(super) fn model_position(&self) -> crate::native::error::Result<usize> {
        let position = i64::try_from(self.position)? + i64::from(self.rope_position_delta);
        Ok(usize::try_from(position)?)
    }

    pub(super) fn snapshot(&self) -> crate::native::error::Result<Self> {
        let cache_offset = self.cache.cached_tokens()?;
        Ok(Self {
            cache: self.cache.snapshot_at(cache_offset)?,
            position: self.position,
            rope_position_delta: self.rope_position_delta,
            pending: self.pending.as_ref().map(PendingDecode::snapshot).transpose()?,
            speculation: self
                .speculation
                .as_ref()
                .map(super::speculation::SpeculativeState::snapshot)
                .transpose()?,
            mask_bias: None,
        })
    }
}

#[derive(Debug)]
pub(super) struct PendingDecode {
    pub(super) token_id: u32,
    pub(super) logits: Array,
}

impl PendingDecode {
    fn snapshot(&self) -> crate::native::error::Result<Self> {
        Ok(Self {
            token_id: self.token_id,
            logits: self.logits.snapshot()?,
        })
    }
}
