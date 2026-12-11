use architecture::{CacheLayout, LayerCacheKind};
use models::semantic::{DecoderLayerSpec, MixerSpec};
use runtime::kv::KvStorageSpec;

use super::LoadedModel;
use crate::{
    engine::{Error as EngineError, prefers_expanded_attention},
    native::error::Result,
};

/// The widest head MLX's fused attention takes in prefill.
const FUSED_PREFILL_MAX_HEAD_DIM: usize = 256;
/// Scores and their softmax, both resident in unfused attention.
const SCORE_COPIES: usize = 2;
/// Target score block budget in expanded latent attention (512 MiB).
const LATENT_SCORE_BLOCK_BYTES: usize = 512 * 1024 * 1024;
/// Expanded latent attention materializes `content_keys` (`nope`),
/// `rotary_keys` (`rope`), their concatenated `keys` (`nope + rope`), and
/// `values` (`value`) in BF16 simultaneously.
const EXPANDED_KEY_COPIES: usize = 2;
const BF16_BYTES: usize = size_of::<u16>();

impl LoadedModel {
    /// The scores and probabilities a packed prefill step holds at once for
    /// its widest layer whose attention MLX cannot fuse: unfused softmax layers
    /// (`head_dim > 256`) materialize all `batch · heads · sequence · context`
    /// scores, while expanded latent attention chunks queries up to
    /// [`LATENT_SCORE_BLOCK_BYTES`] (or one query row if wider).
    pub(super) fn materialized_score_bytes(
        &self,
        batch: usize,
        sequence: usize,
        context: usize,
    ) -> Result<usize> {
        let Some(contract) = self.info.contract.as_ref() else {
            return Ok(0);
        };
        let mut largest = 0_usize;
        for layer in &contract.semantic.decoder.layers {
            let bytes = match &layer.mixer {
                MixerSpec::SoftmaxAttention(attention)
                    if attention.head_dim > FUSED_PREFILL_MAX_HEAD_DIM =>
                {
                    checked_product(&[
                        batch,
                        attention.query_heads,
                        sequence,
                        context,
                        size_of::<f32>(),
                        SCORE_COPIES,
                    ])?
                },
                MixerSpec::LatentAttention(latent) => {
                    let per_query = checked_product(&[
                        batch,
                        latent.query_heads,
                        context,
                        size_of::<f32>(),
                        SCORE_COPIES,
                    ])?;
                    let whole =
                        per_query.checked_mul(sequence).ok_or(EngineError::ShapeOverflow)?;
                    whole.min(LATENT_SCORE_BLOCK_BYTES.max(per_query))
                },
                _ => 0,
            };
            largest = largest.max(bytes);
        }
        Ok(largest)
    }

    /// Transient BF16 bytes materialized by the widest latent-attention layer
    /// when `sequence` queries over `context` tokens take the expanded path.
    pub(super) fn latent_expansion_bytes(
        &self,
        batch: usize,
        sequence: usize,
        context: usize,
    ) -> Result<usize> {
        let Some(contract) = self.info.contract.as_ref() else {
            return Ok(0);
        };
        latent_expansion_workspace_bytes(
            &contract.semantic.decoder.layers,
            batch,
            sequence,
            context,
        )
    }

    /// K/V bytes of `tokens`: what a prefix snapshot of them is charged
    /// against the prefix cache's budget.
    pub(crate) fn estimated_prefix_bytes(&self, tokens: usize) -> Result<usize> {
        let Some(contract) = self.info.contract.as_ref() else {
            return Ok(0);
        };
        let layout = CacheLayout::for_metal(&contract.semantic.decoder);
        let cache = self.stream.config().kv_cache;
        let mut total = 0_usize;
        for entry in &layout.layers {
            let (shape, length) = match entry.kind {
                LayerCacheKind::Paged { shape } => (shape, tokens),
                LayerCacheKind::Ring { shape, window, .. } => (shape, tokens.min(window.get())),
                LayerCacheKind::SharedFrom { .. } | LayerCacheKind::Recurrent(_) => continue,
            };
            let budget = KvStorageSpec {
                key_head_dim: shape.key_width,
                value_head_dim: shape.value_width,
                ..KvStorageSpec::new(cache, shape.heads, shape.key_width)
            }
            .memory_budget();
            let bytes = length
                .checked_mul(budget.data_bytes_per_token + budget.scale_bytes_per_token)
                .ok_or(EngineError::ShapeOverflow)?;
            total = total.checked_add(bytes).ok_or(EngineError::ShapeOverflow)?;
        }
        Ok(total)
    }
}

pub(super) fn latent_expansion_workspace_bytes(
    layers: &[DecoderLayerSpec],
    batch: usize,
    sequence: usize,
    context: usize,
) -> Result<usize> {
    if !prefers_expanded_attention(sequence, context) {
        return Ok(0);
    }
    let mut largest = 0_usize;
    for layer in layers {
        if let MixerSpec::LatentAttention(latent) = &layer.mixer {
            let key_width = latent
                .nope_head_dim
                .checked_add(latent.rope_head_dim)
                .ok_or(EngineError::ShapeOverflow)?;
            let width = key_width
                .checked_mul(EXPANDED_KEY_COPIES)
                .and_then(|keys| keys.checked_add(latent.value_head_dim))
                .ok_or(EngineError::ShapeOverflow)?;
            let bytes = checked_product(&[batch, latent.query_heads, context, width, BF16_BYTES])?;
            largest = largest.max(bytes);
        }
    }
    Ok(largest)
}

fn checked_product(factors: &[usize]) -> Result<usize> {
    Ok(factors
        .iter()
        .copied()
        .try_fold(1_usize, usize::checked_mul)
        .ok_or(EngineError::ShapeOverflow)?)
}
