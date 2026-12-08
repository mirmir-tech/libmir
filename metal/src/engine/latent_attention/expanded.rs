//! Prefill attends per head: the cached latents expand into each head's
//! content keys and values (`[latent·W_UKᵀ ‖ k_pe]`, `latent·W_UVᵀ`), so
//! scores run over `nope + rope` channels and values over `value`, not over
//! the `rank + rope`-wide latent rows the absorbed product reads. Prefill
//! amortizes the expansion over its queries; decode stays absorbed.

use std::result::Result as StdResult;

use mirtal::{AttentionMask, ScaledDotProductAttention};

use super::LatentAttention;
use crate::engine::{Array, Result, Stream};

/// The scores one query block of the expanded prefill may hold.
const SCORE_BLOCK_BYTES: usize = 512 << 20;
/// Unfused attention materializes both raw scores and softmax probabilities.
const SCORE_COPIES: usize = 2;
/// Alignment for query block sizes when the budget allows at least one full
/// tile.
const QUERY_BLOCK_ALIGNMENT: usize = 64;

impl LatentAttention {
    /// Attends `[content, rotary]` queries `[rows, heads, sequence, ..]`
    /// over `[latent, rotary key]` history rows `[rows, 1, tokens, ..]`;
    /// returns `[rows, heads, sequence, value]`.
    pub(super) fn expanded(
        &self,
        [content, rotary]: [&Array; 2],
        [latent, rotary_key]: [&Array; 2],
        mask: AttentionMask<'_>,
        position: i32,
        stream: &Stream,
    ) -> Result<Array> {
        let content_keys = self.up.expand_keys(latent, stream)?;
        let rotary_keys = Array::from_native(stream.native().graph().repeat(
            rotary_key.astype_like(&content_keys, stream)?.native(),
            self.heads,
            1,
        )?)?;
        let keys = Array::concatenate(&[&content_keys, &rotary_keys], 3, stream)?;
        let values = self.up.expand_values(latent, stream)?;
        let queries = Array::concatenate(
            &[&content.astype_like(&keys, stream)?, &rotary.astype_like(&keys, stream)?],
            3,
            stream,
        )?;
        let sequence = queries.shape()?[2];
        let queries = self.rotary.temper(&queries, position, sequence, stream)?;
        self.attend_blocks(&queries, &keys, &values, mask, SCORE_BLOCK_BYTES, stream)
    }

    /// Scaled dot-product attention in query blocks whose scores stay under
    /// `budget` bytes ([`SCORE_BLOCK_BYTES`] in prefill): MLX materializes
    /// every score of this head width, which at 32k tokens and five rows
    /// outgrew the device. A causal block sees the keys up to its last
    /// query; a mask array is cut to its queries.
    pub(super) fn attend_blocks(
        &self,
        queries: &Array,
        keys: &Array,
        values: &Array,
        mask: AttentionMask<'_>,
        budget: usize,
        stream: &Stream,
    ) -> Result<Array> {
        let attend = |queries: &Array, keys: &Array, values: &Array, mask| {
            self.attend(queries, keys, values, mask, stream)
        };
        let shape = queries
            .shape()?
            .into_iter()
            .map(usize::try_from)
            .collect::<StdResult<Vec<_>, _>>()?;
        let &[rows, heads, sequence, width] = shape.as_slice() else {
            return attend(queries, keys, values, mask);
        };
        let tokens = usize::try_from(keys.shape()?[2])?;
        let value_width = usize::try_from(values.shape()?[3])?;
        let per_query = rows
            .saturating_mul(heads)
            .saturating_mul(tokens)
            .saturating_mul(size_of::<f32>())
            .saturating_mul(SCORE_COPIES)
            .max(1);
        let raw_block = (budget / per_query).max(1);
        let block = if raw_block >= QUERY_BLOCK_ALIGNMENT {
            raw_block / QUERY_BLOCK_ALIGNMENT * QUERY_BLOCK_ALIGNMENT
        } else {
            raw_block
        };
        if block >= sequence {
            return attend(queries, keys, values, mask);
        }
        let mut outputs = Vec::new();
        for start in (0..sequence).step_by(block) {
            let end = (start + block).min(sequence);
            let query = queries.slice(&[0, 0, start, 0], &[rows, heads, end, width], stream)?;
            let output = match mask {
                AttentionMask::Causal => {
                    // Queries end the keys: this block's last sees `visible`.
                    let visible = tokens.saturating_sub(sequence - end);
                    let keys = keys.slice(&[0, 0, 0, 0], &[rows, heads, visible, width], stream)?;
                    let values = values.slice(
                        &[0, 0, 0, 0],
                        &[rows, heads, visible, value_width],
                        stream,
                    )?;
                    attend(&query, &keys, &values, AttentionMask::Causal)?
                },
                AttentionMask::None => attend(&query, keys, values, AttentionMask::None)?,
                AttentionMask::Array(array) => {
                    let dimensions = array.shape()?.dimensions().to_vec();
                    let cut = if dimensions.len() >= 2 && dimensions[dimensions.len() - 2] > 1 {
                        let axis = dimensions.len() - 2;
                        let mut begin = vec![0; dimensions.len()];
                        let mut stop = dimensions;
                        begin[axis] = start;
                        stop[axis] = end;
                        Some(stream.native().graph().slice(array, &begin, &stop)?)
                    } else {
                        None
                    };
                    let slice_mask =
                        cut.as_ref().map_or(AttentionMask::Array(array), AttentionMask::Array);
                    self.attend(&query, keys, values, slice_mask, stream)?
                },
            };
            outputs.push(output);
        }
        Array::concatenate(&outputs.iter().collect::<Vec<_>>(), 2, stream)
    }

    pub(super) fn attend(
        &self,
        queries: &Array,
        keys: &Array,
        values: &Array,
        mask: AttentionMask<'_>,
        stream: &Stream,
    ) -> Result<Array> {
        Array::from_native(stream.native().graph().scaled_dot_product_attention(
            queries.native(),
            keys.native(),
            values.native(),
            ScaledDotProductAttention { scale: self.scale, mask, sinks: None },
        )?)
    }
}
