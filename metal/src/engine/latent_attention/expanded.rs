//! Prefill attends per head: the cached latents expand into each head's
//! content keys and values (`[latent·W_UKᵀ ‖ k_pe]`, `latent·W_UVᵀ`), so
//! scores run over `nope + rope` channels and values over `value`, not over
//! the `rank + rope`-wide latent rows the absorbed product reads. Prefill
//! amortizes the expansion over its queries; decode stays absorbed.

use super::LatentAttention;
use crate::engine::{Array, Result, Stream};

impl LatentAttention {
    /// Attends `[content, rotary]` queries `[rows, heads, sequence, ..]`
    /// over `[latent, rotary key]` history rows `[rows, 1, tokens, ..]`;
    /// returns `[rows, heads, sequence, value]`.
    pub(super) fn expanded(
        &self,
        [content, rotary]: [&Array; 2],
        [latent, rotary_key]: [&Array; 2],
        mask: mirtal::AttentionMask<'_>,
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
        mask: mirtal::AttentionMask<'_>,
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
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let &[rows, heads, sequence, width] = shape.as_slice() else {
            return attend(queries, keys, values, mask);
        };
        let tokens = usize::try_from(keys.shape()?[2])?;
        let value_width = usize::try_from(values.shape()?[3])?;
        let per_query = rows * heads * tokens * size_of::<f32>();
        let block = (budget / per_query.max(1)) / 64 * 64;
        let block = block.max(64);
        if block >= sequence {
            return attend(queries, keys, values, mask);
        }
        let mut outputs = Vec::new();
        for start in (0..sequence).step_by(block) {
            let end = (start + block).min(sequence);
            let query = queries.slice(&[0, 0, start, 0], &[rows, heads, end, width], stream)?;
            let output = match mask {
                mirtal::AttentionMask::Causal => {
                    // Queries end the keys: this block's last sees `visible`.
                    let visible = tokens - (sequence - end);
                    let keys = keys.slice(&[0, 0, 0, 0], &[rows, heads, visible, width], stream)?;
                    let values = values.slice(
                        &[0, 0, 0, 0],
                        &[rows, heads, visible, value_width],
                        stream,
                    )?;
                    attend(&query, &keys, &values, mirtal::AttentionMask::Causal)?
                },
                mirtal::AttentionMask::None => {
                    attend(&query, keys, values, mirtal::AttentionMask::None)?
                },
                mirtal::AttentionMask::Array(array) => {
                    let dimensions = array.shape()?.dimensions().to_vec();
                    let axis = dimensions.len() - 2;
                    let mut begin = vec![0; dimensions.len()];
                    let mut stop = dimensions.clone();
                    begin[axis] = start;
                    stop[axis] = end;
                    let cut = stream.native().graph().slice(array, &begin, &stop)?;
                    self.attend(&query, keys, values, mirtal::AttentionMask::Array(&cut), stream)?
                },
            };
            outputs.push(output);
        }
        Array::concatenate(&outputs.iter().collect::<Vec<_>>(), 2, stream)
    }
}

impl LatentAttention {
    pub(super) fn attend(
        &self,
        queries: &Array,
        keys: &Array,
        values: &Array,
        mask: mirtal::AttentionMask<'_>,
        stream: &Stream,
    ) -> Result<Array> {
        Array::from_native(stream.native().graph().scaled_dot_product_attention(
            queries.native(),
            keys.native(),
            values.native(),
            mirtal::ScaledDotProductAttention { scale: self.scale, mask, sinks: None },
        )?)
    }
}

/// The scores one query block of the expanded prefill may hold.
const SCORE_BLOCK_BYTES: usize = 512 << 20;
