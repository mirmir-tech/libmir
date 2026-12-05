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
        Array::from_native(stream.native().graph().scaled_dot_product_attention(
            queries.native(),
            keys.native(),
            values.native(),
            mirtal::ScaledDotProductAttention { scale: self.scale, mask, sinks: None },
        )?)
    }
}
