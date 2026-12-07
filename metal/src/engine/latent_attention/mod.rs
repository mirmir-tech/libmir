//! Multi-head latent attention (`DeepSeek-V2/V3`, Kimi, Mistral Small 4):
//! each token caches one normalized key/value latent and one rotary key
//! shared by every head, and attention runs absorbed in latent space.
//!
//! Queries absorb the key up-projection (`q_nope · W_UK`), so scores against
//! the cached `[latent ‖ k_pe]` rows are `q_abs · latent + q_pe · k_pe`; the
//! softmax-weighted latents leave through the value up-projection `W_UV`.
//! The cache stores each `kv_lora_rank + rope_dim` row as the key and value
//! halves of one head ([`LatentRow`]).

mod expanded;
mod rotary;
mod row;
#[cfg(test)]
mod tests;
mod weights;

use models::{semantic::LatentAttentionSpec, weights::LatentAttentionBindings};

use self::{
    rotary::LatentRotary,
    row::LatentRow,
    weights::{LatentQuery, LatentUp},
};
use crate::engine::{
    Array, KvCache, ModelTensors, NormWeight, PagedContextMode, Result, Stream,
    binding::BoundLinear, paged_attention_min_context,
};

/// Queries from which expanding the cached latents into per-head keys and
/// values pays for itself, plus one more per [`EXPANDED_HISTORY_PER_QUERY`]
/// history tokens: the expansion costs time and memory in the history alone,
/// the absorbed product in queries times history.
///
/// Measured on M5 Pro with MLX 0.32.4 at Kimi Linear's latent geometry (32
/// heads, rank 512, nope 128, rope 64, value 128), time per attention call
/// (expanded K/V and the softmax product, both paths' up-projections):
///
/// | history | absorbed faster up to | expanded faster from |
/// |--------:|----------------------:|---------------------:|
/// | 4,096   | 256 queries           | 320                  |
/// | 8,192   | 256                   | 320                  |
/// | 16,384  | 256                   | 320                  |
/// | 32,768  | 320                   | 384                  |
/// | 65,536  | 384                   | 448                  |
///
/// The absorbed path also holds less: at 32k history and 64 queries 209 MiB
/// of transients against the expansion's 1,029 MiB. A `1/64` query-to-history
/// ratio expanded 64-query follow-ups at 4k history, a third slower and five
/// times the memory.
const EXPANDED_MIN_QUERIES: usize = 280;
/// History tokens that add one query to [`EXPANDED_MIN_QUERIES`].
const EXPANDED_HISTORY_PER_QUERY: usize = 512;

/// Whether `sequence` queries attending over `history` total tokens should use
/// the expanded per-head path rather than absorbed latent attention.
#[must_use]
pub const fn prefers_expanded_attention(sequence: usize, history: usize) -> bool {
    sequence > 1 && sequence >= EXPANDED_MIN_QUERIES + history / EXPANDED_HISTORY_PER_QUERY
}

#[derive(Debug)]
pub struct LatentAttention {
    query: LatentQuery,
    key_value_down: BoundLinear,
    key_value_norm: NormWeight,
    up: LatentUp,
    output: BoundLinear,
    rotary: LatentRotary,
    row: LatentRow,
    heads: i32,
    nope: i32,
    rope: i32,
    value: i32,
    epsilon: f32,
    scale: f32,
}

impl LatentAttention {
    pub fn load(
        tensors: &ModelTensors,
        spec: &LatentAttentionSpec,
        bindings: LatentAttentionBindings<'_>,
        stream: &Stream,
    ) -> Result<Self> {
        let epsilon: f32 = spec.latent_normalization.epsilon.to_string().parse()?;
        Ok(Self {
            query: LatentQuery::load(tensors, bindings.query, stream)?,
            key_value_down: BoundLinear::load(tensors, bindings.key_value_down, stream)?,
            key_value_norm: NormWeight::load_name(tensors, &bindings.key_value_norm.source)?,
            up: LatentUp::load(tensors, bindings.key_value_up, spec, stream)?,
            output: BoundLinear::load(tensors, bindings.output, stream)?,
            rotary: LatentRotary::new(spec)?,
            row: LatentRow::new(spec.key_value_rank, spec.rope_head_dim)?,
            heads: i32::try_from(spec.query_heads)?,
            nope: i32::try_from(spec.nope_head_dim)?,
            rope: i32::try_from(spec.rope_head_dim)?,
            value: i32::try_from(spec.value_head_dim)?,
            epsilon,
            scale: spec.scale.to_string().parse()?,
        })
    }

    /// Attends `[1, sequence, hidden]` normalized hidden states at
    /// `position` over one cache.
    pub fn forward(
        &self,
        input: &Array,
        cache: &mut KvCache,
        position: i32,
        causal: bool,
        stream: &Stream,
    ) -> Result<Array> {
        let shape = input.shape()?;
        let (rows, sequence) = (shape[0], shape[1]);
        // `[rows, heads, sequence, nope + rope]`.
        let query = self
            .query
            .forward(input, stream, self.epsilon)?
            .reshape(&[rows, sequence, self.heads, self.nope + self.rope], stream)?
            .transpose(&[0, 2, 1, 3], stream)?;
        let (nope, rope) = (usize::try_from(self.nope)?, usize::try_from(self.nope + self.rope)?);
        let stop = |end: usize| -> Result<Vec<usize>> {
            Ok(vec![
                usize::try_from(rows)?,
                usize::try_from(self.heads)?,
                usize::try_from(sequence)?,
                end,
            ])
        };
        let content_query = query.slice(&[0, 0, 0, 0], &stop(nope)?, stream)?;
        let rotary_query = query.slice(&[0, 0, 0, nope], &stop(rope)?, stream)?;
        let rotary_query = self.rotary.apply(&rotary_query, position, stream)?;
        // `[rows, 1, sequence, rank + rope]`: the normalized latent and the
        // rotated shared key of every new token.
        let compressed = self.key_value_down.forward(input, stream)?.expand_dims(&[1], stream)?;
        let (latent, rotary_key) = self.row.split(&compressed, stream)?;
        let latent = self.key_value_norm.apply(&latent, self.epsilon, stream)?;
        let rotary_key = self.rotary.apply(&rotary_key, position, stream)?;
        let new_rows =
            Array::concatenate(&[&latent, &rotary_key.astype_like(&latent, stream)?], 3, stream)?;
        let (keys, values) = self.row.halves(&new_rows, stream)?;
        let context = cache.update_for_attention_mode(
            &keys,
            &values,
            stream,
            paged_attention_min_context(stream),
            PagedContextMode::View,
        )?;
        let history = LatentRow::join(&context.keys, &context.values, stream)?;
        let history_tokens = usize::try_from(history.shape()?[2])?;
        let sequence_tokens = usize::try_from(sequence)?;
        let (history_latent, history_rotary) = self.row.split(&history, stream)?;
        let mask = match context.mask.as_ref() {
            Some(mask) => mirtal::AttentionMask::Array(mask.native()),
            None if causal && sequence > 1 => mirtal::AttentionMask::Causal,
            None => mirtal::AttentionMask::None,
        };
        if prefers_expanded_attention(sequence_tokens, history_tokens) {
            let attended = self.expanded(
                [&content_query, &rotary_query],
                [&history_latent, &history_rotary],
                mask,
                position,
                stream,
            )?;
            let output = attended
                .transpose(&[0, 2, 1, 3], stream)?
                .reshape(&[rows, sequence, self.heads * self.value], stream)?;
            return self.output.forward(&output, stream);
        }
        let absorbed = self.up.absorb_query(&content_query, stream)?;
        let queries = Array::concatenate(
            &[&absorbed, &rotary_query.astype_like(&absorbed, stream)?],
            3,
            stream,
        )?;
        let queries = self.rotary.temper(&queries, position, sequence, stream)?;
        // Scores against `[latent ‖ k_pe]`, values the latents themselves.
        let attended = Array::from_native(stream.native().graph().scaled_dot_product_attention(
            queries.native(),
            history.native(),
            history_latent.native(),
            mirtal::ScaledDotProductAttention { scale: self.scale, mask, sinks: None },
        )?)?;
        let output = self
            .up
            .expand_values(&attended, stream)?
            .transpose(&[0, 2, 1, 3], stream)?
            .reshape(&[rows, sequence, self.heads * self.value], stream)?;
        self.output.forward(&output, stream)
    }
}
