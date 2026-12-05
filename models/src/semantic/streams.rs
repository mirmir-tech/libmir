//! Residual streams beyond one hidden-state row (Qwen4).

use serde::{Deserialize, Serialize};

/// Hyper-connections: the residual is `streams` hidden-size rows.
///
/// Before each sublayer (mixer, feed-forward) a mixer normalizes each row (RMS,
/// unit-offset weight), weighs it by `σ(up(silu(down(n) / streams)))` through
/// a `rank`-wide bottleneck and averages the rows into the sublayer's input;
/// the sublayer's output joins each row scaled by `2·σ(inject(n) / streams)`.
/// The embedding starts every row; after the last layer a final mixer
/// without injection averages them, in place of the final norm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HyperConnectionsSpec {
    pub streams: usize,
    pub rank: usize,
}

/// Hashed n-gram embeddings joining one layer's residual streams (Qwen4's
/// per-layer embedding).
///
/// For each token, bigram and trigram ids of its history (positions before
/// a sequence start or past an end-of-sequence token read `eos_token`) mix
/// as `xor_i(token_{t-i} · multipliers[i])`; every n-gram order has
/// `heads_per_ngram` heads, each reading row `mix mod head_sizes[h] +
/// offset_h` of a `rows × row_width` table. The token's rows, joined,
/// project to a value and one key per stream; each stream gates the value by
/// `σ(signed_sqrt(key·RMS(stream) / √hidden))`, and the gated rows plus a
/// `SiLU` depthwise convolution (`convolution_kernel_size` taps,
/// `ngram_size` apart) of their RMS norm join the streams before the layer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NgramEmbeddingSpec {
    /// Decoder layer whose streams receive the embedding.
    pub layer: usize,
    /// Longest n-gram; orders 2..=`ngram_size`.
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    /// Odd hash multiplier of each history position, newest first.
    pub multipliers: Vec<u64>,
    /// Rows of each head, in order, packed after one another in the table.
    pub head_sizes: Vec<u64>,
    /// Table rows, padded past the heads' total.
    pub rows: u64,
    pub row_width: usize,
    pub convolution_kernel_size: usize,
    pub eos_token: u32,
}

impl NgramEmbeddingSpec {
    /// Heads over all n-gram orders.
    #[must_use]
    pub const fn heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    /// Width of one token's joined rows.
    #[must_use]
    pub const fn embedding_width(&self) -> usize {
        self.heads() * self.row_width
    }

    /// Previous tokens the hash reads.
    #[must_use]
    pub const fn history(&self) -> usize {
        self.ngram_size - 1
    }
}
