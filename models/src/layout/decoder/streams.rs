//! Qwen4's residual streams, hashed n-gram embeddings and key indexer, as
//! its `config.json` declares them.

use serde_json::Value;

use super::parse::{invalid, optional_usize, require_usize};
use crate::{
    error::Result,
    semantic::{HyperConnectionsSpec, KeyIndexerSpec, NgramEmbeddingSpec},
};

/// `hc_count` residual streams mixed through an `hc_lowrank` bottleneck.
pub(super) fn hyper_connections(value: &Value) -> Result<Option<HyperConnectionsSpec>> {
    let Some(streams) = optional_usize(value, &["hc_count"])?.filter(|&count| count > 1) else {
        return Ok(None);
    };
    Ok(Some(HyperConnectionsSpec {
        streams,
        rank: require_usize(value, &["hc_lowrank"])?,
    }))
}

/// The indexer of `indexer_*` keys choosing each query's keys.
pub(super) fn key_indexer(value: &Value) -> Result<Option<KeyIndexerSpec>> {
    let Some(heads) = optional_usize(value, &["indexer_n_heads"])? else {
        return Ok(None);
    };
    if require_usize(value, &["indexer_kv_heads"])? != 1 {
        return Err(invalid("the key indexer pools one key head"));
    }
    let indexer = KeyIndexerSpec {
        heads,
        head_dim: require_usize(value, &["indexer_head_dim"])?,
        budget: require_usize(value, &["indexer_budget"])?,
        group: require_usize(value, &["indexer_compress_ratio"])?,
    };
    if indexer.group == 0 || !indexer.budget.is_multiple_of(indexer.group) {
        return Err(invalid("the indexer budget must be whole groups"));
    }
    Ok(Some(indexer))
}

/// The hashed n-gram embedding of `ple_layer_ids` (one-based), with the
/// head sizes and hash multipliers transformers derives from its seed.
pub(super) fn ngram_embedding(value: &Value) -> Result<Option<NgramEmbeddingSpec>> {
    let Some(layers) = value.get("ple_layer_ids").and_then(Value::as_array) else {
        return Ok(None);
    };
    let layer = match layers.as_slice() {
        [] => return Ok(None),
        [layer] => layer.as_u64().ok_or_else(|| invalid("ple_layer_ids must be integers"))?,
        _ => return Err(invalid("one n-gram embedding layer is supported")),
    };
    let layer = usize::try_from(layer)?
        .checked_sub(1)
        .ok_or_else(|| invalid("ple_layer_ids count from one"))?;
    let ngram_size = require_usize(value, &["ngram_size"])?;
    let heads_per_ngram = require_usize(value, &["heads_per_ngram"])?;
    let heads = ngram_size
        .checked_sub(1)
        .filter(|&orders| orders > 0)
        .ok_or_else(|| invalid("ngram_size must be at least two"))?
        * heads_per_ngram;
    let width = require_usize(value, &["ple_embed_dim"])?;
    if heads == 0 || width % heads != 0 {
        return Err(invalid("ple_embed_dim must split evenly over the n-gram heads"));
    }
    let base = u64::try_from(require_usize(value, &["ngram_vocab_size_base"])?)?;
    let head_sizes = primes_after(base.saturating_sub(1), heads);
    let total: u64 = head_sizes.iter().sum();
    let divisor = u64::try_from(
        optional_usize(value, &["make_ngram_vocab_size_divisible_by"])?
            .unwrap_or(1)
            .max(1),
    )?;
    let vocab = u64::try_from(require_usize(value, &["vocab_size"])?)?;
    let seed = u64::try_from(optional_usize(value, &["seed"])?.unwrap_or(SEED))?;
    Ok(Some(NgramEmbeddingSpec {
        layer,
        ngram_size,
        heads_per_ngram,
        multipliers: multipliers(vocab, u64::try_from(ngram_size)?, seed),
        head_sizes,
        rows: total.div_ceil(divisor) * divisor,
        row_width: width / heads,
        convolution_kernel_size: require_usize(value, &["ple_conv_kernel_size"])?,
        eos_token: u32::try_from(eos_token(value)?)?,
    }))
}

/// transformers' default `seed` for the n-gram hash.
const SEED: usize = 1234;
const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

fn eos_token(value: &Value) -> Result<usize> {
    match value.get("eos_token_id") {
        Some(Value::Array(ids)) => ids
            .first()
            .and_then(Value::as_u64)
            .ok_or_else(|| invalid("eos_token_id must hold an integer"))
            .and_then(|id| Ok(usize::try_from(id)?)),
        _ => require_usize(value, &["eos_token_id"]),
    }
}

const fn splitmix64(value: u64) -> u64 {
    let value = value.wrapping_add(GAMMA);
    let value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

/// Odd multipliers small enough that a token times one fits an `i64`
/// (transformers' `_build_layer_multipliers`). Later n-gram layers would
/// offset `seed` by a prime per layer; the first one, the only one supported,
/// uses it as is.
fn multipliers(vocab: u64, ngram_size: u64, seed: u64) -> Vec<u64> {
    let bound = (u64::MAX >> 1) / vocab.max(1);
    let half = (bound / 2).max(1);
    (1..=ngram_size)
        .map(|index| 2 * (splitmix64(seed.wrapping_add(GAMMA.wrapping_mul(index))) % half) + 1)
        .collect()
}

/// The `count` primes after `start`.
fn primes_after(start: u64, count: usize) -> Vec<u64> {
    let mut primes = Vec::with_capacity(count);
    let mut candidate = start;
    while primes.len() < count {
        candidate += 1;
        if is_prime(candidate) {
            primes.push(candidate);
        }
    }
    primes
}

const fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value.is_multiple_of(2) {
        return value == 2;
    }
    let mut divisor = 3;
    while divisor * divisor <= value {
        if value.is_multiple_of(divisor) {
            return false;
        }
        divisor += 2;
    }
    true
}
