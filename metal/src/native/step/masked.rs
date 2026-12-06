//! Rows sampling under a token mask on the device. `min_tokens` masks every
//! decode step of a request with the same allowlist (all but its stop
//! tokens), so each session keeps the mask's device bias and reuses it while
//! the mask stays the same; a grammar's changing masks rebuild it.

use std::hash::{Hash, Hasher};

use runtime::backend::{DeviceSampling, SamplingLogits};

use crate::{
    engine::{Array, Stream, TokenAllowlist},
    native::{error::Result, session::SessionState},
};

/// A token mask's device bias, kept by the mask's contents.
#[derive(Debug)]
pub(in crate::native) struct MaskBias {
    key: u64,
    bias: Array,
}

/// `logits` with the row's token mask applied; unchanged without a mask.
pub(in crate::native) fn masked_logits(
    state: &mut SessionState,
    logits: Array,
    sampling: &SamplingLogits,
    stream: &Stream,
) -> Result<Array> {
    let SamplingLogits::Masked { mask, .. } = sampling else {
        return Ok(logits);
    };
    let vocab = logits
        .shape()?
        .last()
        .copied()
        .and_then(|last| usize::try_from(last).ok())
        .unwrap_or(0);
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    (vocab, mask.vocab(), mask.words()).hash(&mut hasher);
    let key = hasher.finish();
    if state.mask_bias.as_ref().is_none_or(|kept| kept.key != key) {
        let allowed = TokenAllowlist { words: mask.words(), vocab: mask.vocab() };
        state.mask_bias = Some(MaskBias {
            key,
            bias: Array::token_mask_bias(allowed, vocab)?,
        });
    }
    let Some(kept) = state.mask_bias.as_ref() else {
        return Ok(logits);
    };
    Ok(logits.add(&kept.bias, stream)?)
}

/// The device policy sampling already-masked logits as the row's mask asks;
/// other policies unchanged.
pub(in crate::native) fn unmasked(sampling: &SamplingLogits) -> SamplingLogits {
    match sampling {
        SamplingLogits::Masked { sampling: DeviceSampling::Greedy, .. } => SamplingLogits::None,
        SamplingLogits::Masked {
            mask,
            sampling: DeviceSampling::Random { temperature, top_p, top_k, draw },
        } => SamplingLogits::Sample {
            vocab_size: mask.vocab(),
            temperature: *temperature,
            top_p: *top_p,
            // Nucleus sampling without a top-k bound ranks every token.
            top_k: if *top_k == 0 && *top_p < 1.0 {
                mask.vocab()
            } else {
                (*top_k).min(mask.vocab())
            },
            draw: *draw,
        },
        other => other.clone(),
    }
}
