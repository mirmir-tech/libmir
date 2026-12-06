//! Rows sampling under a token mask on the device. `min_tokens` masks every
//! decode step of a request with the same allowlist (all but its stop
//! tokens), so each session keeps the mask's device bias and reuses it while
//! the mask stays the same; a grammar's changing masks rebuild it.

use runtime::backend::{DeviceSampling, SamplingLogits, TokenMask};

use crate::{
    engine::{Array, Stream, TokenAllowlist},
    native::{error::Result, session::SessionState},
};

/// A token mask's device bias, kept by the mask's exact contents and logit
/// width.
#[derive(Debug)]
pub(in crate::native) struct MaskBias {
    vocab: usize,
    mask: TokenMask,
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
        state.mask_bias = None;
        return Ok(logits);
    };
    let vocab = logits
        .shape()?
        .last()
        .copied()
        .and_then(|last| usize::try_from(last).ok())
        .unwrap_or(0);
    let bias = match state.mask_bias.as_ref() {
        Some(kept) if kept.vocab == vocab && kept.mask == *mask => &kept.bias,
        _ => {
            let allowed = TokenAllowlist { words: mask.words(), vocab: mask.vocab() };
            let created = Box::new(MaskBias {
                vocab,
                mask: mask.clone(),
                bias: Array::token_mask_bias(allowed, vocab)?,
            });
            &state.mask_bias.insert(created).bias
        },
    };
    Ok(logits.add(bias, stream)?)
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
