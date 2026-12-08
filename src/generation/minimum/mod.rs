//! `min_tokens`: the stop tokens stay unsampled until the request has
//! generated that many tokens, as OpenAI-compatible servers treat it, so a
//! forced length continues the answer instead of running on past its end.

use runtime::backend::{
    CandidateLogitsTrace, DeviceSampling, LogitsTrace, SamplingLogits, TokenMask,
};

pub(super) const WORD_BITS: usize = u32::BITS as usize;

/// The stop tokens a request suppresses until it has generated its minimum.
pub(super) struct MinimumTokens {
    minimum: usize,
    stop: Vec<u32>,
    /// Every token but the stop tokens; `None` without a minimum.
    allowed: Option<TokenMask>,
}

impl MinimumTokens {
    pub(super) fn new(minimum: usize, stop: &[u32], vocab: usize) -> Self {
        let mut stop: Vec<u32> =
            stop.iter().copied().filter(|&token| (token as usize) < vocab).collect();
        stop.sort_unstable();
        stop.dedup();
        if minimum == 0 || stop.is_empty() || vocab == 0 {
            return Self {
                minimum: 0,
                stop: Vec::new(),
                allowed: None,
            };
        }
        let mut words = vec![u32::MAX; vocab.div_ceil(WORD_BITS)];
        clear(&mut words, &stop);
        let Ok(mask) = TokenMask::new(words, vocab) else {
            return Self {
                minimum: 0,
                stop: Vec::new(),
                allowed: None,
            };
        };
        Self { minimum, stop, allowed: Some(mask) }
    }

    /// The stop tokens the token after `generated` ones may not be.
    pub(super) fn suppressed(&self, generated: usize) -> &[u32] {
        if generated < self.minimum {
            &self.stop
        } else {
            &[]
        }
    }

    /// `policy` for the token after `generated` ones. Device policies sample
    /// under a mask without the stop tokens; host policies keep theirs, and
    /// [`suppress_logits`] and [`suppress_candidates`] apply it on the host.
    /// A constraint that allows only stop tokens keeps its mask.
    pub(super) fn sampling(&self, policy: SamplingLogits, generated: usize) -> SamplingLogits {
        let Some(allowed) = self.allowed.as_ref().filter(|_| generated < self.minimum) else {
            return policy;
        };
        let sampling = match policy {
            SamplingLogits::None => DeviceSampling::Greedy,
            SamplingLogits::SampleTopK { k, temperature, draw, .. } => {
                DeviceSampling::Random { top_k: k, top_p: 1.0, temperature, draw }
            },
            SamplingLogits::Sample { top_k, top_p, temperature, draw, .. } => {
                DeviceSampling::Random { top_k, top_p, temperature, draw }
            },
            SamplingLogits::Masked { mask, sampling } => {
                let mut words = mask.words().to_vec();
                clear(&mut words, &self.stop);
                let mask = TokenMask::new(words, mask.vocab()).unwrap_or(mask);
                return SamplingLogits::Masked { mask, sampling };
            },
            SamplingLogits::TopK { k, vocab_size } => {
                return SamplingLogits::TopK {
                    k: k.saturating_add(self.stop.len()).min(vocab_size),
                    vocab_size,
                };
            },
            SamplingLogits::Full => return policy,
        };
        SamplingLogits::Masked { mask: allowed.clone(), sampling }
    }
}

fn clear(words: &mut [u32], tokens: &[u32]) {
    for &token in tokens {
        let token = token as usize;
        if let Some(word) = words.get_mut(token / WORD_BITS) {
            *word &= !(1 << (token % WORD_BITS));
        }
    }
}

/// `logits` without the `suppressed` tokens, when any is among them.
pub(super) fn suppress_logits(logits: &LogitsTrace, suppressed: &[u32]) -> Option<LogitsTrace> {
    let vocab = usize::try_from(*logits.shape.last()?).ok().filter(|&vocab| vocab > 0)?;
    if !suppressed.iter().any(|&token| (token as usize) < vocab) {
        return None;
    }
    let mut masked = logits.clone();
    for row in masked.values.chunks_mut(vocab) {
        let has_remaining = row.iter().enumerate().any(|(index, value)| {
            value.is_finite()
                && u32::try_from(index).is_ok_and(|token| !suppressed.contains(&token))
        });
        if !has_remaining {
            continue;
        }
        for &token in suppressed {
            if let Some(value) = row.get_mut(token as usize) {
                *value = f32::NEG_INFINITY;
            }
        }
    }
    Some(masked)
}

/// `candidates` without the `suppressed` tokens, unless none would remain:
/// the backend's top-k then holds only stop tokens, and one of them is chosen.
pub(super) fn suppress_candidates(
    candidates: &CandidateLogitsTrace,
    suppressed: &[u32],
) -> Option<CandidateLogitsTrace> {
    if suppressed.is_empty() {
        return None;
    }
    let kept: Vec<(u32, f32)> = candidates
        .token_ids
        .iter()
        .zip(&candidates.scores)
        .filter(|(token, _)| !suppressed.contains(token))
        .map(|(&token, &score)| (token, score))
        .collect();
    if kept.is_empty() || kept.len() == candidates.len() {
        return None;
    }
    let (token_ids, scores) = kept.into_iter().unzip();
    Some(CandidateLogitsTrace { token_ids, scores })
}

#[cfg(test)]
mod tests;
