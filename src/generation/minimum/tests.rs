use runtime::backend::{
    CandidateLogitsTrace, DeviceSampling, LogitsTrace, SamplingLogits, TokenMask,
};

use super::{MinimumTokens, WORD_BITS, suppress_candidates, suppress_logits};
use crate::Result;

const VOCAB: usize = 40;
const STOP: u32 = 5;

fn allows(policy: &SamplingLogits, token: u32) -> bool {
    matches!(policy, SamplingLogits::Masked { mask, .. }
        if mask.words()[token as usize / WORD_BITS] & (1 << (token as usize % WORD_BITS)) != 0)
}

#[test]
fn masks_the_stop_tokens_until_the_minimum() {
    let minimum = MinimumTokens::new(3, &[STOP, 99], VOCAB);
    for generated in 0..3 {
        let policy = minimum.sampling(SamplingLogits::None, generated);
        assert!(!allows(&policy, STOP));
        assert!(allows(&policy, 4) && allows(&policy, 39));
        assert!(matches!(
            policy,
            SamplingLogits::Masked { sampling: DeviceSampling::Greedy, .. }
        ));
        assert_eq!(minimum.suppressed(generated), [STOP]);
    }
    assert_eq!(minimum.sampling(SamplingLogits::None, 3), SamplingLogits::None);
    assert!(minimum.suppressed(3).is_empty());
}

#[test]
fn keeps_device_sampling_parameters() {
    let minimum = MinimumTokens::new(8, &[STOP], VOCAB);
    let sample = SamplingLogits::Sample {
        vocab_size: VOCAB,
        temperature: 0.7,
        top_p: 0.9,
        top_k: 20,
        draw: 0.25,
    };
    let masked = minimum.sampling(sample, 0);
    let random = DeviceSampling::Random {
        top_k: 20,
        top_p: 0.9,
        temperature: 0.7,
        draw: 0.25,
    };
    // Sampling stays on the device under a mask.
    assert!(matches!(masked, SamplingLogits::Masked { sampling, .. } if sampling == random));
    // Host policies are masked where the host samples; TopK widens to keep k
    // non-stop candidates.
    assert_eq!(minimum.sampling(SamplingLogits::Full, 0), SamplingLogits::Full);
    assert_eq!(
        minimum.sampling(SamplingLogits::TopK { k: 4, vocab_size: VOCAB }, 0),
        SamplingLogits::TopK { k: 5, vocab_size: VOCAB }
    );
}

#[test]
fn narrows_a_constraint_mask_unless_only_stops_remain() -> Result<()> {
    let minimum = MinimumTokens::new(8, &[STOP], VOCAB);
    let constrained = |tokens: &[u32]| -> Result<SamplingLogits> {
        let mut words = vec![0; VOCAB.div_ceil(WORD_BITS)];
        for &token in tokens {
            words[token as usize / WORD_BITS] |= 1 << (token as usize % WORD_BITS);
        }
        Ok(SamplingLogits::Masked {
            mask: TokenMask::new(words, VOCAB)?,
            sampling: DeviceSampling::Greedy,
        })
    };
    let narrowed = minimum.sampling(constrained(&[2, STOP])?, 0);
    assert!(allows(&narrowed, 2) && !allows(&narrowed, STOP) && !allows(&narrowed, 3));
    let only_stop = constrained(&[STOP])?;
    assert_eq!(minimum.sampling(only_stop.clone(), 0), only_stop);
    Ok(())
}

#[test]
fn without_a_minimum_changes_nothing() {
    let minimum = MinimumTokens::new(0, &[STOP], VOCAB);
    assert_eq!(minimum.sampling(SamplingLogits::None, 0), SamplingLogits::None);
    assert!(minimum.suppressed(0).is_empty());
}

#[test]
fn suppresses_host_logits_and_candidates() {
    let logits = LogitsTrace {
        shape: vec![2, 8],
        values: (0_u8..16).map(f32::from).collect(),
    };
    let masked = suppress_logits(&logits, &[STOP]).map(|masked| masked.values);
    let mut expected: Vec<f32> = (0_u8..16).map(f32::from).collect();
    expected[5] = f32::NEG_INFINITY;
    expected[13] = f32::NEG_INFINITY;
    assert_eq!(masked, Some(expected));
    assert!(suppress_logits(&logits, &[]).is_none());

    let candidates = CandidateLogitsTrace {
        token_ids: vec![STOP, 7],
        scores: vec![3.0, 1.0],
    };
    let kept = suppress_candidates(&candidates, &[STOP]).map(|kept| kept.token_ids);
    assert_eq!(kept, Some(vec![7]));
    let only_stop = CandidateLogitsTrace { token_ids: vec![STOP], scores: vec![3.0] };
    assert!(suppress_candidates(&only_stop, &[STOP]).is_none());
}
