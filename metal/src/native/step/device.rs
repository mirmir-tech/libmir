//! Sampling a row's token on the device, alone or with rows sharing its
//! parameters.

use runtime::backend::SamplingLogits;

use super::super::error::{Error, Result};
use crate::engine::{Array, DeviceSampling, Stream, sample};

pub(in crate::native) fn supports_device_token(sampling: &SamplingLogits) -> bool {
    match *sampling {
        SamplingLogits::None
        | SamplingLogits::SampleTopK { .. }
        | SamplingLogits::Masked { .. } => true,
        SamplingLogits::Sample { top_k, top_p, .. } => top_k > 0 || top_p >= 1.0,
        SamplingLogits::Full | SamplingLogits::TopK { .. } => false,
    }
}

/// One sampler for every row when all rows share their parameters.
pub(in crate::native) fn shared_device_sampling<'a>(
    samplings: impl Iterator<Item = &'a SamplingLogits>,
) -> Option<(DeviceSampling, Vec<f32>)> {
    let mut shared: Option<DeviceSampling> = None;
    let mut draws = Vec::new();
    for sampling in samplings {
        let parameters = device_parameters(sampling).ok()??;
        let key =
            |p: DeviceSampling| (p.vocab_size, p.top_k, p.top_p.to_bits(), p.temperature.to_bits());
        if shared.is_some_and(|first| key(first) != key(parameters)) {
            return None;
        }
        shared.get_or_insert(parameters);
        draws.push(parameters.draw);
    }
    shared.map(|parameters| (parameters, draws))
}

pub(in crate::native) fn device_token(
    logits: &Array,
    sampling: &SamplingLogits,
    stream: &Stream,
) -> Result<Option<Array>> {
    if *sampling == SamplingLogits::None {
        return Ok(Some(logits.argmax(stream)?));
    }
    Ok(device_parameters(sampling)?
        .map(|parameters| sample(logits, parameters, stream))
        .transpose()?)
}

/// `None` for rows that need host logits; greedy rows are handled by callers.
fn device_parameters(sampling: &SamplingLogits) -> Result<Option<DeviceSampling>> {
    let parameters = match *sampling {
        SamplingLogits::Masked { .. } => {
            return Err(Error::InvalidPrefillBatch(
                "schema masking requires full device logits".into(),
            ));
        },
        SamplingLogits::SampleTopK { k, vocab_size, temperature, draw } => DeviceSampling {
            vocab_size,
            top_k: k,
            top_p: 1.0,
            temperature,
            draw,
        },
        SamplingLogits::Sample {
            vocab_size,
            temperature,
            top_p,
            top_k,
            draw,
        } => DeviceSampling {
            vocab_size,
            top_k,
            top_p,
            temperature,
            draw,
        },
        SamplingLogits::None | SamplingLogits::Full | SamplingLogits::TopK { .. } => {
            return Ok(None);
        },
    };
    Ok(Some(parameters))
}
