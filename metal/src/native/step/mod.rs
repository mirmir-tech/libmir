mod device;
mod masked;

pub(super) use device::{device_token, shared_device_sampling, supports_device_token};
pub(super) use masked::{MaskBias, masked_logits, unmasked};
use runtime::backend::SamplingLogits;

use super::{
    error::{Error, Result},
    model::NativeOutput,
    prefill::diagnostics::{Stage, measure},
    session::{PendingDecode, SessionState},
};
use crate::engine::{Array, DecoderModel, Stream};

pub(super) struct DeferredToken {
    next_logits: Array,
    token_id: u32,
}

impl DeferredToken {
    pub(super) fn complete(self, state: &mut SessionState) -> NativeOutput {
        state.pending = Some(PendingDecode {
            token_id: self.token_id,
            logits: self.next_logits,
        });
        NativeOutput::Greedy(self.token_id)
    }
}

pub(super) fn forward_token(
    model: &DecoderModel,
    stream: &Stream,
    state: &mut SessionState,
    token: u32,
    position: usize,
    greedy: bool,
) -> Result<Array> {
    // A speculating session keeps every row's hidden state for the module.
    if state.speculation.is_some() {
        let hidden =
            super::speculation::step::forward_rows(model, stream, state, &[token], position)?;
        return Ok(model.project_hidden(&hidden, stream)?);
    }
    let token_ids = Array::from_u32(&[token], &[1, 1])?;
    forward_ids(model, stream, state, &token_ids, position, greedy)
}

pub(super) fn forward_prefill_state(
    model: &DecoderModel,
    stream: &Stream,
    state: &mut SessionState,
    tokens: &[u32],
    position: usize,
) -> Result<Array> {
    if super::speculation::attach(model, stream, &mut state.speculation)? {
        return measure(Stage::Forward, || {
            super::speculation::step::forward_rows(model, stream, state, tokens, position)
        });
    }
    let length = i32::try_from(tokens.len())?;
    let token_ids = Array::from_u32(tokens, &[1, length])?;
    let position = i32::try_from(position)?;
    measure(Stage::Forward, || {
        Ok(model.forward_prefill_state(&token_ids, &mut state.cache, position, stream)?)
    })
}

pub(super) fn forward_packed_prefill_state(
    model: &DecoderModel,
    stream: &Stream,
    states: &mut [&mut SessionState],
    positions: &[usize],
    tokens: &[u32],
    sequence: usize,
) -> Result<Array> {
    let batch = states.len();
    let token_ids = Array::from_u32(tokens, &[i32::try_from(batch)?, i32::try_from(sequence)?])?;
    let positions = positions
        .iter()
        .copied()
        .map(i32::try_from)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let mut caches = states.iter_mut().map(|state| &mut state.cache).collect::<Vec<_>>();
    measure(Stage::Forward, || {
        Ok(model.forward_packed_prefill_state(&token_ids, &mut caches, &positions, stream)?)
    })
}

fn forward_ids(
    model: &DecoderModel,
    stream: &Stream,
    state: &mut SessionState,
    token_ids: &Array,
    position: usize,
    greedy: bool,
) -> Result<Array> {
    let position = i32::try_from(position)?;
    if greedy {
        Ok(model.forward_greedy_decode(token_ids, &mut state.cache, position, stream)?)
    } else {
        Ok(model.forward_decode(token_ids, &mut state.cache, position, stream)?)
    }
}

pub(super) fn output(
    model: &DecoderModel,
    stream: &Stream,
    state: &mut SessionState,
    logits: Array,
    sampling: &SamplingLogits,
) -> Result<NativeOutput> {
    // Speculating sessions feed each token themselves.
    if !supports_device_token(sampling) || state.speculation.is_some() {
        return Ok(NativeOutput::Logits(logits));
    }
    let logits = masked_logits(state, logits, sampling, stream)?;
    let sampling = &unmasked(sampling);
    if !state.cache.can_write_token(state.position) {
        let sampled = device_token(&logits, sampling, stream)?.ok_or_else(|| {
            Error::InvalidDecodeBatch("row does not use device token sampling".into())
        })?;
        let token_id = sampled.item_u32(stream)?;
        return Ok(NativeOutput::Greedy(token_id));
    }
    let deferred = deferred_token(model, stream, state, &logits, sampling)?;
    Ok(deferred.complete(state))
}

fn deferred_token(
    model: &DecoderModel,
    stream: &Stream,
    state: &mut SessionState,
    logits: &Array,
    sampling: &SamplingLogits,
) -> Result<DeferredToken> {
    let sampled = device_token(logits, sampling, stream)?.ok_or_else(|| {
        Error::InvalidDecodeBatch("batch row does not use device token sampling".into())
    })?;
    sampled.async_eval(stream)?;
    let next_logits = forward_ids(
        model,
        stream,
        state,
        &sampled,
        state.model_position()?,
        *sampling == SamplingLogits::None,
    )?;
    let mut roots = vec![&next_logits];
    state.cache.extend_graph_roots(&mut roots);
    stream.eval_many_with_paged_arenas(&roots)?;
    let token_id = sampled.item_u32(stream)?;
    Ok(DeferredToken { next_logits, token_id })
}

pub(super) fn decode_pending(
    model: &DecoderModel,
    stream: &Stream,
    state: &mut SessionState,
    token: u32,
    sampling: &SamplingLogits,
) -> Result<NativeOutput> {
    let logits = take_pending(state, token)?;
    output(model, stream, state, logits, sampling)
}

pub(super) fn take_pending(state: &mut SessionState, token: u32) -> Result<Array> {
    let pending = state.pending.as_ref().ok_or(Error::NoPendingDecode)?;
    if pending.token_id != token {
        return Err(Error::PendingToken {
            expected: pending.token_id,
            actual: token,
        });
    }
    let pending = state.pending.take().ok_or(Error::NoPendingDecode)?;
    state.position += 1;
    Ok(pending.logits)
}

#[cfg(test)]
mod tests;
