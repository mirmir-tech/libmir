#[cfg(test)]
pub(in crate::engine) mod experiment;
#[cfg(test)]
mod tests;

use std::iter::once;

use mirtal::{Array, DType, Dispatch, MetalKernel, OutputSpec, Shape, Stream, TemplateArg};

use super::{Kernels, template};
use crate::engine::{Error, Result};

const GATE_THREADS: usize = 256;
const DECODE_THREADS: usize = 256;
const KEY_DIM_ALIGNMENT: usize = 32;
const RECURRENCE_WARP_SIZE: usize = 32;
const RECURRENCE_WARPS: usize = 4;
const INPUT_RANK: usize = 4;

mirtal::metal_kernel! {
    fn gated_delta_gates {
        name: "mirmir_gated_delta_gates",
        templates: [HV: int = 16],
        inputs: [alpha: float, beta: float, a_log: float, dt_bias: float],
        outputs: [decay: f32, update: f32],
        source: file "kernels/gated_delta_gates.metal",
        header: inline "",
        row_contiguous: true,
        atomic_outputs: false,
    }
}

mirtal::metal_kernel! {
    fn kimi_delta_gates {
        name: "mirmir_kimi_delta_gates",
        templates: [CHANNELS: int = 4096, DK: int = 128],
        inputs: [alpha: float, a_log: float, dt_bias: float],
        outputs: [decay: f32],
        source: file "kernels/kimi_delta_gates.metal",
        header: inline "",
        row_contiguous: true,
        atomic_outputs: false,
    }
}

pub(super) fn new_kimi_delta_gates_kernel() -> Result<MetalKernel<3, 1>> {
    Ok(kimi_delta_gates()?)
}

pub(super) fn new_gated_delta_gates_kernel() -> Result<MetalKernel<4, 2>> {
    Ok(gated_delta_gates()?)
}

pub(in crate::engine) fn new_gated_delta_decode_kernel() -> Result<MetalKernel<8, 2>> {
    Ok(super::gated_delta_decode()?)
}

/// The recurrent states a recurrence returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecurrenceStates {
    /// The state after the last step, shaped like the input state.
    Final,
    /// The state after every step, `[steps, ..state]`.
    Trail,
}

impl RecurrenceStates {
    fn shape(self, state: Shape, steps: usize) -> Result<Shape> {
        Ok(match self {
            Self::Final => state,
            Self::Trail => Shape::new(once(steps).chain(state.dimensions().iter().copied()))?,
        })
    }
}

impl Kernels {
    pub(crate) fn gated_delta_gates(
        &self,
        stream: &Stream,
        inputs: [&Array; 4],
    ) -> Result<[Array; 2]> {
        let [alpha, beta, a_log, dt_bias] = inputs;
        let shape = alpha.shape()?;
        let dimensions = shape.dimensions().to_vec();
        if dimensions.len() != 3
            || beta.shape()? != shape
            || a_log.shape()? != dt_bias.shape()?
            || a_log.shape()?.dimensions() != [dimensions[2]]
        {
            return Err(Error::InvalidModel("Gated Delta gate shapes are incompatible".into()));
        }
        Ok(self.gated_delta_gates.dispatch(
            stream,
            inputs,
            &[
                OutputSpec::new(shape.clone(), DType::Float32),
                OutputSpec::new(shape, DType::Float32),
            ],
            &Dispatch::new([alpha.len(), 1, 1], [GATE_THREADS, 1, 1])
                .templates([template("HV", dimensions[2])?]),
        )?)
    }

    /// Kimi Delta Attention's decay `exp(-exp(A_log[h]) · softplus(alpha +
    /// dt_bias))` per key channel: alpha `[.., H, Dk]`, `A_log` one per head,
    /// `dt_bias` one per channel.
    pub(crate) fn kimi_delta_gates(&self, stream: &Stream, inputs: [&Array; 3]) -> Result<Array> {
        let [alpha, a_log, dt_bias] = inputs;
        let shape = alpha.shape()?;
        let (heads, key) = match shape.dimensions() {
            [.., heads, key] if *heads > 0 && *key > 0 => (*heads, *key),
            _ => return Err(Error::InvalidModel("Kimi Delta gate input has no heads".into())),
        };
        let channels = heads.checked_mul(key).ok_or(Error::ShapeOverflow)?;
        if a_log.len() != heads || dt_bias.len() != channels {
            return Err(Error::InvalidModel("Kimi Delta gate shapes are incompatible".into()));
        }
        let [decay] = self.kimi_delta_gates.dispatch(
            stream,
            inputs,
            &[OutputSpec::new(shape, DType::Float32)],
            &Dispatch::new([alpha.len(), 1, 1], [GATE_THREADS, 1, 1])
                .templates([template("CHANNELS", channels)?, template("DK", key)?]),
        )?;
        Ok(decay)
    }

    pub(crate) fn gated_delta_recurrence(
        &self,
        stream: &Stream,
        inputs: [&Array; 6],
        states: RecurrenceStates,
    ) -> Result<[Array; 2]> {
        let [query, key, value, .., state] = inputs;
        let (key_shape, value_shape) = (key.shape()?, value.shape()?);
        let (key_dims, value_dims) =
            (key_shape.dimensions().to_vec(), value_shape.dimensions().to_vec());
        let channel_decay = validate_recurrence(inputs, &key_dims, &value_dims)?;
        let count = value_dims[0].checked_mul(value_dims[2]).ok_or(Error::ShapeOverflow)?;
        Ok(self.gated_delta_recurrence.dispatch(
            stream,
            inputs,
            &[
                OutputSpec::new(value_shape, query.dtype()?),
                OutputSpec::new(states.shape(state.shape()?, value_dims[1])?, state.dtype()?),
            ],
            &Dispatch::new(
                [RECURRENCE_WARP_SIZE, value_dims[3], count],
                [RECURRENCE_WARP_SIZE, RECURRENCE_WARPS, 1],
            )
            .templates([
                TemplateArg::dtype("InT", query.dtype()?),
                TemplateArg::dtype("StT", state.dtype()?),
                template("DK", key_dims[3])?,
                template("DV", value_dims[3])?,
                template("HK", key_dims[2])?,
                template("HV", value_dims[2])?,
                template("STEPS", value_dims[1])?,
                TemplateArg::bool("TRAIL", states == RecurrenceStates::Trail),
                template("STATES", count)?,
                TemplateArg::bool("CHANNEL_DECAY", channel_decay),
            ]),
        )?)
    }

    pub(crate) fn gated_delta_decode(
        &self,
        stream: &Stream,
        inputs: [&Array; 8],
        normalize: bool,
    ) -> Result<[Array; 2]> {
        let [query, _, value, .., state] = inputs;
        let (query_shape, value_shape) = (query.shape()?, value.shape()?);
        let (query_dims, value_dims) =
            (query_shape.dimensions().to_vec(), value_shape.dimensions().to_vec());
        validate_decode(inputs, &query_dims, &value_dims)?;
        let count = value_dims[0].checked_mul(value_dims[2]).ok_or(Error::ShapeOverflow)?;
        Ok(self.gated_delta_decode.dispatch(
            stream,
            inputs,
            &[
                OutputSpec::new(value_shape, query.dtype()?),
                OutputSpec::new(state.shape()?, DType::Float32),
            ],
            &Dispatch::new([DECODE_THREADS, 1, count], [DECODE_THREADS, 1, 1]).templates([
                TemplateArg::dtype("InT", query.dtype()?),
                TemplateArg::dtype("StT", DType::Float32),
                template("DK", query_dims[3])?,
                template("DV", value_dims[3])?,
                template("HK", query_dims[2])?,
                template("HV", value_dims[2])?,
                TemplateArg::bool("NORMALIZE", normalize),
            ]),
        )?)
    }
}

/// Validates a recurrence's shapes and returns whether its decay is per key
/// channel (`[B, T, HV, DK]`) rather than per head (`[B, T, HV]`).
fn validate_recurrence(inputs: [&Array; 6], key: &[usize], value: &[usize]) -> Result<bool> {
    let [query, keys, _, decay, update, state] = inputs;
    let ranks = key.len() == INPUT_RANK && value.len() == INPUT_RANK;
    let expected_state = ranks.then(|| [value[0], value[2], value[3], key[3]]);
    let (state_shape, decay_shape, update_shape) =
        (state.shape()?, decay.shape()?, update.shape()?);
    let heads = ranks.then(|| [value[0], value[1], value[2]]);
    let channels = ranks.then(|| [value[0], value[1], value[2], key[3]]);
    let channel_decay = channels.is_some_and(|shape| decay_shape.dimensions() == shape);
    if query.shape()? != keys.shape()?
        || !ranks
        || key[0..2] != value[0..2]
        || key[2] == 0
        || value[2] == 0
        || !value[2].is_multiple_of(key[2])
        || key[3] == 0
        || !key[3].is_multiple_of(KEY_DIM_ALIGNMENT)
        || heads.is_none_or(|shape| update_shape.dimensions() != shape)
        || !(channel_decay || heads.is_some_and(|shape| decay_shape.dimensions() == shape))
        || expected_state.as_ref().is_none_or(|shape| state_shape.dimensions() != shape)
    {
        return Err(Error::InvalidModel("Gated Delta recurrence shapes are incompatible".into()));
    }
    Ok(channel_decay)
}

fn validate_decode(inputs: [&Array; 8], query: &[usize], value: &[usize]) -> Result<()> {
    let [queries, keys, _, alpha, beta, a_log, dt_bias, state] = inputs;
    let ranks = query.len() == INPUT_RANK && value.len() == INPUT_RANK;
    let expected_state = ranks.then(|| [value[0], value[2], value[3], query[3]]);
    let state_shape = state.shape()?;
    if queries.shape()? != keys.shape()?
        || !ranks
        || query[1] != 1
        || value[1] != 1
        || query[2] == 0
        || value[2] == 0
        || !value[2].is_multiple_of(query[2])
        || query[3] == 0
        || !query[3].is_multiple_of(KEY_DIM_ALIGNMENT)
        || alpha.shape()? != beta.shape()?
        || alpha.shape()?.dimensions() != [value[0], 1, value[2]]
        || a_log.shape()? != dt_bias.shape()?
        || a_log.shape()?.dimensions() != [value[2]]
        || state.dtype()? != DType::Float32
        || expected_state.as_ref().is_none_or(|shape| state_shape.dimensions() != shape)
    {
        return Err(Error::InvalidModel("Gated Delta decode shapes are incompatible".into()));
    }
    Ok(())
}
