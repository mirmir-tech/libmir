#[cfg(test)]
pub(in crate::engine) mod experiment;
#[cfg(test)]
mod tests;

use super::{Kernels, template};
use crate::engine::{Error, Result};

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

pub(super) fn new_kimi_delta_gates_kernel() -> Result<mirtal::MetalKernel<3, 1>> {
    Ok(kimi_delta_gates()?)
}

pub(super) fn new_gated_delta_gates_kernel() -> Result<mirtal::MetalKernel<4, 2>> {
    Ok(gated_delta_gates()?)
}

pub(in crate::engine) fn new_gated_delta_decode_kernel() -> Result<mirtal::MetalKernel<8, 2>> {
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
    fn shape(self, state: mirtal::Shape, steps: usize) -> Result<mirtal::Shape> {
        Ok(match self {
            Self::Final => state,
            Self::Trail => mirtal::Shape::new(
                std::iter::once(steps).chain(state.dimensions().iter().copied()),
            )?,
        })
    }
}

impl Kernels {
    pub(crate) fn gated_delta_gates(
        &self,
        stream: &mirtal::Stream,
        inputs: [&mirtal::Array; 4],
    ) -> Result<[mirtal::Array; 2]> {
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
                mirtal::OutputSpec::new(shape.clone(), mirtal::DType::Float32),
                mirtal::OutputSpec::new(shape, mirtal::DType::Float32),
            ],
            &mirtal::Dispatch::new([alpha.len(), 1, 1], [256, 1, 1])
                .templates([template("HV", dimensions[2])?]),
        )?)
    }

    /// Kimi Delta Attention's decay `exp(-exp(A_log[h]) · softplus(alpha +
    /// dt_bias))` per key channel: alpha `[.., H, Dk]`, `A_log` one per head,
    /// `dt_bias` one per channel.
    pub(crate) fn kimi_delta_gates(
        &self,
        stream: &mirtal::Stream,
        inputs: [&mirtal::Array; 3],
    ) -> Result<mirtal::Array> {
        let [alpha, a_log, dt_bias] = inputs;
        let shape = alpha.shape()?;
        let dimensions = shape.dimensions();
        let (heads, key) = match dimensions {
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
            &[mirtal::OutputSpec::new(shape.clone(), mirtal::DType::Float32)],
            &mirtal::Dispatch::new([alpha.len(), 1, 1], [256, 1, 1])
                .templates([template("CHANNELS", channels)?, template("DK", key)?]),
        )?;
        Ok(decay)
    }

    pub(crate) fn gated_delta_recurrence(
        &self,
        stream: &mirtal::Stream,
        inputs: [&mirtal::Array; 6],
        states: RecurrenceStates,
    ) -> Result<[mirtal::Array; 2]> {
        let [query, key, value, .., state] = inputs;
        let key_shape = key.shape()?;
        let value_shape = value.shape()?;
        let key_dimensions = key_shape.dimensions().to_vec();
        let value_dimensions = value_shape.dimensions().to_vec();
        let channel_decay = validate_recurrence(inputs, &key_dimensions, &value_dimensions)?;
        Ok(self.gated_delta_recurrence.dispatch(
            stream,
            inputs,
            &[
                mirtal::OutputSpec::new(value_shape, query.dtype()?),
                mirtal::OutputSpec::new(
                    states.shape(state.shape()?, value_dimensions[1])?,
                    state.dtype()?,
                ),
            ],
            &mirtal::Dispatch::new(
                [32, value_dimensions[3], value_dimensions[0] * value_dimensions[2]],
                [32, 4, 1],
            )
            .templates([
                mirtal::TemplateArg::dtype("InT", query.dtype()?),
                mirtal::TemplateArg::dtype("StT", state.dtype()?),
                template("DK", key_dimensions[3])?,
                template("DV", value_dimensions[3])?,
                template("HK", key_dimensions[2])?,
                template("HV", value_dimensions[2])?,
                template("STEPS", value_dimensions[1])?,
                mirtal::TemplateArg::bool("TRAIL", states == RecurrenceStates::Trail),
                template("STATES", value_dimensions[0] * value_dimensions[2])?,
                mirtal::TemplateArg::bool("CHANNEL_DECAY", channel_decay),
            ]),
        )?)
    }

    pub(crate) fn gated_delta_decode(
        &self,
        stream: &mirtal::Stream,
        inputs: [&mirtal::Array; 8],
        normalize: bool,
    ) -> Result<[mirtal::Array; 2]> {
        let [query, _, value, .., state] = inputs;
        let query_shape = query.shape()?;
        let value_shape = value.shape()?;
        let query_dimensions = query_shape.dimensions().to_vec();
        let value_dimensions = value_shape.dimensions().to_vec();
        validate_decode(inputs, &query_dimensions, &value_dimensions)?;
        Ok(self.gated_delta_decode.dispatch(
            stream,
            inputs,
            &[
                mirtal::OutputSpec::new(value_shape, query.dtype()?),
                mirtal::OutputSpec::new(state.shape()?, mirtal::DType::Float32),
            ],
            &mirtal::Dispatch::new(
                [256, 1, value_dimensions[0] * value_dimensions[2]],
                [256, 1, 1],
            )
            .templates([
                mirtal::TemplateArg::dtype("InT", query.dtype()?),
                mirtal::TemplateArg::dtype("StT", mirtal::DType::Float32),
                template("DK", query_dimensions[3])?,
                template("DV", value_dimensions[3])?,
                template("HK", query_dimensions[2])?,
                template("HV", value_dimensions[2])?,
                mirtal::TemplateArg::bool("NORMALIZE", normalize),
            ]),
        )?)
    }
}

/// Validates a recurrence's shapes and returns whether its decay is per key
/// channel (`[B, T, HV, DK]`) rather than per head (`[B, T, HV]`).
fn validate_recurrence(
    inputs: [&mirtal::Array; 6],
    key: &[usize],
    value: &[usize],
) -> Result<bool> {
    let [query, keys, _, decay, update, state] = inputs;
    let ranks = key.len() == 4 && value.len() == 4;
    let expected_state = ranks.then(|| [value[0], value[2], value[3], key[3]]);
    let state_shape = state.shape()?;
    let decay_shape = decay.shape()?;
    let update_shape = update.shape()?;
    let heads = ranks.then(|| [value[0], value[1], value[2]]);
    let channels = ranks.then(|| [value[0], value[1], value[2], key[3]]);
    let channel_decay = channels.is_some_and(|shape| decay_shape.dimensions() == shape);
    if query.shape()? != keys.shape()?
        || !ranks
        || key[0..2] != value[0..2]
        || !key[3].is_multiple_of(32)
        || heads.is_none_or(|shape| update_shape.dimensions() != shape)
        || !(channel_decay || heads.is_some_and(|shape| decay_shape.dimensions() == shape))
        || expected_state.as_ref().is_none_or(|shape| state_shape.dimensions() != shape)
    {
        return Err(Error::InvalidModel("Gated Delta recurrence shapes are incompatible".into()));
    }
    Ok(channel_decay)
}

fn validate_decode(inputs: [&mirtal::Array; 8], query: &[usize], value: &[usize]) -> Result<()> {
    let [queries, keys, _, alpha, beta, a_log, dt_bias, state] = inputs;
    let ranks = query.len() == 4 && value.len() == 4;
    let expected_state = ranks.then(|| [value[0], value[2], value[3], query[3]]);
    let state_shape = state.shape()?;
    if queries.shape()? != keys.shape()?
        || !ranks
        || query[1] != 1
        || value[1] != 1
        || !query[3].is_multiple_of(32)
        || alpha.shape()? != beta.shape()?
        || alpha.shape()?.dimensions() != [value[0], 1, value[2]]
        || a_log.shape()? != dt_bias.shape()?
        || a_log.shape()?.dimensions() != [value[2]]
        || state.dtype()? != mirtal::DType::Float32
        || expected_state.as_ref().is_none_or(|shape| state_shape.dimensions() != shape)
    {
        return Err(Error::InvalidModel("Gated Delta decode shapes are incompatible".into()));
    }
    Ok(())
}
