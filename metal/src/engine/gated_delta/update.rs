use std::result::Result as StdResult;

use mirtal::{Array as MirtalArray, DType, Shape};

use super::{GatedDeltaInputs, GatedDeltaState};
use crate::engine::{Array, Error, Result, Stream, kernels::RecurrenceStates};

const KEY_DIM_ALIGNMENT: usize = 32;
const INPUT_RANK: usize = 4;

pub(super) fn update(
    state: &mut GatedDeltaState,
    inputs: GatedDeltaInputs<'_>,
    stream: &Stream,
) -> Result<Array> {
    let dimensions = validate(inputs)?;
    ensure_state(state, dimensions, stream)?;
    if dimensions.key_dimension == 0 || !dimensions.key_dimension.is_multiple_of(KEY_DIM_ALIGNMENT)
    {
        if state.trail_armed() {
            return Err(Error::InvalidModel(
                "Gated Delta row trails require a 32-aligned key dimension".into(),
            ));
        }
        return super::fallback::update(state, inputs, dimensions.sequence, stream);
    }
    let states = if state.trail_armed() {
        RecurrenceStates::Trail
    } else {
        RecurrenceStates::Final
    };
    let [decay, update] = stream.gated_delta_gates([
        inputs.alpha.native(),
        inputs.beta.native(),
        inputs.a_log.native(),
        inputs.dt_bias.native(),
    ])?;
    recur(
        state,
        [inputs.query, inputs.key, inputs.value],
        [&decay, &update],
        states,
        dimensions,
        stream,
    )
}

/// Kimi Delta Attention's step: a decay per key channel (`[B, T, H, Dk]`)
/// and an update per head (`[B, T, H]`) the layer computed itself.
pub(super) fn update_decayed(
    state: &mut GatedDeltaState,
    [query, key, value]: [&Array; 3],
    [decay, update]: [&Array; 2],
    stream: &Stream,
) -> Result<Array> {
    let query_shape = query.native().shape()?;
    let key_shape = key.native().shape()?;
    let value_shape = value.native().shape()?;
    let decay_shape = decay.native().shape()?;
    let update_shape = update.native().shape()?;
    let (query_dims, value_dims) = (query_shape.dimensions(), value_shape.dimensions());
    if query_dims.len() != INPUT_RANK
        || value_dims.len() != INPUT_RANK
        || query_shape != key_shape
        || query_dims[0..3] != value_dims[0..3]
        || value_dims[1] == 0
        || query_dims[3] == 0
        || !query_dims[3].is_multiple_of(KEY_DIM_ALIGNMENT)
        || decay_shape.dimensions() != [value_dims[0], value_dims[1], value_dims[2], query_dims[3]]
        || update_shape.dimensions() != [value_dims[0], value_dims[1], value_dims[2]]
    {
        return Err(Error::InvalidModel(
            "Kimi Delta inputs need matching 32-aligned shapes of rank 4".into(),
        ));
    }
    let dimensions = Dimensions {
        batch: value_dims[0],
        sequence: value_dims[1],
        value_heads: value_dims[2],
        key_dimension: query_dims[3],
        value_dimension: value_dims[3],
    };
    ensure_state(state, dimensions, stream)?;
    let states = if state.trail_armed() {
        RecurrenceStates::Trail
    } else {
        RecurrenceStates::Final
    };
    recur(
        state,
        [query, key, value],
        [decay.native(), update.native()],
        states,
        dimensions,
        stream,
    )
}

/// Runs the recurrence from the state over `decay` and `update`, then keeps
/// its next state (and trail).
fn recur(
    state: &mut GatedDeltaState,
    [query, key, value]: [&Array; 3],
    [decay, update]: [&MirtalArray; 2],
    states: RecurrenceStates,
    dimensions: Dimensions,
    stream: &Stream,
) -> Result<Array> {
    let current = state
        .value
        .as_ref()
        .ok_or_else(|| Error::InvalidModel("Gated Delta state was not initialized".into()))?;
    let [output, next_state] = stream.gated_delta_recurrence(
        [query.native(), key.native(), value.native(), decay, update, current.native()],
        states,
    )?;
    let next_state = Array::from_native(next_state)?;
    let next_state = match states {
        RecurrenceStates::Final => next_state,
        RecurrenceStates::Trail => {
            if dimensions.sequence == 0 {
                return Err(Error::InvalidModel(
                    "Gated Delta row trails require at least one token".into(),
                ));
            }
            // The trail keeps every row; the state continues from the last.
            let shape = next_state.shape()?;
            let mut start = vec![0; shape.len()];
            start[0] = dimensions.sequence - 1;
            let stop = shape
                .iter()
                .map(|&value| usize::try_from(value))
                .collect::<StdResult<Vec<_>, _>>()?;
            let last = next_state.slice(&start, &stop, stream)?.reshape(&shape[1..], stream)?;
            state.record_values(next_state);
            last
        },
    };
    state.value = Some(next_state.into());
    state.offset += dimensions.sequence;
    Array::from_native(output)
}

pub(super) fn decode(
    state: &mut GatedDeltaState,
    inputs: GatedDeltaInputs<'_>,
    normalize: bool,
    stream: &Stream,
) -> Result<Array> {
    let dimensions = validate(inputs)?;
    if dimensions.sequence != 1
        || dimensions.key_dimension == 0
        || !dimensions.key_dimension.is_multiple_of(KEY_DIM_ALIGNMENT)
    {
        return Err(Error::InvalidModel(
            "fused Gated Delta decode requires one token and a 32-aligned key dimension".into(),
        ));
    }
    ensure_state(state, dimensions, stream)?;
    let current = state
        .value
        .as_ref()
        .ok_or_else(|| Error::InvalidModel("Gated Delta state was not initialized".into()))?;
    let [output, next_state] = stream.gated_delta_decode(
        [
            inputs.query.native(),
            inputs.key.native(),
            inputs.value.native(),
            inputs.alpha.native(),
            inputs.beta.native(),
            inputs.a_log.native(),
            inputs.dt_bias.native(),
            current.native(),
        ],
        normalize,
    )?;
    state.value = Some(Array::from_native(next_state)?.into());
    state.offset += 1;
    Array::from_native(output)
}

#[derive(Clone, Copy)]
struct Dimensions {
    batch: usize,
    sequence: usize,
    value_heads: usize,
    key_dimension: usize,
    value_dimension: usize,
}

fn validate(inputs: GatedDeltaInputs<'_>) -> Result<Dimensions> {
    let query = inputs.query.native().shape()?;
    let key = inputs.key.native().shape()?;
    let value = inputs.value.native().shape()?;
    let alpha = inputs.alpha.native().shape()?;
    let beta = inputs.beta.native().shape()?;
    let a_log = inputs.a_log.native().shape()?;
    let dt_bias = inputs.dt_bias.native().shape()?;
    let query = query.dimensions();
    let value = value.dimensions();
    if query.len() != 4
        || value.len() != 4
        || inputs.query.native().shape()? != key
        || query[0..2] != value[0..2]
        || value[2] % query[2] != 0
        || alpha != beta
        || alpha.dimensions() != [value[0], value[1], value[2]]
        || a_log != dt_bias
        || a_log.dimensions() != [value[2]]
    {
        return Err(Error::InvalidModel("Gated Delta input shapes are incompatible".into()));
    }
    Ok(Dimensions {
        batch: value[0],
        sequence: value[1],
        value_heads: value[2],
        key_dimension: query[3],
        value_dimension: value[3],
    })
}

fn ensure_state(
    state: &mut GatedDeltaState,
    dimensions: Dimensions,
    stream: &Stream,
) -> Result<()> {
    let shape = Shape::new([
        dimensions.batch,
        dimensions.value_heads,
        dimensions.value_dimension,
        dimensions.key_dimension,
    ])?;
    match state.value.as_ref() {
        Some(value) if value.native().shape()? == shape => Ok(()),
        Some(_) => Err(Error::InvalidModel(
            "Gated Delta cache shape differs from the current request".into(),
        )),
        None => {
            let value = stream.native().graph().full(&shape, 0.0, DType::Float32)?;
            state.value = Some(Array::from_native(value)?.into());
            Ok(())
        },
    }
}
