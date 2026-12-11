//! The per-channel decay recurrence against FP32 on the host.

use mircuda::bf16;

use super::{
    super::{KimiDeltaKernels, KimiDeltaRecurrenceInputs, KimiDeltaSpec},
    Runtime, SPEC, assert_close, values,
};
use crate::Result;

/// The recurrence on the host in FP32 over one sequence: inputs `[T, H, D]`,
/// decay `[T, H, Dk]`, update `[T, H]`; returns outputs and the state.
fn reference(
    [query, key, value]: [&[f32]; 3],
    decay: &[f32],
    update: &[f32],
    mut state: Vec<f32>,
) -> (Vec<f32>, Vec<f32>) {
    let KimiDeltaSpec { heads, key_dim, value_dim } = SPEC;
    let steps = update.len() / heads;
    let mut output = vec![0.0_f32; steps * heads * value_dim];
    for time in 0..steps {
        for head in 0..heads {
            let keys = (time * heads + head) * key_dim;
            for column in 0..value_dim {
                let row = &mut state[(head * value_dim + column) * key_dim..][..key_dim];
                let mut projection = 0.0_f32;
                for channel in 0..key_dim {
                    row[channel] *= decay[keys + channel];
                    projection = row[channel].mul_add(key[keys + channel], projection);
                }
                let at = (time * heads + head) * value_dim + column;
                let delta = (value[at] - projection) * update[time * heads + head];
                let mut result = 0.0_f32;
                for channel in 0..key_dim {
                    row[channel] = key[keys + channel].mul_add(delta, row[channel]);
                    result = row[channel].mul_add(query[keys + channel], result);
                }
                output[at] = result;
            }
        }
    }
    (output, state)
}

/// A sequence prefilled in one launch, then decoded a token at a time, and
/// a batch of two rows decoding together match the FP32 recurrence.
#[test]
fn recurrence_matches_the_fp32_host_reference() -> Result<()> {
    let runtime = Runtime::new()?;
    let kernels = KimiDeltaKernels::compile(&runtime.compiler, SPEC)?;
    let steps = 7;
    let keys = steps * SPEC.channels()?;
    let query = values(keys, 1, -0.1, 0.1);
    let key = values(keys, 2, -0.1, 0.1);
    let value = values(steps * SPEC.heads * SPEC.value_dim, 3, -1.0, 1.0);
    let decay = values(keys, 4, 0.6, 1.0);
    let update = values(steps * SPEC.heads, 5, 0.1, 0.9);
    let zero = vec![0.0; SPEC.state_elements()?];
    let (expected, expected_state) =
        reference([&query, &key, &value], &decay, &update, zero.clone());

    let mut state = runtime.copy(&zero)?;
    let mut outputs = Vec::new();
    // Prefill of five tokens, then two decode steps.
    for (start, count) in [(0, 5), (5, 1), (6, 1)] {
        let slice =
            |values: &[f32], width: usize| values[start * width..][..count * width].to_vec();
        let (key_width, value_width) = (SPEC.channels()?, SPEC.heads * SPEC.value_dim);
        let device_decay = runtime.copy(&slice(&decay, key_width))?;
        let device_update = runtime.copy(&slice(&update, SPEC.heads))?;
        let inputs = [
            runtime.copy_bf16(&slice(&query, key_width))?,
            runtime.copy_bf16(&slice(&key, key_width))?,
            runtime.copy_bf16(&slice(&value, value_width))?,
        ];
        let mut output = runtime.pool.allocate::<bf16>(&runtime.stream, count * value_width)?;
        kernels.recur(
            &runtime.stream,
            KimiDeltaRecurrenceInputs {
                query: &inputs[0],
                key: &inputs[1],
                value: &inputs[2],
                decay: &device_decay,
                update: &device_update,
            },
            &mut state,
            &mut output,
            (1, count),
        )?;
        outputs.extend(runtime.read_bf16(&output)?);
    }
    assert_close(&outputs, &expected, 1.0e-2, 1.0e-3);
    assert_close(&runtime.read(&state)?, &expected_state, 1.0e-4, 1.0e-5);

    // Two rows of one token each continue from their own states: row 1
    // repeats row 0's first step from the final state.
    let width = SPEC.channels()?;
    let values_width = SPEC.heads * SPEC.value_dim;
    let pair = |values: &[f32], width: usize| {
        let mut rows = values[..width].to_vec();
        rows.extend_from_slice(&values[..width]);
        rows
    };
    let mut states = zero;
    states.extend_from_slice(&expected_state);
    let mut device_states = runtime.copy(&states)?;
    let inputs = [
        runtime.copy_bf16(&pair(&query, width))?,
        runtime.copy_bf16(&pair(&key, width))?,
        runtime.copy_bf16(&pair(&value, values_width))?,
    ];
    let (device_decay, device_update) =
        (runtime.copy(&pair(&decay, width))?, runtime.copy(&pair(&update, SPEC.heads))?);
    let mut output = runtime.pool.allocate::<bf16>(&runtime.stream, 2 * values_width)?;
    kernels.recur(
        &runtime.stream,
        KimiDeltaRecurrenceInputs {
            query: &inputs[0],
            key: &inputs[1],
            value: &inputs[2],
            decay: &device_decay,
            update: &device_update,
        },
        &mut device_states,
        &mut output,
        (2, 1),
    )?;
    let first = |values: &[f32], width: usize| values[..width].to_vec();
    let (resumed, _) = reference(
        [&first(&query, width), &first(&key, width), &first(&value, values_width)],
        &first(&decay, width),
        &first(&update, SPEC.heads),
        expected_state,
    );
    let mut batch_expected = expected[..values_width].to_vec();
    batch_expected.extend(resumed);
    assert_close(&runtime.read_bf16(&output)?, &batch_expected, 1.0e-2, 1.0e-3);
    Ok(())
}

/// Packed rows of several tokens each (the tiled kernel over several rows):
/// every row advances its own state, one from zero and one from a prefix.
#[test]
fn tiled_rows_advance_their_own_states() -> Result<()> {
    let runtime = Runtime::new()?;
    let kernels = KimiDeltaKernels::compile(&runtime.compiler, SPEC)?;
    let (rows, steps) = (2, 3);
    let (width, values_width) = (SPEC.channels()?, SPEC.heads * SPEC.value_dim);
    let keys = rows * steps * width;
    let query = values(keys, 61, -0.1, 0.1);
    let key = values(keys, 62, -0.1, 0.1);
    let value = values(rows * steps * values_width, 63, -1.0, 1.0);
    let decay = values(keys, 64, 0.6, 1.0);
    let update = values(rows * steps * SPEC.heads, 65, 0.1, 0.9);
    let state_size = SPEC.state_elements()?;
    let mut initial = vec![0.0; state_size];
    initial.extend(values(state_size, 66, -0.5, 0.5));
    let device = [runtime.copy_bf16(&query)?, runtime.copy_bf16(&key)?, runtime.copy_bf16(&value)?];
    let (device_decay, device_update) = (runtime.copy(&decay)?, runtime.copy(&update)?);
    let mut state = runtime.copy(&initial)?;
    let mut output = runtime.pool.allocate::<bf16>(&runtime.stream, rows * steps * values_width)?;
    let inputs = KimiDeltaRecurrenceInputs {
        query: &device[0],
        key: &device[1],
        value: &device[2],
        decay: &device_decay,
        update: &device_update,
    };
    kernels.recur(&runtime.stream, inputs, &mut state, &mut output, (rows, steps))?;
    let (mut expected, mut expected_state) = (Vec::new(), Vec::new());
    for row in 0..rows {
        let part =
            |values: &[f32], width: usize| values[row * steps * width..][..steps * width].to_vec();
        let (outputs, final_state) = reference(
            [&part(&query, width), &part(&key, width), &part(&value, values_width)],
            &part(&decay, width),
            &part(&update, SPEC.heads),
            initial[row * state_size..][..state_size].to_vec(),
        );
        expected.extend(outputs);
        expected_state.extend(final_state);
    }
    assert_close(&runtime.read_bf16(&output)?, &expected, 1.0e-2, 1.0e-3);
    assert_close(&runtime.read(&state)?, &expected_state, 1.0e-4, 1.0e-5);
    Ok(())
}
