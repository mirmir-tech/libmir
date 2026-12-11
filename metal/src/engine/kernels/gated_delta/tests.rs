use super::RecurrenceStates;
use crate::engine::{Array, Result, Stream};

const STEPS: usize = 5;
const HEADS: usize = 2;
const KEY: usize = 32;
const VALUE: usize = 8;

/// Deterministic values in `[low, high)`.
fn values(count: usize, seed: u32, low: f32, high: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            low + (high - low) * f32::from(u16::try_from(state >> 16).unwrap_or(0)) / 65_536.0
        })
        .collect()
}

/// The recurrence on the host in FP32: decay `[T, H, K]`, update `[T, H]`.
fn reference(
    [query, key, value]: [&[f32]; 3],
    decay: &[f32],
    update: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let mut state = vec![0.0_f32; HEADS * VALUE * KEY];
    let mut output = vec![0.0_f32; STEPS * HEADS * VALUE];
    for time in 0..STEPS {
        for head in 0..HEADS {
            let at = |base: usize, width: usize| (time * HEADS + head) * width + base;
            for column in 0..VALUE {
                let row = &mut state[(head * VALUE + column) * KEY..][..KEY];
                let mut projection = 0.0;
                for channel in 0..KEY {
                    row[channel] *= decay[at(channel, KEY)];
                    projection = row[channel].mul_add(key[at(channel, KEY)], projection);
                }
                let delta = (value[at(column, VALUE)] - projection) * update[at(0, 1)];
                let mut result = 0.0;
                for channel in 0..KEY {
                    row[channel] = key[at(channel, KEY)].mul_add(delta, row[channel]);
                    result = row[channel].mul_add(query[at(channel, KEY)], result);
                }
                output[at(column, VALUE)] = result;
            }
        }
    }
    (output, state)
}

fn shaped(values: &[f32], shape: &[usize]) -> Result<Array> {
    let shape = shape
        .iter()
        .map(|&dim| i32::try_from(dim))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Array::from_f32(values, &shape)
}

/// A per-channel decay (Kimi Delta Attention) matches the FP32 recurrence,
/// and one equal across channels matches `GatedDeltaNet`'s per-head decay.
#[test]
fn channel_decay_matches_the_host_recurrence_and_head_decay() -> Result<()> {
    let stream = Stream::new_gpu()?;
    let query = values(STEPS * HEADS * KEY, 1, -0.3, 0.3);
    let key = values(STEPS * HEADS * KEY, 2, -0.3, 0.3);
    let value = values(STEPS * HEADS * VALUE, 3, -1.0, 1.0);
    let channel_decay = values(STEPS * HEADS * KEY, 4, 0.5, 1.0);
    let update = values(STEPS * HEADS, 5, 0.1, 0.9);
    let run = |decay: &[f32], decay_shape: &[usize]| -> Result<(Vec<f32>, Vec<f32>)> {
        let inputs = [
            shaped(&query, &[1, STEPS, HEADS, KEY])?,
            shaped(&key, &[1, STEPS, HEADS, KEY])?,
            shaped(&value, &[1, STEPS, HEADS, VALUE])?,
            shaped(decay, decay_shape)?,
            shaped(&update, &[1, STEPS, HEADS])?,
            shaped(&vec![0.0; HEADS * VALUE * KEY], &[1, HEADS, VALUE, KEY])?,
        ];
        let natives = inputs.each_ref().map(Array::native);
        let [output, state] = stream.kernels().gated_delta_recurrence(
            stream.native(),
            natives,
            RecurrenceStates::Final,
        )?;
        Ok((
            Array::from_native(output)?.to_vec_f32(&stream)?,
            Array::from_native(state)?.to_vec_f32(&stream)?,
        ))
    };
    let (output, state) = run(&channel_decay, &[1, STEPS, HEADS, KEY])?;
    let (expected_output, expected_state) =
        reference([&query, &key, &value], &channel_decay, &update);
    assert_close(&output, &expected_output);
    assert_close(&state, &expected_state);

    let head_decay = values(STEPS * HEADS, 6, 0.5, 1.0);
    let broadcast = head_decay.iter().flat_map(|&decay| [decay; KEY]).collect::<Vec<_>>();
    let (by_head, _) = run(&head_decay, &[1, STEPS, HEADS])?;
    let (by_channel, _) = run(&broadcast, &[1, STEPS, HEADS, KEY])?;
    assert_close(&by_channel, &by_head);
    Ok(())
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() <= b.abs().mul_add(1e-4, 1e-5), "{a} != {b}");
    }
}
