//! Chunked KDA against the serial recurrence kernel on the same inputs:
//! outputs and final states over whole and partial chunks, and a state
//! carried through two calls. Scratch starts as NaN, so a read before a
//! write fails the comparison.

use mircuda::{DeviceBuffer, bf16};

use super::{Runtime, values};
use crate::{
    Result,
    kernels::{
        KimiDeltaChunked, KimiDeltaChunkedInputs, KimiDeltaChunkedScratch, KimiDeltaGateInputs,
        KimiDeltaKernels, KimiDeltaRecurrenceInputs, KimiDeltaSpec,
    },
};

const SPEC: KimiDeltaSpec = KimiDeltaSpec { heads: 32, key_dim: 128, value_dim: 128 };
const CAPACITY: usize = 2048;

struct Tokens {
    query: DeviceBuffer<bf16>,
    key: DeviceBuffer<bf16>,
    value: DeviceBuffer<bf16>,
    decay_projection: DeviceBuffer<bf16>,
    decay: DeviceBuffer<f32>,
    update: DeviceBuffer<f32>,
}

/// Rows of unit length, scaled by `scale`, as BF16.
fn normalized(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut rows = values(count, seed, -1.0, 1.0);
    for row in rows.chunks_mut(SPEC.key_dim) {
        let norm = row.iter().map(|value| value * value).sum::<f32>().sqrt().max(1e-6);
        for value in row.iter_mut() {
            *value = bf16::from_f32(*value / norm * scale).to_f32();
        }
    }
    rows
}

fn tokens(
    runtime: &Runtime,
    kernels: &KimiDeltaKernels,
    constants: &[DeviceBuffer<f32>; 2],
    count: usize,
    seed: u64,
) -> Result<Tokens> {
    let channels = count * SPEC.channels()?;
    let decay_projection = runtime.copy_bf16(&values(channels, seed + 3, -4.0, 3.0))?;
    let beta = runtime.copy_bf16(&values(count * SPEC.heads, seed + 4, -3.0, 3.0))?;
    let mut decay = runtime.pool.allocate(&runtime.stream, channels)?;
    let mut update = runtime.pool.allocate(&runtime.stream, count * SPEC.heads)?;
    kernels.gates(
        &runtime.stream,
        KimiDeltaGateInputs {
            decay_projection: &decay_projection,
            beta: &beta,
            a_log: &constants[0],
            dt_bias: &constants[1],
        },
        &mut decay,
        &mut update,
        count,
    )?;
    // 128 key channels.
    let scale = 128.0_f32.sqrt().recip();
    Ok(Tokens {
        query: runtime.copy_bf16(&normalized(channels, seed, scale))?,
        key: runtime.copy_bf16(&normalized(channels, seed + 1, 1.0))?,
        value: runtime.copy_bf16(&values(channels, seed + 2, -1.0, 1.0))?,
        decay_projection,
        decay,
        update,
    })
}

/// Largest absolute difference, and the largest expected magnitude.
fn compare(actual: &[f32], expected: &[f32]) -> (f32, f32) {
    assert_eq!(actual.len(), expected.len());
    actual.iter().zip(expected).fold((0.0_f32, 0.0_f32), |(error, peak), (a, b)| {
        assert!(a.is_finite(), "non-finite chunked value");
        (error.max((a - b).abs()), peak.max(b.abs()))
    })
}

fn run(counts: &[usize]) -> Result<()> {
    let runtime = Runtime::new()?;
    if !KimiDeltaChunked::supports(runtime.context.device_info()?.compute_capability, SPEC) {
        return Ok(());
    }
    let kernels = KimiDeltaKernels::compile(&runtime.compiler, SPEC)?;
    let chunked = KimiDeltaChunked::compile(&runtime.compiler, SPEC)?;
    let mut scratch = KimiDeltaChunkedScratch::new(
        &runtime.context, &runtime.pool, &runtime.stream, SPEC, CAPACITY,
    )?;
    let constants = [
        runtime.copy(&values(SPEC.heads, 11, -1.0, 1.0))?,
        runtime.copy(&values(SPEC.channels()?, 12, -1.0, 1.0))?,
    ];
    let initial = values(SPEC.state_elements()?, 13, -0.2, 0.2);
    let mut serial_state = runtime.copy(&initial)?;
    let mut chunked_state = runtime.copy(&initial)?;
    for (call, &count) in counts.iter().enumerate() {
        let inputs = tokens(&runtime, &kernels, &constants, count, 100 * call as u64 + 1)?;
        let elements = count * SPEC.heads * SPEC.value_dim;
        let mut serial = runtime.pool.allocate(&runtime.stream, elements)?;
        kernels.recur(
            &runtime.stream,
            KimiDeltaRecurrenceInputs {
                query: &inputs.query,
                key: &inputs.key,
                value: &inputs.value,
                decay: &inputs.decay,
                update: &inputs.update,
            },
            &mut serial_state,
            &mut serial,
            (1, count),
        )?;
        scratch.poison(&runtime.context, &runtime.stream)?;
        let mut output = runtime.pool.allocate(&runtime.stream, elements)?;
        chunked.execute(
            &runtime.stream,
            KimiDeltaChunkedInputs {
                query: &inputs.query,
                key: &inputs.key,
                value: &inputs.value,
                decay_projection: &inputs.decay_projection,
                update: &inputs.update,
                a_log: &constants[0],
                dt_bias: &constants[1],
            },
            &mut chunked_state,
            &mut output,
            &mut scratch,
            count,
        )?;
        let (output_error, output_peak) =
            compare(&runtime.read_bf16(&output)?, &runtime.read_bf16(&serial)?);
        let (state_error, state_peak) =
            compare(&runtime.read(&chunked_state)?, &runtime.read(&serial_state)?);
        assert!(
            output_error <= 0.02 * output_peak,
            "{count} tokens: output error {output_error:.2e} of {output_peak:.3}"
        );
        assert!(
            state_error <= 0.02 * state_peak,
            "{count} tokens: state error {state_error:.2e} of {state_peak:.3}"
        );
    }
    Ok(())
}

#[test]
fn chunked_matches_the_recurrence_over_whole_and_partial_chunks() -> Result<()> {
    for count in [1, 63, 64, 67, 128, 257, CAPACITY] {
        run(&[count])?;
    }
    Ok(())
}

#[test]
fn chunked_carries_the_state_between_calls() -> Result<()> {
    run(&[130, 70, 64])
}
