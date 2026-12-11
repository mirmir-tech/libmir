//! The gates, the output gate and the convolution input against the host.

use mircuda::bf16;

use super::{
    super::{KimiDeltaGateInputs, KimiDeltaKernels},
    Runtime, SPEC, assert_close, values,
};
use crate::Result;

/// `exp(-exp(A_log[h]) · softplus(f + dt_bias[c]))` per channel and
/// `sigmoid(b)` per head, as Kimi Linear's `fused_kda_gate` computes them.
#[test]
fn gates_match_the_host_formula() -> Result<()> {
    let runtime = Runtime::new()?;
    let kernels = KimiDeltaKernels::compile(&runtime.compiler, SPEC)?;
    let tokens = 3;
    let channels = SPEC.channels()?;
    let projection = values(tokens * channels, 11, -6.0, 6.0);
    let beta = values(tokens * SPEC.heads, 12, -4.0, 4.0);
    let a_log = values(SPEC.heads, 13, -1.0, 1.5);
    let dt_bias = values(channels, 14, -2.0, 2.0);
    let (device_projection, device_beta) =
        (runtime.copy_bf16(&projection)?, runtime.copy_bf16(&beta)?);
    let (device_a_log, device_dt_bias) = (runtime.copy(&a_log)?, runtime.copy(&dt_bias)?);
    let mut decay = runtime.pool.allocate::<f32>(&runtime.stream, tokens * channels)?;
    let mut update = runtime.pool.allocate::<f32>(&runtime.stream, tokens * SPEC.heads)?;
    kernels.gates(
        &runtime.stream,
        KimiDeltaGateInputs {
            decay_projection: &device_projection,
            beta: &device_beta,
            a_log: &device_a_log,
            dt_bias: &device_dt_bias,
        },
        &mut decay,
        &mut update,
        tokens,
    )?;
    let expected_decay = projection
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let channel = index % channels;
            let parameter = value + dt_bias[channel];
            let softplus = parameter.max(0.0) + (-parameter.abs()).exp().ln_1p();
            (-a_log[channel / SPEC.key_dim].exp() * softplus).exp()
        })
        .collect::<Vec<_>>();
    let expected_update = beta.iter().map(|value| 1.0 / (1.0 + (-value).exp())).collect::<Vec<_>>();
    assert_close(&runtime.read(&decay)?, &expected_decay, 1.0e-5, 1.0e-6);
    assert_close(&runtime.read(&update)?, &expected_update, 1.0e-5, 1.0e-6);
    Ok(())
}

/// `RMSNorm(o) · w · sigmoid(g)` per head row, and the `[q | k | v]` rows
/// the shared convolution reads.
#[test]
fn output_gate_and_interleave_match_the_host() -> Result<()> {
    let runtime = Runtime::new()?;
    let kernels = KimiDeltaKernels::compile(&runtime.compiler, SPEC)?;
    let tokens = 3;
    let width = SPEC.heads * SPEC.value_dim;
    let input = values(tokens * width, 21, -2.0, 2.0);
    let gate = values(tokens * width, 22, -3.0, 3.0);
    let weight = values(SPEC.value_dim, 23, 0.5, 1.5);
    let device =
        [runtime.copy_bf16(&input)?, runtime.copy_bf16(&gate)?, runtime.copy_bf16(&weight)?];
    let mut output = runtime.pool.allocate::<bf16>(&runtime.stream, tokens * width)?;
    let epsilon = 1.0e-5;
    kernels.norm_gate(
        &runtime.stream,
        [&device[0], &device[1], &device[2]],
        &mut output,
        tokens,
        epsilon,
    )?;
    let mut expected = Vec::with_capacity(input.len());
    for row in input.chunks(SPEC.value_dim) {
        let squares = row.iter().map(|value| value * value).sum::<f32>();
        let mean = squares / f32::from(u16::try_from(SPEC.value_dim).unwrap_or(1));
        let inverse = (mean + epsilon).sqrt().recip();
        let start = expected.len();
        expected.extend(row.iter().zip(&weight).zip(&gate[start..]).map(|((x, w), g)| {
            let normalized = bf16::from_f32(x * inverse * w).to_f32();
            normalized / (1.0 + (-g).exp())
        }));
    }
    assert_close(&runtime.read_bf16(&output)?, &expected, 1.0e-2, 1.0e-3);

    let widths = [SPEC.channels()?, SPEC.channels()?, width];
    let parts = [(0, 31), (1, 32), (2, 33)]
        .map(|(part, seed)| values(tokens * widths[part], seed, -1.0, 1.0));
    let device = [
        runtime.copy_bf16(&parts[0])?,
        runtime.copy_bf16(&parts[1])?,
        runtime.copy_bf16(&parts[2])?,
    ];
    let row = widths.iter().sum::<usize>();
    let mut mixed = runtime.pool.allocate::<bf16>(&runtime.stream, tokens * row)?;
    kernels.interleave(
        &runtime.stream,
        [&device[0], &device[1], &device[2]],
        &mut mixed,
        tokens,
    )?;
    let expected = (0..tokens)
        .flat_map(|token| {
            parts
                .iter()
                .zip(widths)
                .flat_map(move |(part, width)| &part[token * width..][..width])
        })
        .copied()
        .collect::<Vec<_>>();
    assert_eq!(runtime.read_bf16(&mixed)?, expected);
    Ok(())
}
