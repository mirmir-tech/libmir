use mircuda::{DeviceBuffer, bf16};

use super::{super::*, Fixture, Lcg, e4m3};
use crate::kernels::GatedActivation;

/// Every group's scale maps its largest magnitude to 448, and every value
/// comes back within half an E4M3 step.
fn assert_quantized(values: &[f32], codes: &[u8], scales: &[f32], features: usize) {
    for (row, (row_values, row_codes)) in
        values.chunks(features).zip(codes.chunks(features)).enumerate()
    {
        for (group, (group_values, group_codes)) in row_values
            .chunks(FLOAT8_ACTIVATION_GROUP)
            .zip(row_codes.chunks(FLOAT8_ACTIVATION_GROUP))
            .enumerate()
        {
            let scale = scales[row * features / FLOAT8_ACTIVATION_GROUP + group];
            let maximum = group_values.iter().fold(0_f32, |left, right| left.max(right.abs()));
            assert!((scale - maximum / 448.0).abs() <= 1e-6 * maximum, "row {row} group {group}");
            for (&value, &code) in group_values.iter().zip(group_codes) {
                let restored = e4m3(code) * scale;
                assert!(
                    (restored - value).abs() <= value.abs() / 16.0 + scale / 64.0,
                    "row {row} group {group}: {restored} vs {value}"
                );
            }
        }
    }
}

fn silu(gate: f32, up: f32) -> f32 {
    gate / (1.0 + (-gate).exp()) * up
}

#[test]
fn quantizes_compact_rows_per_group() -> Result<()> {
    let fixture = Fixture::new()?;
    let (tokens, selected, features) = (3, 2, 256);
    let mut random = Lcg(11);
    let input: Vec<bf16> =
        (0..tokens * features).map(|_| bf16::from_f32(random.unit() * 3.0)).collect();
    // Compact rows visit tokens out of order.
    let assignments = [5_u32, 0, 3, 1, 4, 2];
    let activations = Float8ExpertActivations::compile(&fixture.compiler)?;
    let routes = tokens * selected;
    let mut values = fixture.pool.allocate::<u8>(&fixture.stream, routes * features)?;
    let mut scales = fixture.pool.allocate::<f32>(&fixture.stream, routes * 2)?;
    activations.quantize_compact(
        &fixture.stream,
        &fixture.copy(&input)?,
        &fixture.copy(&assignments)?,
        &mut Float8Rows { values: &mut values, scales: &mut scales },
        (tokens, selected, features),
    )?;
    let expected: Vec<f32> = assignments
        .iter()
        .flat_map(|&assignment| {
            let token = assignment as usize / selected;
            input[token * features..][..features].iter().map(|value| value.to_f32())
        })
        .collect();
    assert_quantized(&expected, &fixture.read(&values)?, &fixture.read(&scales)?, features);
    Ok(())
}

#[test]
fn activates_gate_up_rows_quantized_and_in_bf16() -> Result<()> {
    let fixture = Fixture::new()?;
    let (routes, features) = (5, 128);
    let mut random = Lcg(3);
    let fused: Vec<bf16> = (0..routes * features * 2)
        .map(|_| bf16::from_f32(random.unit() * 4.0))
        .collect();
    let expected: Vec<f32> = fused
        .chunks(features * 2)
        .flat_map(|row| {
            let (gate, up) = row.split_at(features);
            gate.iter().zip(up).map(|(gate, up)| silu(gate.to_f32(), up.to_f32()))
        })
        .collect();
    let activations = Float8ExpertActivations::compile(&fixture.compiler)?;
    let device_fused = fixture.copy(&fused)?;
    let mut values = fixture.pool.allocate::<u8>(&fixture.stream, routes * features)?;
    let mut scales = fixture.pool.allocate::<f32>(&fixture.stream, routes)?;
    activations.activate_quantized(
        &fixture.stream,
        &device_fused,
        &mut Float8Rows { values: &mut values, scales: &mut scales },
        (routes, features),
        GatedActivation::Silu,
    )?;
    assert_quantized(&expected, &fixture.read(&values)?, &fixture.read(&scales)?, features);

    let mut output: DeviceBuffer<bf16> =
        fixture.pool.allocate(&fixture.stream, routes * features)?;
    activations.activate(
        &fixture.stream,
        &device_fused,
        &mut output,
        (routes, features),
        GatedActivation::Silu,
    )?;
    for (actual, expected) in fixture.read(&output)?.iter().zip(&expected) {
        assert!((actual.to_f32() - expected).abs() <= expected.abs() / 128.0 + 1e-3);
    }
    Ok(())
}
