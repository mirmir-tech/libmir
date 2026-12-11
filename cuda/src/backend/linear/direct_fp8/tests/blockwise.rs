use mircuda::{DeviceBuffer, DeviceElement, bf16};

use super::super::*;
use crate::CudaConfig;

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

const TOKENS: usize = 24;
const INPUT: usize = 384;
const OUTPUT: usize = 256;

/// E4M3 code of a small signed integer.
fn e4m3(value: i8) -> u8 {
    let magnitude = [0x00, 0x38, 0x40, 0x44, 0x48][usize::from(value.unsigned_abs())];
    if value < 0 {
        magnitude | 0x80
    } else {
        magnitude
    }
}

/// Prefill of a `128 x 128` block-scaled projection takes the blockwise
/// tensor-core product and matches the BF16 reference within the error
/// of `1 x 128` E4M3 activations.
#[test]
fn block_scaled_prefill_matches_the_reference() -> TestResult {
    check(TOKENS, |execution| matches!(execution, Execution::Blockwise(_)))
}

/// Decode of the same projection takes the few-token vector product, whose
/// BF16 activations stay well inside that bound.
#[test]
fn block_scaled_decode_matches_the_reference() -> TestResult {
    for tokens in [1, 3, 7] {
        check(tokens, |execution| matches!(execution, Execution::Vector(_)))?;
    }
    Ok(())
}

fn check(tokens: usize, expected: fn(&Execution) -> bool) -> TestResult {
    let backend = CudaBackend::new(CudaConfig::default())?;
    let small = |index: usize, modulus: usize| {
        i8::try_from(index * 7 % modulus).unwrap_or(0) - i8::try_from(modulus / 2).unwrap_or(0)
    };
    let weights: Vec<i8> = (0..OUTPUT * INPUT).map(|index| small(index / 3, 9)).collect();
    let (output_groups, input_groups) = (OUTPUT / 128, INPUT / 128);
    let scales: Vec<f32> = (0..output_groups * input_groups)
        .map(|index| 2_f32.powi(i32::try_from(index % 4).unwrap_or(0) - 9))
        .collect();
    let input: Vec<bf16> = (0..tokens * INPUT)
        .map(|index| bf16::from_f32(f32::from(small(index, 11)) * 0.37))
        .collect();
    let weight = DirectFp8CheckpointWeight {
        weight: CudaTensor::from_f8_e4m3(
            "weight".into(),
            vec![OUTPUT, INPUT],
            copy(&backend, &weights.iter().map(|&value| e4m3(value)).collect::<Vec<_>>())?,
        ),
        scales: Some(CudaTensor::from_bf16(
            "scales".into(),
            vec![output_groups, input_groups],
            copy(&backend, &scales.iter().map(|&value| bf16::from_f32(value)).collect::<Vec<_>>())?,
        )),
        input_scale: None,
        bias: None,
        input_features: INPUT,
        output_features: OUTPUT,
        format: DirectFp8Format::E4M3,
        scale: DirectFp8Scale::BlockGrid {
            output_groups,
            input_groups,
            output_block_size: 128,
            input_block_size: 128,
        },
        inverse_scale: false,
        activation: DirectFp8Activation::Bf16,
    };
    let operation = weight.prepare(&backend, tokens)?;
    assert!(expected(&operation.operation), "{tokens} tokens: {:?}", operation.operation);
    let mut output = backend.pool().allocate_zeroed(backend.stream(), tokens * OUTPUT)?;
    operation.execute(&copy(&backend, &input)?, &weight, &mut output)?;
    let actual = read(&backend, &output)?;
    for token in 0..tokens {
        for row in 0..OUTPUT {
            let terms = (0..INPUT).map(|column| {
                let scale = scales[(row / 128) * input_groups + column / 128];
                input[token * INPUT + column].to_f32()
                    * f32::from(weights[row * INPUT + column])
                    * scale
            });
            let (expected, magnitude) =
                terms.fold((0.0_f32, 0.0_f32), |(sum, size), term| (sum + term, size + term.abs()));
            let value = actual[token * OUTPUT + row].to_f32();
            assert!(
                (value - expected).abs() <= magnitude / 32.0 + expected.abs() / 128.0,
                "token {token} row {row}: {value} vs {expected}"
            );
        }
    }
    Ok(())
}

fn copy<T: DeviceElement>(backend: &CudaBackend, values: &[T]) -> Result<DeviceBuffer<T>> {
    let mut host = backend.context().allocate_pinned(values.len())?;
    host.copy_from_slice(values)?;
    let mut device = backend.pool().allocate(backend.stream(), values.len())?;
    backend.stream().copy_to_device(&mut host, &mut device)?;
    Ok(device)
}

fn read(backend: &CudaBackend, values: &DeviceBuffer<bf16>) -> Result<Vec<bf16>> {
    let mut host = backend.context().allocate_pinned(values.len())?;
    backend.stream().copy_to_host(values, &mut host)?;
    backend.stream().synchronize()?;
    Ok(host.to_vec()?)
}
