use mircuda::{DeviceBuffer, DeviceElement, bf16};

use super::super::*;
use crate::CudaConfig;

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

const BLOCK: usize = 128;
const REPEATS: usize = 200;
/// Bytes of distinct weights cycled through, well beyond the L2 cache.
const ROTATION_BYTES: usize = 256 << 20;
/// `(output, input)` of the block-scaled projections one Qwen3.6-35B-A3B
/// decode step reads.
const SHAPES: [(usize, usize); 5] =
    [(8192, 2048), (4096, 2048), (2048, 4096), (512, 2048), (2048, 512)];

/// Bandwidth of one-token block-scaled E4M3 projections.
#[test]
#[ignore = "decode bandwidth measurement"]
#[allow(clippy::cast_precision_loss, clippy::print_stderr)]
fn block_scaled_decode_bandwidth() -> TestResult {
    let backend = CudaBackend::new(CudaConfig::default())?;
    for (output, input) in SHAPES {
        let codes: Vec<u8> =
            (0..output * input).map(|index| [0x38, 0xb8, 0x40, 0x30][index % 4]).collect();
        let copies = ROTATION_BYTES.div_ceil(output * input);
        let weights = (0..copies)
            .map(|_| weight(&backend, &codes, output, input))
            .collect::<Result<Vec<_>>>()?;
        let weight = &weights[0];
        let operation = weight.prepare(&backend, 1)?;
        let values = copy(&backend, &vec![bf16::from_f32(0.5); input])?;
        let mut result: DeviceBuffer<bf16> =
            backend.pool().allocate_zeroed(backend.stream(), output)?;
        operation.execute(&values, weight, &mut result)?;
        let started = backend.context().create_event(true)?;
        let completed = backend.context().create_event(true)?;
        started.record(backend.stream())?;
        for repeat in 0..REPEATS {
            operation.execute(&values, &weights[repeat % copies], &mut result)?;
        }
        completed.record(backend.stream())?;
        completed.synchronize()?;
        let micros = started.elapsed_ms(&completed)? * 1_000.0 / REPEATS as f32;
        let bytes = (output * input + output * input / BLOCK / BLOCK * 2) as f32;
        eprintln!(
            "{output:>5}x{input:<5} {micros:7.1} us {:6.1} GB/s ({:?})",
            bytes / micros / 1_000.0,
            operation.operation
        );
    }
    Ok(())
}

fn weight(
    backend: &CudaBackend,
    codes: &[u8],
    output: usize,
    input: usize,
) -> Result<DirectFp8CheckpointWeight> {
    let (output_groups, input_groups) = (output / BLOCK, input / BLOCK);
    Ok(DirectFp8CheckpointWeight {
        weight: CudaTensor::from_f8_e4m3(
            "weight".into(),
            vec![output, input],
            copy(backend, codes)?,
        ),
        scales: Some(CudaTensor::from_bf16(
            "scales".into(),
            vec![output_groups, input_groups],
            copy(backend, &vec![bf16::from_f32(0.01); output_groups * input_groups])?,
        )),
        input_scale: None,
        bias: None,
        input_features: input,
        output_features: output,
        format: DirectFp8Format::E4M3,
        scale: DirectFp8Scale::BlockGrid {
            output_groups,
            input_groups,
            output_block_size: BLOCK,
            input_block_size: BLOCK,
        },
        inverse_scale: false,
        activation: DirectFp8Activation::Bf16,
    })
}

fn copy<T: DeviceElement>(backend: &CudaBackend, values: &[T]) -> Result<DeviceBuffer<T>> {
    let mut host = backend.context().allocate_pinned(values.len())?;
    host.copy_from_slice(values)?;
    let mut device = backend.pool().allocate(backend.stream(), values.len())?;
    backend.stream().copy_to_device(&mut host, &mut device)?;
    Ok(device)
}
