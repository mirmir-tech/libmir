use mircuda::bf16;

use super::{read, upload};
use crate::{
    CudaBackend, CudaConfig, CudaOutputHeadPolicy, CudaPlanningPolicy, CudaTensor, Result,
    backend::output::{CudaBatchOutputHead, CudaOutputHeadTemplate},
    kernels::{BlockFp8LinearKernels, BlockFp8LinearSpec},
};

const N: usize = 256;
const K: usize = 384;
const ROWS: usize = 3;

/// With the 8-bit head opted in, a few-row decode bucket multiplies the same
/// block-scaled E4M3 weights as the one-row head, row by row.
#[test]
#[allow(clippy::cast_precision_loss)]
fn opted_in_batch_head_matches_the_single_row_head() -> Result<()> {
    let backend = CudaBackend::new(CudaConfig {
        planning: CudaPlanningPolicy {
            output_head: CudaOutputHeadPolicy::Fp8BlockVectorized,
            ..CudaPlanningPolicy::default()
        },
        ..CudaConfig::default()
    })?;
    let weights = (0..N * K)
        .map(|index| bf16::from_f32((((index / K + index % K) % 23) as f32 - 9.0) * 0.03))
        .collect::<Vec<_>>();
    let inputs = (0..ROWS * K)
        .map(|index| bf16::from_f32(((index % 13) as f32).mul_add(0.05, -0.3)))
        .collect::<Vec<_>>();
    let source = CudaTensor::from_bf16("lm_head".into(), vec![N, K], upload(&backend, &weights)?);
    let template = CudaOutputHeadTemplate::prepare(&backend, source.clone(), K, N)?;
    let mut batch = CudaBatchOutputHead::new(&backend, &template, ROWS)?;
    let mut output = backend.inner.pool.allocate::<bf16>(&backend.inner.stream, ROWS * N)?;
    batch.execute(&upload(&backend, &inputs)?, &mut output)?;
    let actual = read(&backend, &output)?;

    let kernels =
        BlockFp8LinearKernels::compile(&backend.inner.compiler, BlockFp8LinearSpec::new(K, N)?)?;
    let stream = &backend.inner.stream;
    let mut weight = backend.inner.pool.allocate::<u8>(stream, N * K)?;
    let mut scales = backend.inner.pool.allocate::<f32>(stream, N * (K / 128))?;
    let exact = source.as_bf16().ok_or(crate::Error::InvalidExecutionPlan("BF16 head"))?;
    kernels.quantize(stream, exact, &mut weight, &mut scales)?;
    for row in 0..ROWS {
        let mut single = backend.inner.pool.allocate::<bf16>(stream, N)?;
        let input = upload(&backend, &inputs[row * K..(row + 1) * K])?;
        kernels.project(stream, &input, &weight, &scales, &mut single)?;
        for (column, expected) in read(&backend, &single)?.iter().enumerate() {
            let value = actual[row * N + column].to_f32();
            let expected = expected.to_f32();
            assert!(
                (value - expected).abs() <= 1e-2 * expected.abs().max(1.0),
                "row {row} column {column}: {value} vs {expected}"
            );
        }
    }
    Ok(())
}
