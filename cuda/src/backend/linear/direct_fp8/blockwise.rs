//! Prefill of `128 x 128` block-scaled E4M3 projections on tensor cores:
//! activations are quantized per `1 x 128` run of a row and the product is
//! one group of the blockwise grouped E4M3 plan, the way FP8 releases are
//! meant to run (DeepSeek-style per-token-group activation scales).

use std::sync::Mutex;

use mircuda::{
    DeviceBuffer, VARIABLE_GROUPED_FP8_SCALE_BLOCK as BLOCK, VariableGroupedFp8Operands,
    VariableGroupedFp8Plan, VariableGroupedFp8Spec, bf16,
};

use super::{
    CudaBackend, CudaTensor, DirectFp8Activation, DirectFp8Format, DirectFp8Scale, DirectFp8Spec,
    Error, Result,
};
use crate::{
    backend::scratch_pool::SharedScratch,
    kernels::{Float8ExpertActivations, Float8Rows},
};

/// Fewest tokens worth a tensor-core product over the portable kernel.
const MIN_TOKENS: usize = 8;

/// Quantized activations of one `(tokens, input)` shape, shared by every
/// blockwise projection that reads it.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(in crate::backend) struct BlockwiseScratchKey {
    tokens: usize,
    input: usize,
}

#[derive(Debug)]
pub(in crate::backend) struct BlockwiseScratch {
    values: DeviceBuffer<u8>,
    scales: DeviceBuffer<f32>,
}

#[derive(Debug)]
struct State {
    plan: VariableGroupedFp8Plan,
    /// Widened BF16 checkpoint scales; unused for F32 scales.
    weight_scales: DeviceBuffer<f32>,
}

#[derive(Debug)]
pub(super) struct BlockwiseLinear {
    state: Mutex<State>,
    rows: DeviceBuffer<u32>,
    offsets: DeviceBuffer<u32>,
    activations: Float8ExpertActivations,
    scratch: SharedScratch<BlockwiseScratch>,
    spec: DirectFp8Spec,
}

/// Whether `spec` is an E4M3 projection in whole `128 x 128` tiles with
/// enough tokens. Block-scaled releases (HF `quant_method: fp8`, as
/// `DeepSeek` defined it) quantize activations dynamically per `1 x 128`
/// group, so weight-only BF16 activations, as libmir reads those
/// checkpoints for decode, are admitted too.
pub(super) fn admitted(backend: &CudaBackend, spec: DirectFp8Spec) -> bool {
    let tiles = matches!(
        spec.scale,
        DirectFp8Scale::BlockGrid {
            output_block_size: BLOCK,
            input_block_size: BLOCK,
            ..
        }
    );
    backend.inner.device.compute_capability.0 == 12
        && tiles
        && spec.format == DirectFp8Format::E4M3
        && matches!(
            spec.activation,
            DirectFp8Activation::Bf16 | DirectFp8Activation::DynamicE4M3Token
        )
        && !spec.inverse_scale
        && spec.tokens >= MIN_TOKENS
        && spec.input_features.is_multiple_of(BLOCK)
        && spec.output_features.is_multiple_of(BLOCK)
}

impl BlockwiseLinear {
    pub(super) fn prepare(backend: &CudaBackend, spec: DirectFp8Spec) -> Result<Self> {
        let inner = &backend.inner;
        let (tokens, input, output) = (spec.tokens, spec.input_features, spec.output_features);
        let plan = VariableGroupedFp8Plan::new(
            &inner.context,
            &inner.stream,
            VariableGroupedFp8Spec::new(1, tokens, output, input, tokens)?,
        )?;
        let key = BlockwiseScratchKey { tokens, input };
        let scratch = inner.direct_fp8_blockwise_scratch.acquire(key, || {
            Ok(BlockwiseScratch {
                values: inner.pool.allocate(&inner.stream, tokens * input)?,
                scales: inner.pool.allocate(&inner.stream, tokens * (input / BLOCK))?,
            })
        })?;
        let upload = |value: u32| -> Result<DeviceBuffer<u32>> {
            let mut host = inner.context.allocate_pinned::<u32>(1)?;
            host.copy_from_slice(&[value])?;
            let mut device = inner.pool.allocate::<u32>(&inner.stream, 1)?;
            inner.stream.copy_to_device(&mut host, &mut device)?;
            inner.stream.synchronize()?;
            Ok(device)
        };
        Ok(Self {
            state: Mutex::new(State {
                plan,
                weight_scales: inner
                    .pool
                    .allocate(&inner.stream, (output / BLOCK) * (input / BLOCK))?,
            }),
            rows: upload(u32::try_from(tokens)?)?,
            offsets: upload(0)?,
            activations: Float8ExpertActivations::compile(&inner.compiler)?,
            scratch,
            spec,
        })
    }

    // Both guards are held to the last launch; the lint cannot see it.
    #[allow(clippy::significant_drop_tightening)]
    pub(super) fn execute(
        &self,
        stream: &mircuda::Stream,
        input: &DeviceBuffer<bf16>,
        weight: &DeviceBuffer<u8>,
        scales: &CudaTensor,
        output: &mut DeviceBuffer<bf16>,
    ) -> Result<()> {
        let spec = self.spec;
        let mut scratch = self.scratch.lock()?;
        let BlockwiseScratch { values, scales: input_scales } = &mut *scratch;
        let mut state = self
            .state
            .lock()
            .map_err(|_| Error::InvalidExecutionPlan("blockwise FP8 plan lock is poisoned"))?;
        let State { plan, weight_scales: widened } = &mut *state;
        self.activations.quantize_rows(
            stream,
            input,
            &mut Float8Rows { values, scales: input_scales },
            (spec.tokens, spec.input_features),
        )?;
        let weight_scales = if let Some(f32_scales) = scales.as_f32() {
            f32_scales
        } else {
            let bf16_scales = scales.as_bf16().ok_or_else(|| Error::DTypeMismatch {
                name: scales.name().into(),
                expected: "BF16 or F32 block scales",
            })?;
            let count = widened.len();
            self.activations.widen_scales(stream, bf16_scales, widened, count)?;
            &*widened
        };
        Ok(plan.execute(
            stream,
            &mut VariableGroupedFp8Operands {
                input: values,
                input_scales,
                weights: weight,
                weight_scales,
                rows: &self.rows,
                offsets: &self.offsets,
                output,
            },
        )?)
    }
}
