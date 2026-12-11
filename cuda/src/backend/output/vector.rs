//! The opted-in 8-bit output head of a BF16 checkpoint for few-row decode
//! buckets: one block-scaled E4M3 copy (one F32 scale per 128 columns of a
//! row) shared by every bucket, each multiplying it with the few-token
//! vector product.

use mircuda::{DeviceBuffer, Stream, bf16};

use crate::{
    CudaBackend, CudaTensor, OutputHeadExecution, OutputHeadPlanRequest, Result,
    kernels::{
        BlockFp8LinearKernels, BlockFp8LinearSpec, DirectFp8Activation, DirectFp8BlockScales,
        DirectFp8BlockVector, DirectFp8Format, DirectFp8Scale, DirectFp8Spec,
    },
};

/// Columns sharing one scale of the block-scaled head.
const SCALE_COLUMNS: usize = 128;

/// Block-scaled E4M3 copy of an output head.
#[derive(Clone, Debug)]
pub struct BlockScaledOutputHead {
    weight: DeviceBuffer<u8>,
    scales: DeviceBuffer<f32>,
    input_features: usize,
    output_features: usize,
}

/// One few-row bucket's product over a [`BlockScaledOutputHead`].
#[derive(Debug)]
pub struct BlockScaledOutputProjection {
    vector: DirectFp8BlockVector,
    head: BlockScaledOutputHead,
}

impl BlockScaledOutputHead {
    pub(super) const fn from_parts(
        weight: DeviceBuffer<u8>,
        scales: DeviceBuffer<f32>,
        input_features: usize,
        output_features: usize,
    ) -> Self {
        Self {
            weight,
            scales,
            input_features,
            output_features,
        }
    }

    /// Quantizes a BF16 head when the deployment opted into the 8-bit head.
    pub fn opted_in(
        backend: &CudaBackend,
        source: &CudaTensor,
        input_features: usize,
        output_features: usize,
    ) -> Result<Option<Self>> {
        let plan = backend
            .execution_planner()
            .plan_output_head(OutputHeadPlanRequest { input_features, output_features })?;
        let Some(exact) = source.as_bf16() else {
            return Ok(None);
        };
        if plan.execution() != OutputHeadExecution::Fp8BlockVectorized {
            return Ok(None);
        }
        let spec = BlockFp8LinearSpec::new(input_features, output_features)?;
        let inner = &backend.inner;
        let mut weight = inner.pool.allocate::<u8>(&inner.stream, spec.weight_elements()?)?;
        let mut scales = inner.pool.allocate::<f32>(&inner.stream, spec.scale_elements()?)?;
        BlockFp8LinearKernels::compile(&inner.compiler, spec)?
            .quantize(&inner.stream, exact, &mut weight, &mut scales)?;
        tracing::debug!(input_features, output_features, "prepared opted-in 8-bit output head");
        Ok(Some(Self::from_parts(weight, scales, input_features, output_features)))
    }

    /// The product for `rows` rows, when the few-token vector product takes
    /// that many.
    pub fn prepare(
        &self,
        backend: &CudaBackend,
        rows: usize,
    ) -> Result<Option<BlockScaledOutputProjection>> {
        let spec = DirectFp8Spec::new_with_format(
            DirectFp8Format::E4M3,
            rows,
            self.input_features,
            self.output_features,
            DirectFp8Scale::BlockGrid {
                output_groups: self.output_features,
                input_groups: self.input_features.div_ceil(SCALE_COLUMNS),
                output_block_size: 1,
                input_block_size: SCALE_COLUMNS,
            },
            false,
            DirectFp8Activation::Bf16,
        )?;
        if !DirectFp8BlockVector::admitted(spec) {
            return Ok(None);
        }
        Ok(Some(BlockScaledOutputProjection {
            vector: DirectFp8BlockVector::compile(&backend.inner.compiler, spec)?,
            head: self.clone(),
        }))
    }
}

impl BlockScaledOutputProjection {
    pub fn execute(
        &self,
        stream: &Stream,
        input: &DeviceBuffer<bf16>,
        output: &mut DeviceBuffer<bf16>,
    ) -> Result<()> {
        let head = &self.head;
        self.vector.execute(
            stream,
            input,
            &head.weight,
            DirectFp8BlockScales::F32(&head.scales),
            None,
            output,
        )
    }
}
