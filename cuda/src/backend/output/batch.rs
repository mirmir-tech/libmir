use mircuda::{DeviceBuffer, Stream, bf16};

use super::{
    projection::OutputHeadWeight,
    vector::{BlockScaledOutputHead, BlockScaledOutputProjection},
    weight::CudaOutputHeadTemplate,
};
use crate::{
    Bf16Projection, CudaBackend, CudaTensor, DensePlanRequest, DenseRole, ExecutionPhase, Result,
};

/// Output projection prepared for one fixed decode bucket: exact BF16, or
/// the opted-in block-scaled E4M3 head for buckets of a few rows.
#[derive(Debug)]
pub struct CudaBatchOutputHead {
    projection: Projection,
    stream: Stream,
}

#[derive(Debug)]
enum Projection {
    Exact {
        projection: Bf16Projection,
        weight: CudaTensor,
    },
    Block(BlockScaledOutputProjection),
}

impl CudaBatchOutputHead {
    pub(crate) fn new(
        backend: &CudaBackend,
        template: &CudaOutputHeadTemplate,
        rows: usize,
    ) -> Result<Self> {
        let (input, output) = (template.input_features, template.output_features);
        let block = match &template.weight {
            OutputHeadWeight::Fp8BlockVectorized { weight, scales, .. } => {
                BlockScaledOutputHead::from_parts(weight.clone(), scales.clone(), input, output)
                    .prepare(backend, rows)?
            },
            _ => None,
        };
        let projection = match block {
            Some(block) => Projection::Block(block),
            None => Projection::Exact {
                projection: backend.prepare_bf16_projection(DensePlanRequest {
                    phase: ExecutionPhase::Decode,
                    role: DenseRole::OutputHead,
                    tokens: rows,
                    input_features: input,
                    output_features: output,
                })?,
                weight: template.exact.clone(),
            },
        };
        Ok(Self {
            projection,
            stream: backend.inner.stream.clone(),
        })
    }

    pub(crate) fn execute(
        &mut self,
        input: &DeviceBuffer<bf16>,
        output: &mut DeviceBuffer<bf16>,
    ) -> Result<()> {
        match &mut self.projection {
            Projection::Exact { projection, weight } => projection.execute(input, weight, output),
            Projection::Block(block) => block.execute(&self.stream, input, output),
        }
    }

    pub(crate) const fn stream(&self) -> &Stream {
        &self.stream
    }
}
