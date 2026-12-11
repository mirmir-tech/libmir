use mircuda::{DeviceBuffer, ScaledFp8Scale, bf16};

use super::CudaBackend;
use crate::{
    CudaTensor, CudaTensorDType, CudaTensorSet, Error, Result,
    kernels::{
        DirectE5M2WeightOnlyTensorCoreLinear, DirectFp8Activation, DirectFp8BlockScales,
        DirectFp8BlockVector, DirectFp8CachedLinear, DirectFp8CublasLtLinear, DirectFp8Embedding,
        DirectFp8EmbeddingBatch, DirectFp8EmbeddingSpec, DirectFp8Format, DirectFp8Linear,
        DirectFp8Scale, DirectFp8Scales, DirectFp8Spec, DirectFp8TensorCoreLinear,
    },
};

mod blockwise;
mod candidate;
mod contract;
mod embedding;
pub(in crate::backend) use blockwise::{BlockwiseScratch, BlockwiseScratchKey};
use contract::{execution_contract, unsupported};
pub use embedding::DirectFp8EmbeddingLookup;
mod load;
mod norm_gate;
mod pack;
mod storage;
mod tuning;
use storage::{identity_scale, tensor};
#[cfg(test)]
mod tests;

#[derive(Clone, Debug)]
/// Validated model-owned direct E4M3 or E5M2 checkpoint tensors.
pub struct DirectFp8CheckpointWeight {
    weight: CudaTensor,
    scales: Option<CudaTensor>,
    input_scale: Option<CudaTensor>,
    bias: Option<CudaTensor>,
    input_features: usize,
    output_features: usize,
    format: DirectFp8Format,
    scale: DirectFp8Scale,
    inverse_scale: bool,
    activation: DirectFp8Activation,
}

/// What a direct FP8 plan compiles in beyond its geometry; it executes only
/// weights of the same layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::backend) struct DirectFp8Layout {
    format: DirectFp8Format,
    scale: DirectFp8Scale,
    inverse_scale: bool,
    activation: DirectFp8Activation,
    scale_dtype: Option<CudaTensorDType>,
    input_scale: bool,
    bias: bool,
}

#[derive(Clone, Debug)]
/// Prepared BF16-input projection retaining direct checkpoint tensors.
pub struct DirectFp8Bf16Linear {
    operation: Execution,
    stream: mircuda::Stream,
    spec: DirectFp8Spec,
    scale_dtype: Option<CudaTensorDType>,
    identity_scale: Option<DeviceBuffer<f32>>,
    has_bias: bool,
}

/// The portable or tuned candidates, the few-token block-scaled vector
/// product, or the blockwise prefill product.
#[derive(Clone, Debug)]
enum Execution {
    Candidate(candidate::Candidate),
    Vector(DirectFp8BlockVector),
    Blockwise(std::sync::Arc<blockwise::BlockwiseLinear>),
}

impl DirectFp8CheckpointWeight {
    pub(in crate::backend) fn layout(&self) -> DirectFp8Layout {
        DirectFp8Layout {
            format: self.format,
            scale: self.scale,
            inverse_scale: self.inverse_scale,
            activation: self.activation,
            scale_dtype: self.scales.as_ref().map(CudaTensor::dtype),
            input_scale: self.input_scale.is_some(),
            bias: self.bias.is_some(),
        }
    }

    pub fn prepare(&self, backend: &CudaBackend, tokens: usize) -> Result<DirectFp8Bf16Linear> {
        let spec = DirectFp8Spec::new_with_format(
            self.format,
            tokens,
            self.input_features,
            self.output_features,
            self.scale,
            self.inverse_scale,
            self.activation,
        )?;
        let tensor_core_scale = match self.scales.as_ref().map(CudaTensor::dtype) {
            Some(CudaTensorDType::F32) => Some(ScaledFp8Scale::F32),
            Some(CudaTensorDType::Bf16) => Some(ScaledFp8Scale::Bf16),
            _ => None,
        };
        let identity_scale = (self.scales.is_none()
            || (self.activation != DirectFp8Activation::StaticE4M3Tensor
                && self
                    .scales
                    .as_ref()
                    .is_some_and(|value| value.dtype() == CudaTensorDType::F32)))
        .then(|| identity_scale(backend))
        .transpose()?;
        let blockwise = (self.scales.is_some() && blockwise::admitted(backend, spec))
            .then(|| blockwise::BlockwiseLinear::prepare(backend, spec))
            .transpose()?;
        let vector = self.scales.is_some() && DirectFp8BlockVector::admitted(spec);
        let operation = match blockwise {
            Some(linear) => Execution::Blockwise(std::sync::Arc::new(linear)),
            None if vector => {
                Execution::Vector(DirectFp8BlockVector::compile(&backend.inner.compiler, spec)?)
            },
            None => Execution::Candidate(tuning::prepare(
                backend,
                self,
                spec,
                tensor_core_scale,
                identity_scale.as_ref(),
            )?),
        };
        Ok(DirectFp8Bf16Linear {
            operation,
            stream: backend.inner.stream.clone(),
            spec,
            scale_dtype: self.scales.as_ref().map(CudaTensor::dtype),
            identity_scale,
            has_bias: self.bias.is_some(),
        })
    }

    pub(crate) fn validate(&self, input: usize, output: usize) -> Result<()> {
        if self.input_features == input && self.output_features == output {
            Ok(())
        } else {
            Err(Error::InvalidLinearWeight {
                name: self.weight.name().into(),
                expected: [output, input],
                actual: self.weight.shape().to_vec(),
            })
        }
    }
}

impl DirectFp8CheckpointWeight {
    const fn format_name(&self) -> &'static str {
        match self.format {
            DirectFp8Format::E4M3 => "F8_E4M3",
            DirectFp8Format::E5M2 => "F8_E5M2",
        }
    }
}

impl DirectFp8Bf16Linear {
    pub fn execute(
        &self,
        input: &DeviceBuffer<bf16>,
        weight: &DirectFp8CheckpointWeight,
        output: &mut DeviceBuffer<bf16>,
    ) -> Result<()> {
        self.validate_weight(weight)?;
        match &self.operation {
            Execution::Candidate(candidate) => {
                candidate.execute(&self.stream, input, weight, self.identity_scale.as_ref(), output)
            },
            Execution::Vector(vector) => {
                let (weight_bytes, scales) = block_scaled(weight)?;
                let scales = match (scales.as_f32(), scales.as_bf16()) {
                    (Some(values), _) => DirectFp8BlockScales::F32(values),
                    (None, Some(values)) => DirectFp8BlockScales::Bf16(values),
                    (None, None) => {
                        return Err(Error::DTypeMismatch {
                            name: scales.name().into(),
                            expected: "BF16 or F32 block scales",
                        });
                    },
                };
                let bias = candidate::bias(weight)?;
                vector.execute(&self.stream, input, weight_bytes, scales, bias, output)
            },
            Execution::Blockwise(linear) => {
                let (weight_bytes, scales) = block_scaled(weight)?;
                linear.execute(&self.stream, input, weight_bytes, scales, output)
            },
        }
    }

    fn validate_weight(&self, weight: &DirectFp8CheckpointWeight) -> Result<()> {
        let compatible = self.spec.input_features == weight.input_features
            && self.spec.output_features == weight.output_features
            && self.spec.format == weight.format
            && self.spec.scale == weight.scale
            && self.spec.inverse_scale == weight.inverse_scale
            && self.spec.activation == weight.activation
            && self.scale_dtype == weight.scales.as_ref().map(CudaTensor::dtype)
            && (self.spec.activation == DirectFp8Activation::StaticE4M3Tensor)
                == weight.input_scale.is_some()
            && self.has_bias == weight.bias.is_some();
        if compatible {
            Ok(())
        } else {
            Err(Error::InvalidExecutionPlan(
                "direct FP8 plan and late-bound weight contract differ",
            ))
        }
    }
}

/// E4M3 codes and block scales of a block-scaled checkpoint weight.
fn block_scaled(weight: &DirectFp8CheckpointWeight) -> Result<(&DeviceBuffer<u8>, &CudaTensor)> {
    let codes = weight.weight.as_f8_e4m3().ok_or_else(|| Error::DTypeMismatch {
        name: weight.weight.name().into(),
        expected: "F8_E4M3",
    })?;
    let scales = weight
        .scales
        .as_ref()
        .ok_or(Error::InvalidExecutionPlan("block-scaled direct FP8 needs block scales"))?;
    Ok((codes, scales))
}
