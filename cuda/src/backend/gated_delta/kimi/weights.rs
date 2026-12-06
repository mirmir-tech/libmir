//! Kimi Delta Attention's weights: projections in any checkpoint format, the
//! three convolutions stacked as Gated `DeltaNet`'s one, and FP32 gate
//! constants.

use mircuda::{DeviceBuffer, bf16};
use models::weights::KimiDeltaBindings;

use super::{super::layer::weights::next_layer_identity, KimiDeltaLayerConfig};
use crate::{
    CudaBackend, CudaTensor, CudaTensorSet, Error, Result,
    backend::linear::CheckpointProjectionWeight,
};

/// The query, key and value projections: one stacked BF16 weight that
/// projects `[q | k | v]` rows at once, or three of any format.
#[derive(Clone, Debug)]
pub(in crate::backend) enum KimiDeltaProjections {
    Stacked(Box<CheckpointProjectionWeight>),
    Separate(Box<[CheckpointProjectionWeight; 3]>),
}

#[derive(Clone, Debug)]
pub struct KimiDeltaLayerWeights {
    pub(in crate::backend) projections: KimiDeltaProjections,
    pub(in crate::backend) output: CheckpointProjectionWeight,
    pub(in crate::backend) decay_down: CheckpointProjectionWeight,
    pub(in crate::backend) decay_up: CheckpointProjectionWeight,
    pub(in crate::backend) beta: CheckpointProjectionWeight,
    pub(in crate::backend) gate_down: CheckpointProjectionWeight,
    pub(in crate::backend) gate_up: CheckpointProjectionWeight,
    /// `[3 · heads · dim, kernel]`: the query, key and value convolutions.
    pub(in crate::backend) convolution: DeviceBuffer<bf16>,
    /// `[value_dim]` output `RMSNorm` weight.
    pub(in crate::backend) norm: DeviceBuffer<bf16>,
    /// `A_log`, one per head.
    pub(in crate::backend) a_log: DeviceBuffer<f32>,
    /// `dt_bias`, one per key channel.
    pub(in crate::backend) dt_bias: DeviceBuffer<f32>,
    /// Distinguishes this layer's packed batch states from every other
    /// layer's.
    pub(in crate::backend) identity: u64,
}

impl KimiDeltaLayerWeights {
    pub(in crate::backend) fn load(
        backend: &CudaBackend,
        tensors: &CudaTensorSet,
        bindings: KimiDeltaBindings<'_>,
        config: KimiDeltaLayerConfig,
    ) -> Result<Self> {
        let projection =
            |binding| CheckpointProjectionWeight::load_binding_prepared(backend, tensors, binding);
        let (hidden, width, rank) = (config.hidden_size, config.width()?, config.gate_rank);
        let separate =
            [projection(bindings.query)?, projection(bindings.key)?, projection(bindings.value)?];
        for weight in &separate {
            weight.affine_format(1, hidden, width)?;
        }
        let weights = Self {
            projections: stack_dense(backend, &separate)?.map_or_else(
                || KimiDeltaProjections::Separate(Box::new(separate)),
                |stacked| KimiDeltaProjections::Stacked(Box::new(stacked)),
            ),
            output: projection(bindings.output)?,
            decay_down: projection(bindings.decay_down)?,
            decay_up: projection(bindings.decay_up)?,
            beta: projection(bindings.beta)?,
            gate_down: projection(bindings.gate_down)?,
            gate_up: projection(bindings.gate_up)?,
            convolution: convolution(backend, tensors, bindings, config)?,
            norm: bf16_vector(tensor(tensors, &bindings.norm.source)?, config.head_dim)?,
            a_log: f32_vector(backend, tensor(tensors, &bindings.decay_log.source)?, config.heads)?,
            dt_bias: f32_vector(backend, tensor(tensors, &bindings.time_bias.source)?, width)?,
            identity: next_layer_identity(),
        };
        weights.output.affine_format(1, width, hidden)?;
        weights.decay_down.affine_format(1, hidden, rank)?;
        weights.decay_up.affine_format(1, rank, width)?;
        weights.beta.affine_format(1, hidden, config.heads)?;
        weights.gate_down.affine_format(1, hidden, rank)?;
        weights.gate_up.affine_format(1, rank, width)?;
        Ok(weights)
    }
}

fn tensor<'a>(tensors: &'a CudaTensorSet, name: &str) -> Result<&'a CudaTensor> {
    tensors.get(name).ok_or_else(|| Error::MissingTensor(name.into()))
}

/// Dense BF16 projections stacked by output rows, so one GEMM writes the
/// `[q | k | v]` rows the convolution reads; `None` for any other storage.
fn stack_dense(
    backend: &CudaBackend,
    weights: &[CheckpointProjectionWeight; 3],
) -> Result<Option<CheckpointProjectionWeight>> {
    let Some(dense) = weights
        .iter()
        .map(CheckpointProjectionWeight::dense_bf16)
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    let buffers = dense
        .iter()
        .map(|tensor| tensor.as_bf16().ok_or(Error::InvalidExecutionPlan("missing BF16 weight")))
        .collect::<Result<Vec<_>>>()?;
    let ([_, columns], [_, key_columns], [_, value_columns]) =
        (dense[0].shape(), dense[1].shape(), dense[2].shape())
    else {
        return Ok(None);
    };
    if key_columns != columns || value_columns != columns {
        return Ok(None);
    }
    let rows = dense
        .iter()
        .try_fold(0_usize, |total, tensor| total.checked_add(tensor.shape()[0]))
        .ok_or(Error::InvalidExecutionPlan("stacked Kimi Delta rows overflow"))?;
    let elements = buffers.iter().map(|buffer| buffer.len()).sum::<usize>();
    if rows.checked_mul(*columns) != Some(elements) || rows == 0 {
        return Err(Error::InvalidExecutionPlan("stacked Kimi Delta storage shape mismatch"));
    }
    let stream = &backend.inner.stream;
    let mut stacked = backend.inner.pool.allocate(stream, elements)?;
    let mut offset = 0;
    for buffer in buffers {
        stream.copy_device_range(buffer, 0..buffer.len(), &mut stacked, offset)?;
        offset += buffer.len();
    }
    let name = dense.iter().map(|tensor| tensor.name()).collect::<Vec<_>>().join("+");
    Ok(Some(CheckpointProjectionWeight::Dense(CudaTensor::from_bf16(
        name,
        vec![rows, *columns],
        stacked,
    ))))
}

/// The query, key and value depthwise convolutions, each `[channels, 1, K]`
/// (Hugging Face), `[channels, K, 1]` (MLX) or `[channels, K]`, stacked into
/// one `[3 · channels, K]` weight.
fn convolution(
    backend: &CudaBackend,
    tensors: &CudaTensorSet,
    bindings: KimiDeltaBindings<'_>,
    config: KimiDeltaLayerConfig,
) -> Result<DeviceBuffer<bf16>> {
    let (channels, kernel) = (config.width()?, config.convolution_kernel_size);
    let sources =
        [bindings.query_convolution, bindings.key_convolution, bindings.value_convolution];
    let stream = &backend.inner.stream;
    let per = channels
        .checked_mul(kernel)
        .ok_or(Error::InvalidDecoderKernel("Kimi Delta convolution overflow"))?;
    let mut stacked = backend.inner.pool.allocate(stream, 3 * per)?;
    for (index, binding) in sources.into_iter().enumerate() {
        let weight = tensor(tensors, &binding.source)?;
        let shaped = matches!(weight.shape(), [c, 1, k] | [c, k, 1] | [c, k] if *c == channels && *k == kernel);
        let buffer =
            weight.as_bf16().filter(|buffer| shaped && buffer.len() == per).ok_or_else(|| {
                Error::InvalidQuantizedTensor {
                    name: binding.source.clone(),
                    expected: vec![channels, 1, kernel],
                    actual: weight.shape().to_vec(),
                }
            })?;
        stream.copy_device_range(buffer, 0..per, &mut stacked, index * per)?;
    }
    Ok(stacked)
}

fn bf16_vector(tensor: &CudaTensor, elements: usize) -> Result<DeviceBuffer<bf16>> {
    tensor
        .as_bf16()
        .filter(|buffer| buffer.len() == elements)
        .cloned()
        .ok_or_else(|| Error::InvalidQuantizedTensor {
            name: tensor.name().into(),
            expected: vec![elements],
            actual: tensor.shape().to_vec(),
        })
}

/// A gate constant as FP32 on the device, whether stored as FP32 or BF16
/// (`A_log` may be `[1, 1, heads, 1]`).
const BF16_OR_F32_DTYPE: &str = "BF16 or F32";

fn f32_vector(
    backend: &CudaBackend,
    tensor: &CudaTensor,
    elements: usize,
) -> Result<DeviceBuffer<f32>> {
    let mismatch = || Error::InvalidQuantizedTensor {
        name: tensor.name().into(),
        expected: vec![elements],
        actual: tensor.shape().to_vec(),
    };
    let shape_elements = tensor
        .shape()
        .iter()
        .try_fold(1_usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(mismatch)?;
    if shape_elements != elements {
        return Err(mismatch());
    }
    if let Some(buffer) = tensor.as_f32() {
        if buffer.len() != elements {
            return Err(mismatch());
        }
        return Ok(buffer.clone());
    }
    let device = tensor.as_bf16().ok_or_else(|| Error::DTypeMismatch {
        name: tensor.name().into(),
        expected: BF16_OR_F32_DTYPE,
    })?;
    if device.len() != elements {
        return Err(mismatch());
    }
    let stream = &backend.inner.stream;
    let mut host = backend.inner.context.allocate_pinned::<bf16>(elements)?;
    stream.copy_to_host(device, &mut host)?;
    stream.synchronize()?;
    let widened = host.to_vec()?.into_iter().map(bf16::to_f32).collect::<Vec<_>>();
    let mut staging = backend.inner.context.allocate_pinned::<f32>(elements)?;
    staging.copy_from_slice(&widened)?;
    let mut buffer = backend.inner.pool.allocate(stream, elements)?;
    stream.copy_to_device(&mut staging, &mut buffer)?;
    stream.synchronize()?;
    Ok(buffer)
}
