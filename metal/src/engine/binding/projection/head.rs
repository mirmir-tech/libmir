//! A decoder's output head (`lm_head`), optionally quantized to 8 bits.

use models::weights::{DenseDType, TensorBinding, TensorStorage};

use super::BoundLinear;
use crate::{
    MetalOutputHead,
    engine::{Dtype, ModelTensors, QuantizedLinear, Result, Stream},
};

/// MLX affine group and width of an 8-bit head.
const GROUP_SIZE: i32 = 64;
const BITS: i32 = 8;

impl BoundLinear {
    /// The output head as the configuration asks: an 8-bit policy quantizes
    /// an untransformed BF16 or F16 head whose input splits into groups;
    /// any other head loads as stored.
    pub(in crate::engine) fn load_output_head(
        tensors: &ModelTensors,
        binding: &TensorBinding,
        stream: &Stream,
    ) -> Result<Self> {
        let TensorStorage::Dense {
            dtype: DenseDType::Bf16 | DenseDType::F16,
            bias,
        } = &binding.storage
        else {
            return Self::load(tensors, binding, stream);
        };
        let input = binding.shape.last().copied().unwrap_or_default();
        if stream.config().output_head != MetalOutputHead::Affine8
            || !binding.transforms.is_empty()
            || binding.shape.len() != 2
            || !input.is_multiple_of(usize::try_from(GROUP_SIZE)?)
        {
            return Self::load(tensors, binding, stream);
        }
        // Taken, so the quantized head is the only resident copy.
        let arrays = tensors
            .take(&binding.source)?
            .astype(Dtype::Bfloat16, stream)?
            .quantize(GROUP_SIZE, BITS, stream)?;
        stream.eval_many(&[&arrays.weight, &arrays.scales, &arrays.biases])?;
        let bias = bias.as_deref().map(|name| tensors.get(name)).transpose()?;
        Ok(Self::Affine(
            QuantizedLinear::from_quantized(arrays, GROUP_SIZE, BITS).with_bias(bias),
        ))
    }
}
