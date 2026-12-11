//! FP8 projections quantized again to MLX's 8-bit affine format (Qwen3.6's
//! official FP8 release: E4M3 with a 128 × 128 grid of multiplier scales,
//! dynamic activations).
//!
//! The direct FP8 kernel runs one matrix, not a gathered bank, and reads it
//! once per token, which bounds prefill near a hundred tokens a second;
//! dequantized to BF16 the weights would double the checkpoint's memory. So
//! each matrix is dequantized on the device and quantized again to 8-bit
//! affine, which `qmm` and `gather_qmm` read: about the FP8 checkpoint's
//! size, with a rounding step far finer than E4M3's own.

use models::weights::{
    Float8ActivationScale, Float8Format, Float8ScaleGranularity, Float8ScaleMode, TensorBinding,
    TensorStorage,
};

use super::{invalid, matrix_shape, require, scale};
use crate::engine::{
    Array, Dtype, Error, ModelTensors, QuantizedArrays, QuantizedLinear, Result, Stream,
};

/// MLX affine group the experts are quantized to.
const GROUP_SIZE: i32 = 64;
const BITS: i32 = 8;
/// Experts quantized per evaluation, bounding the dequantized transients.
const EXPERTS_PER_EVALUATION: usize = 16;

/// Whether `binding` is an expert projection this bank reads: E4M3 with
/// multiplier scales and no static activation scale or bias.
#[must_use]
pub(in crate::engine::binding::projection) fn bankable(binding: &TensorBinding) -> bool {
    matches!(
        &binding.storage,
        TensorStorage::Float8 { format, scale: Some(_), input_scale: None, bias: None }
            if format.format == Float8Format::E4M3
                && format.scale_mode == Float8ScaleMode::Multiplier
                && format.activation_scale != Float8ActivationScale::StaticTensor
                && scale::valid(*format, true)
    )
}

/// One FP8 projection as 8-bit affine, for the bindings the direct kernel
/// would otherwise run: E4M3 bank storage, untransformed, whose input
/// splits into affine groups. Unscaled-activation matrices without a block
/// grid keep their exact BF16 expansion.
pub(in crate::engine::binding::projection) fn affine(
    tensors: &ModelTensors,
    binding: &TensorBinding,
    stream: &Stream,
) -> Result<Option<QuantizedLinear>> {
    let TensorStorage::Float8 { format, .. } = &binding.storage else {
        return Ok(None);
    };
    let expanded = format.activation_scale == Float8ActivationScale::None
        && !matches!(format.scale_granularity, Float8ScaleGranularity::BlockGrid { .. });
    let [_, input] = matrix_shape(binding)?;
    if expanded
        || !binding.transforms.is_empty()
        || !bankable(binding)
        || !input.is_multiple_of(usize::try_from(GROUP_SIZE)?)
    {
        return Ok(None);
    }
    let arrays = expert(tensors, binding, stream)?;
    stream.eval_many(&[&arrays.weight, &arrays.scales, &arrays.biases])?;
    Ok(Some(QuantizedLinear::from_quantized(arrays, GROUP_SIZE, BITS)))
}

pub(in crate::engine::binding::projection) fn individual_bank(
    tensors: &ModelTensors,
    bindings: &[&TensorBinding],
    stream: &Stream,
) -> Result<QuantizedLinear> {
    let Some(first) = bindings.first() else {
        return Err(Error::InvalidQuantization("FP8 expert bank is empty".into()));
    };
    let mut experts = Vec::with_capacity(bindings.len());
    for chunk in bindings.chunks(EXPERTS_PER_EVALUATION) {
        let quantized = chunk
            .iter()
            .map(|binding| {
                if binding.logical_shape != first.logical_shape {
                    return Err(invalid(binding, "expert matrix geometry differs within bank"));
                }
                expert(tensors, binding, stream)
            })
            .collect::<Result<Vec<_>>>()?;
        let pending = quantized
            .iter()
            .flat_map(|arrays| [&arrays.weight, &arrays.scales, &arrays.biases])
            .collect::<Vec<_>>();
        stream.eval_many(&pending)?;
        experts.extend(quantized);
    }
    let stack = |part: fn(&QuantizedArrays) -> &Array| -> Result<Array> {
        let parts = experts.iter().map(|arrays| part(arrays).native()).collect::<Vec<_>>();
        let stacked = Array::from_native(stream.native().graph().stack(&parts, 0)?)?;
        stacked.async_eval(stream)?;
        Ok(stacked)
    };
    let weight = stack(|arrays| &arrays.weight)?;
    let scales = stack(|arrays| &arrays.scales)?;
    let biases = stack(|arrays| &arrays.biases)?;
    Ok(QuantizedLinear::from_quantized(
        QuantizedArrays::new(weight, scales, biases, GROUP_SIZE, BITS)?,
        GROUP_SIZE,
        BITS,
    ))
}

/// One E4M3 weight times its scales, quantized to 8-bit affine.
fn expert(
    tensors: &ModelTensors,
    binding: &TensorBinding,
    stream: &Stream,
) -> Result<QuantizedArrays> {
    if !bankable(binding) {
        return Err(invalid(binding, "does not match the Metal FP8 expert bank contract"));
    }
    let TensorStorage::Float8 { format, scale: Some(scale_name), .. } = &binding.storage else {
        return Err(invalid(binding, "requires a weight scale"));
    };
    let [output, input] = matrix_shape(binding)?;
    // Taken, so the stacked bank is the experts' only resident copy.
    let weight = tensors.take(&binding.source)?;
    require(&weight, Dtype::Uint8, &[output, input], binding, "weight")?;
    let prepared =
        scale::prepare(Some(tensors.take(scale_name)?), *format, output, input, binding, stream)?;
    let graph = stream.native().graph();
    let decoded = Array::from_native(graph.from_fp8(weight.native(), mirtal::DType::Float32)?)?;
    let scales = match prepared.geometry {
        scale::Geometry::Tensor => prepared.array,
        scale::Geometry::OutputChannel => {
            prepared.array.reshape(&[i32::try_from(output)?, 1], stream)?
        },
        scale::Geometry::BlockGrid { output_block, input_block, .. } => {
            // `[output_groups, input_groups]` to one scale per weight, cut to
            // the matrix where the last blocks are partial.
            let rows = graph.repeat(prepared.array.native(), i32::try_from(output_block)?, 0)?;
            let grid = graph.repeat(&rows, i32::try_from(input_block)?, 1)?;
            Array::from_native(grid)?.slice(&[0, 0], &[output, input], stream)?
        },
    };
    decoded
        .multiply(&scales, stream)?
        .astype(Dtype::Bfloat16, stream)?
        .quantize(GROUP_SIZE, BITS, stream)
}
