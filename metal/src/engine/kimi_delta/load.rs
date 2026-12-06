use models::{semantic::LinearAttentionSpec, weights::KimiDeltaBindings};

use super::KimiDeltaLayer;
use crate::engine::{
    Array, Dtype, Error, ModelTensors, NormWeight, Result, Stream, binding::BoundLinear,
};

impl KimiDeltaLayer {
    pub fn load(
        tensors: &ModelTensors,
        bindings: KimiDeltaBindings<'_>,
        spec: &LinearAttentionSpec,
        rms_norm_eps: f64,
        stream: &Stream,
    ) -> Result<Self> {
        if spec.key_heads != spec.value_heads || spec.key_head_dim != spec.value_head_dim {
            return Err(Error::InvalidModel(
                "Kimi Delta Attention needs equal key and value heads".into(),
            ));
        }
        let heads = i32::try_from(spec.value_heads)?;
        let convolution = Array::concatenate(
            &[
                &convolution(tensors, &bindings.query_convolution.source, spec, stream)?,
                &convolution(tensors, &bindings.key_convolution.source, spec, stream)?,
                &convolution(tensors, &bindings.value_convolution.source, spec, stream)?,
            ],
            0,
            stream,
        )?;
        let a_log = tensors.get(&bindings.decay_log.source)?.reshape(&[heads], stream)?;
        Ok(Self {
            heads,
            head_dim: i32::try_from(spec.value_head_dim)?,
            rms_norm_eps: rms_norm_eps.to_string().parse()?,
            query: BoundLinear::load(tensors, bindings.query, stream)?,
            key: BoundLinear::load(tensors, bindings.key, stream)?,
            value: BoundLinear::load(tensors, bindings.value, stream)?,
            output: BoundLinear::load(tensors, bindings.output, stream)?,
            convolution,
            decay_down: BoundLinear::load(tensors, bindings.decay_down, stream)?,
            decay_up: BoundLinear::load(tensors, bindings.decay_up, stream)?,
            beta: BoundLinear::load(tensors, bindings.beta, stream)?,
            gate_down: BoundLinear::load(tensors, bindings.gate_down, stream)?,
            gate_up: BoundLinear::load(tensors, bindings.gate_up, stream)?,
            norm: NormWeight::load_name(tensors, &bindings.norm.source)?,
            a_log: a_log.astype(Dtype::Float32, stream)?,
            dt_bias: tensors.get(&bindings.time_bias.source)?.astype(Dtype::Float32, stream)?,
        })
    }
}

/// A depthwise convolution `[channels, K, 1]` from Hugging Face's
/// `[channels, 1, K]` or MLX's `[channels, K, 1]`.
fn convolution(
    tensors: &ModelTensors,
    source: &str,
    spec: &LinearAttentionSpec,
    stream: &Stream,
) -> Result<Array> {
    let channels = i32::try_from(spec.value_heads * spec.value_head_dim)?;
    let kernel = i32::try_from(spec.convolution_kernel_size)?;
    let weight = tensors.get(source)?;
    match weight.shape()?.as_slice() {
        [_, 1, taps] if *taps == kernel => weight.reshape(&[channels, kernel, 1], stream),
        [_, taps, 1] if *taps == kernel => Ok(weight),
        _ => Err(Error::InvalidModel(format!(
            "{source} is not a [{channels}, {kernel}] convolution"
        ))),
    }
}
