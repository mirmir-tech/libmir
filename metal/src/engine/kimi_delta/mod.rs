//! Kimi Delta Attention (Kimi Linear): Gated `DeltaNet`'s delta rule with a
//! decay per key channel rather than per head.
//!
//! Queries, keys and values pass through their own depthwise convolutions
//! (`SiLU`), which run here as one convolution over their concatenation, so
//! the layer keeps [`GatedDeltaState`]'s convolution history and recurrent
//! state. The decay `exp(-exp(A_log[h]) · softplus(f_b(f_a(x)) + dt_bias))`
//! comes from a low-rank projection, the update `sigmoid(b_proj(x))` from one
//! per head, and the output is `RMSNorm(o) · sigmoid(g_b(g_a(x)))`.

mod load;

use crate::engine::{
    Array, Dtype, Error, GatedDeltaState, NormWeight, Result, Stream, binding::BoundLinear,
};

#[derive(Debug)]
pub struct KimiDeltaLayer {
    heads: i32,
    head_dim: i32,
    rms_norm_eps: f32,
    query: BoundLinear,
    key: BoundLinear,
    value: BoundLinear,
    output: BoundLinear,
    /// The query, key and value convolutions stacked `[3 · H · D, K, 1]`.
    convolution: Array,
    decay_down: BoundLinear,
    decay_up: BoundLinear,
    beta: BoundLinear,
    gate_down: BoundLinear,
    gate_up: BoundLinear,
    norm: NormWeight,
    /// One per head, flattened.
    a_log: Array,
    /// One per key channel.
    dt_bias: Array,
}

impl KimiDeltaLayer {
    /// The layer's output for `input` `[B, T, hidden]`, advancing `state`.
    pub fn forward(
        &self,
        input: &Array,
        state: &mut GatedDeltaState,
        stream: &Stream,
    ) -> Result<Array> {
        let shape = input.shape()?;
        let (batch, sequence) = match shape.as_slice() {
            [batch, sequence, _] => (*batch, *sequence),
            _ => return Err(Error::InvalidModel("Kimi Delta input must be [B, T, hidden]".into())),
        };
        let width = self.heads.checked_mul(self.head_dim).ok_or(Error::ShapeOverflow)?;
        let heads_shape = [batch, sequence, self.heads, self.head_dim];
        let projections = [
            self.query.forward(input, stream)?,
            self.key.forward(input, stream)?,
            self.value.forward(input, stream)?,
        ];
        let mixed =
            Array::concatenate(&[&projections[0], &projections[1], &projections[2]], 2, stream)?;
        let mixed = state.convolve_silu(&mixed, &self.convolution, stream)?;
        let part = |index: usize| -> Result<Array> {
            let width = usize::try_from(width)?;
            let (batch, sequence) = (usize::try_from(batch)?, usize::try_from(sequence)?);
            mixed
                .slice(&[0, 0, index * width], &[batch, sequence, (index + 1) * width], stream)?
                .reshape(&heads_shape, stream)
        };
        let (query, key, value) = (part(0)?, part(1)?, part(2)?);
        let (query, key) = normalize(&query, &key, self.head_dim, stream)?;
        let alpha = self
            .decay_up
            .forward(&self.decay_down.forward(input, stream)?, stream)?
            .reshape(&heads_shape, stream)?;
        let decay = Array::from_native(stream.kernels().kimi_delta_gates(
            stream.native(),
            [alpha.native(), self.a_log.native(), self.dt_bias.native()],
        )?)?;
        let beta = self.beta.forward(input, stream)?;
        let update = Array::from_native(stream.native().graph().sigmoid(beta.native())?)?
            .astype(Dtype::Float32, stream)?;
        let recurrent = state.update_decayed([&query, &key, &value], [&decay, &update], stream)?;
        let gate = self
            .gate_up
            .forward(&self.gate_down.forward(input, stream)?, stream)?
            .reshape(&heads_shape, stream)?;
        let gate = Array::from_native(stream.native().graph().sigmoid(gate.native())?)?;
        let normalized = self.norm.apply(&recurrent, self.rms_norm_eps, stream)?;
        let gated =
            normalized.multiply(&gate, stream)?.reshape(&[batch, sequence, width], stream)?;
        self.output.forward(&gated, stream)
    }
}

const NORMALIZE_EPSILON: f32 = 1.0e-6;

/// Unit-RMS queries and keys scaled by `Dk^-1/2` (queries twice), as Gated
/// `DeltaNet` normalizes them.
fn normalize(query: &Array, key: &Array, head_dim: i32, stream: &Stream) -> Result<(Array, Array)> {
    let inverse = f32::from(u16::try_from(head_dim)?).sqrt().recip();
    Ok((
        query
            .rms_norm_unit(NORMALIZE_EPSILON, stream)?
            .multiply_scalar(inverse * inverse, stream)?,
        key.rms_norm_unit(NORMALIZE_EPSILON, stream)?.multiply_scalar(inverse, stream)?,
    ))
}
