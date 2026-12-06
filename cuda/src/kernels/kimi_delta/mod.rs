//! Kimi Delta Attention (Kimi Linear): Gated `DeltaNet`'s delta rule with a
//! decay per key channel. Queries, keys and values share the Gated `DeltaNet`
//! convolution and normalization; these kernels interleave the three
//! projections for it, compute the gates, run the recurrence over one or many
//! sequences, and gate the normalized output.

pub use chunked::{KimiDeltaChunked, KimiDeltaChunkedInputs, KimiDeltaChunkedScratch};
use mircuda::{
    CompileOptions, Compiler, DeviceBuffer, LaunchConfig, Stream, TypedKernel, bf16, cuda_export,
    cuda_kernel_file,
};

use super::geometry::{narrow, product, require};
use crate::{Error, Result};

mod chunked;
mod recurrence;
#[cfg(all(test, target_os = "linux"))]
mod tests;

cuda_export!(
    InterleaveKernel = "libmir_cuda_kimi_delta_interleave_bf16"(
        query: &DeviceBuffer<bf16>, key: &DeviceBuffer<bf16>, value: &DeviceBuffer<bf16>,
        mixed: &mut DeviceBuffer<bf16>, tokens: u32, key_width: u32, value_width: u32,
    )
);

cuda_export!(
    GatesKernel = "libmir_cuda_kimi_delta_gates_bf16"(
        decay_projection: &DeviceBuffer<bf16>, beta: &DeviceBuffer<bf16>,
        a_log: &DeviceBuffer<f32>, dt_bias: &DeviceBuffer<f32>, decay: &mut DeviceBuffer<f32>,
        update: &mut DeviceBuffer<f32>, tokens: u32, heads: u32, key_dim: u32,
    )
);

cuda_export!(
    RecurrenceKernel = "libmir_cuda_kimi_delta_recurrence_bf16"(
        query: &DeviceBuffer<bf16>, key: &DeviceBuffer<bf16>, value: &DeviceBuffer<bf16>,
        decay: &DeviceBuffer<f32>, update: &DeviceBuffer<f32>, state: &mut DeviceBuffer<f32>,
        output: &mut DeviceBuffer<bf16>, rows: u32, tokens: u32, heads: u32, key_dim: u32,
        value_dim: u32,
    )
);

cuda_export!(
    RecurrenceTiledKernel = "libmir_cuda_kimi_delta_recurrence_tiled_2_bf16"(
        query: &DeviceBuffer<bf16>, key: &DeviceBuffer<bf16>, value: &DeviceBuffer<bf16>,
        decay: &DeviceBuffer<f32>, update: &DeviceBuffer<f32>, state: &mut DeviceBuffer<f32>,
        output: &mut DeviceBuffer<bf16>, rows: u32, tokens: u32, heads: u32, key_dim: u32,
        value_dim: u32,
    )
);

cuda_export!(
    NormGateKernel = "libmir_cuda_kimi_delta_norm_gate_bf16"(
        input: &DeviceBuffer<bf16>, gate: &DeviceBuffer<bf16>, weight: &DeviceBuffer<bf16>,
        output: &mut DeviceBuffer<bf16>, rows: u32, columns: u32, epsilon: f32,
    )
);

/// Warps of one recurrence block.
const RECURRENCE_WARPS: usize = 4;
/// Value columns of one warp of the tiled (prefill) recurrence.
const PREFILL_COLUMNS: usize = 2;
const WARP_SIZE: usize = 32;
const MAX_KEY_DIM: usize = 256;
const ELEMENTWISE_THREADS: u32 = 256;
const QKV_KEY_COPIES: usize = 2;

/// Head geometry of one Kimi Delta Attention layer.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct KimiDeltaSpec {
    pub heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
}

impl KimiDeltaSpec {
    /// Key channels of every token: the width of its decay.
    pub fn channels(self) -> Result<usize> {
        product(self.heads, self.key_dim)
    }

    /// Recurrent state values of one sequence.
    pub fn state_elements(self) -> Result<usize> {
        product(product(self.heads, self.value_dim)?, self.key_dim)
    }
}

/// The per-token inputs of the recurrence, `[rows · tokens, heads, dim]`.
#[derive(Clone, Copy, Debug)]
pub struct KimiDeltaRecurrenceInputs<'a> {
    pub query: &'a DeviceBuffer<bf16>,
    pub key: &'a DeviceBuffer<bf16>,
    pub value: &'a DeviceBuffer<bf16>,
    /// `exp(g)` of every key channel, `[rows · tokens, heads, key_dim]`.
    pub decay: &'a DeviceBuffer<f32>,
    /// `β` of every head, `[rows · tokens, heads]`.
    pub update: &'a DeviceBuffer<f32>,
}

/// The gate inputs of `tokens` tokens and the layer's gate constants.
#[derive(Clone, Copy, Debug)]
pub struct KimiDeltaGateInputs<'a> {
    /// `f_b(f_a(x))`, `[tokens, heads · key_dim]`.
    pub decay_projection: &'a DeviceBuffer<bf16>,
    /// `b_proj(x)`, `[tokens, heads]`.
    pub beta: &'a DeviceBuffer<bf16>,
    /// `A_log`, one per head.
    pub a_log: &'a DeviceBuffer<f32>,
    /// `dt_bias`, one per key channel.
    pub dt_bias: &'a DeviceBuffer<f32>,
}

#[derive(Clone, Debug)]
pub struct KimiDeltaKernels {
    interleave: TypedKernel<InterleaveKernel>,
    gates: TypedKernel<GatesKernel>,
    /// One value column per warp: decode, where rows supply the warps.
    recurrence: TypedKernel<RecurrenceKernel>,
    /// Two value columns per warp, sharing every token's loads: prefill.
    recurrence_tiled: TypedKernel<RecurrenceTiledKernel>,
    norm_gate: TypedKernel<NormGateKernel>,
    spec: KimiDeltaSpec,
}

impl KimiDeltaKernels {
    pub fn compile(compiler: &Compiler, spec: KimiDeltaSpec) -> Result<Self> {
        if spec.heads == 0
            || spec.key_dim == 0
            || !spec.key_dim.is_multiple_of(WARP_SIZE)
            || spec.key_dim > MAX_KEY_DIM
            || spec.value_dim == 0
        {
            return Err(Error::InvalidDecoderKernel("invalid Kimi Delta Attention geometry"));
        }
        let source = cuda_kernel_file!("../../../kernels/kimi_delta_bf16.cu");
        let module = compiler.compile(source, &CompileOptions::default())?;
        Ok(Self {
            interleave: module.kernel()?,
            gates: module.kernel()?,
            recurrence: module.kernel()?,
            recurrence_tiled: module.kernel()?,
            norm_gate: module.kernel()?,
            spec,
        })
    }

    #[must_use]
    pub const fn spec(&self) -> KimiDeltaSpec {
        self.spec
    }

    /// Writes `[tokens, query | key | value]` rows, the convolution's input.
    pub fn interleave(
        &self,
        stream: &Stream,
        [query, key, value]: [&DeviceBuffer<bf16>; 3],
        mixed: &mut DeviceBuffer<bf16>,
        tokens: usize,
    ) -> Result<()> {
        if tokens == 0 {
            return Err(Error::InvalidDecoderKernel("empty Kimi Delta interleave"));
        }
        let key_width = self.spec.channels()?;
        let value_width = product(self.spec.heads, self.spec.value_dim)?;
        let keys = product(tokens, key_width)?;
        let values = product(tokens, value_width)?;
        require("Kimi Delta query projection", keys, query.len())?;
        require("Kimi Delta key projection", keys, key.len())?;
        require("Kimi Delta value projection", values, value.len())?;
        let row_width = product(QKV_KEY_COPIES, key_width)?
            .checked_add(value_width)
            .ok_or(Error::InvalidDecoderKernel("Kimi Delta interleave row overflow"))?;
        let elements = product(tokens, row_width)?;
        require("Kimi Delta mixed projection", elements, mixed.len())?;
        Ok(self.interleave.launch(
            stream,
            LaunchConfig::for_elements(elements, ELEMENTWISE_THREADS)?,
            (
                query,
                key,
                value,
                mixed,
                narrow(tokens)?,
                narrow(key_width)?,
                narrow(value_width)?,
            ),
        )?)
    }

    /// The decay of every key channel and the update of every head.
    pub fn gates(
        &self,
        stream: &Stream,
        inputs: KimiDeltaGateInputs<'_>,
        decay: &mut DeviceBuffer<f32>,
        update: &mut DeviceBuffer<f32>,
        tokens: usize,
    ) -> Result<()> {
        if tokens == 0 {
            return Err(Error::InvalidDecoderKernel("empty Kimi Delta gates"));
        }
        let channels = self.spec.channels()?;
        let decays = product(tokens, channels)?;
        let heads = product(tokens, self.spec.heads)?;
        require("Kimi Delta decay projection", decays, inputs.decay_projection.len())?;
        require("Kimi Delta beta", heads, inputs.beta.len())?;
        require("Kimi Delta A log", self.spec.heads, inputs.a_log.len())?;
        require("Kimi Delta time bias", channels, inputs.dt_bias.len())?;
        require("Kimi Delta decay", decays, decay.len())?;
        require("Kimi Delta update", heads, update.len())?;
        Ok(self.gates.launch(
            stream,
            LaunchConfig::for_elements(decays, ELEMENTWISE_THREADS)?,
            (
                inputs.decay_projection,
                inputs.beta,
                inputs.a_log,
                inputs.dt_bias,
                decay,
                update,
                narrow(tokens)?,
                narrow(self.spec.heads)?,
                narrow(self.spec.key_dim)?,
            ),
        )?)
    }
}
