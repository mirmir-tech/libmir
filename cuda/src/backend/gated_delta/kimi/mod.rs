//! Kimi Delta Attention (Kimi Linear): Gated `DeltaNet`'s delta rule with a
//! decay per key channel.
//!
//! Queries, keys and values pass through their own depthwise convolutions
//! (`SiLU`), which run as Gated `DeltaNet`'s one convolution over their
//! concatenation, so the layer keeps [`CudaGatedDeltaState`]'s convolution
//! history and recurrent state, its checkpoints and packed batches. The
//! decay `exp(-exp(A_log[h]) · softplus(f_b(f_a(x)) + dt_bias))` comes from a
//! low-rank projection, the update `sigmoid(b_proj(x))` from one per head,
//! and the output is `RMSNorm(o) · sigmoid(g_b(g_a(x)))`.

mod batch;
mod execution;
mod project;
mod ragged;
mod recur;
mod scratch;
#[cfg(all(test, target_os = "linux"))]
mod tests;
mod weights;

pub use execution::CudaKimiDeltaExecution;
use models::{
    semantic::{LinearAttentionKindSpec, LinearAttentionSpec},
    weights::KimiDeltaBindings,
};
pub(in crate::backend) use scratch::{KimiDeltaScratch, KimiDeltaScratchKey};
pub use weights::KimiDeltaLayerWeights;

use super::{CudaGatedDeltaState, GatedDeltaStateConfig};
use crate::{CudaBackend, CudaTensorSet, Error, Result, kernels::KimiDeltaSpec};

const HEAD_DIM_ALIGNMENT: usize = 32;
const MAX_HEAD_DIM: usize = 256;
const MIN_CONVOLUTION_KERNEL: usize = 2;

/// Geometry of one Kimi Delta Attention layer: equal query, key and value
/// heads of one width.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KimiDeltaLayerConfig {
    pub hidden_size: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub convolution_kernel_size: usize,
    /// Rank of the low-rank decay and output gate projections.
    pub gate_rank: usize,
    /// Epsilon of the output `RMSNorm`.
    pub rms_norm_epsilon: f32,
}

impl KimiDeltaLayerConfig {
    pub fn from_spec(
        hidden_size: usize,
        spec: &LinearAttentionSpec,
        rms_norm_epsilon: f64,
    ) -> Result<Self> {
        let LinearAttentionKindSpec::KimiDelta { gate_rank } = spec.kind else {
            return Err(Error::UnsupportedDecoderLayer(
                "a Gated DeltaNet layer is not Kimi Delta Attention".into(),
            ));
        };
        #[allow(clippy::cast_possible_truncation)]
        let config = Self {
            hidden_size,
            heads: spec.value_heads,
            head_dim: spec.value_head_dim,
            convolution_kernel_size: spec.convolution_kernel_size,
            gate_rank,
            rms_norm_epsilon: rms_norm_epsilon as f32,
        };
        let shared = spec.key_heads == spec.value_heads && spec.key_head_dim == spec.value_head_dim;
        if !shared {
            return Err(Error::UnsupportedDecoderLayer(
                "Kimi Delta Attention needs equal key and value heads".into(),
            ));
        }
        config.validate()?;
        Ok(config)
    }

    /// Channels of one token's queries, keys or values.
    pub fn width(self) -> Result<usize> {
        self.heads
            .checked_mul(self.head_dim)
            .ok_or(Error::InvalidDecoderKernel("Kimi Delta width overflow"))
    }

    #[must_use]
    pub const fn kernels(self) -> KimiDeltaSpec {
        KimiDeltaSpec {
            heads: self.heads,
            key_dim: self.head_dim,
            value_dim: self.head_dim,
        }
    }

    /// The Gated `DeltaNet` state the layer keeps.
    #[must_use]
    pub const fn state(self) -> GatedDeltaStateConfig {
        GatedDeltaStateConfig {
            key_heads: self.heads,
            value_heads: self.heads,
            key_dim: self.head_dim,
            value_dim: self.head_dim,
            convolution_kernel_size: self.convolution_kernel_size,
        }
    }

    fn validate(self) -> Result<()> {
        if self.hidden_size == 0
            || self.heads == 0
            || self.head_dim == 0
            || !self.head_dim.is_multiple_of(HEAD_DIM_ALIGNMENT)
            || self.head_dim > MAX_HEAD_DIM
            || self.convolution_kernel_size < MIN_CONVOLUTION_KERNEL
            || self.gate_rank == 0
            || !self.rms_norm_epsilon.is_finite()
            || self.rms_norm_epsilon < 0.0
        {
            return Err(Error::InvalidDecoderKernel("invalid Kimi Delta Attention layer config"));
        }
        self.width().map(|_| ())
    }
}

#[derive(Clone, Debug)]
pub struct CudaKimiDeltaLayer {
    backend: CudaBackend,
    config: KimiDeltaLayerConfig,
    weights: KimiDeltaLayerWeights,
}

impl CudaKimiDeltaLayer {
    pub fn load(
        backend: &CudaBackend,
        tensors: &CudaTensorSet,
        bindings: KimiDeltaBindings<'_>,
        config: KimiDeltaLayerConfig,
    ) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            backend: backend.clone(),
            config,
            weights: KimiDeltaLayerWeights::load(backend, tensors, bindings, config)?,
        })
    }

    #[must_use]
    pub const fn config(&self) -> KimiDeltaLayerConfig {
        self.config
    }

    pub fn prepare(&self, tokens: usize) -> Result<CudaKimiDeltaExecution> {
        CudaKimiDeltaExecution::new(&self.backend, self.config, &self.weights, tokens)
    }

    pub fn prepare_state(&self) -> Result<CudaGatedDeltaState> {
        self.backend.prepare_gated_delta_state(self.config.state())
    }
}
