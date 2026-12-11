//! Linear attention on Metal and CUDA alike: Gated `DeltaNet` beside softmax
//! attention (Qwen3-Next, Qwen3.5) and Kimi Delta Attention between latent
//! attention layers (Kimi Linear), each only where its runtime loads it, and
//! Kimi Delta Attention only in the geometry its kernels take.

use std::result::Result as StdResult;

use models::semantic::{DecoderLayerSpec, LinearAttentionKindSpec, LinearAttentionSpec, MixerSpec};

use crate::{ArchitectureError, Result, Unlowerable};

/// Lanes per SIMD group: each backend's Kimi Delta kernel spreads a key row
/// over one SIMD group, so head width must be a multiple of this alignment.
pub const KIMI_DELTA_HEAD_DIM_ALIGNMENT: usize = 32;
/// The widest key channel row a delta kernel lane set holds: eight slots of
/// 32 lanes.
pub const KIMI_DELTA_MAX_HEAD_DIM: usize = 256;

/// Refuses a Kimi Delta Attention layer the kernels cannot run.
pub fn kimi_delta_kernel(spec: &LinearAttentionSpec) -> StdResult<(), Unlowerable> {
    let LinearAttentionKindSpec::KimiDelta { .. } = spec.kind else {
        return Ok(());
    };
    let dim = spec.key_head_dim;
    let supported = spec.key_heads == spec.value_heads
        && spec.key_head_dim == spec.value_head_dim
        && dim > 0
        && dim.is_multiple_of(KIMI_DELTA_HEAD_DIM_ALIGNMENT)
        && dim <= KIMI_DELTA_MAX_HEAD_DIM;
    if supported {
        Ok(())
    } else {
        Err(Unlowerable::KimiDeltaGeometry {
            key_heads: spec.key_heads,
            value_heads: spec.value_heads,
            key_head_dim: spec.key_head_dim,
            value_head_dim: spec.value_head_dim,
        })
    }
}

/// Refuses linear attention beside mixers no runtime loads it with:
/// Gated `DeltaNet` between latent layers, Kimi Delta Attention without them.
pub fn linear_neighbours(layers: &[DecoderLayerSpec]) -> Result<()> {
    let latent = layers.iter().any(|layer| matches!(layer.mixer, MixerSpec::LatentAttention(_)));
    let refusal = layers.iter().find_map(|layer| {
        let MixerSpec::LinearAttention(linear) = &layer.mixer else {
            return None;
        };
        let feature = match linear.kind {
            LinearAttentionKindSpec::GatedDelta if latent => Unlowerable::GatedDeltaBesideLatent,
            LinearAttentionKindSpec::KimiDelta { .. } if !latent => {
                Unlowerable::KimiDeltaWithoutLatent
            },
            LinearAttentionKindSpec::GatedDelta | LinearAttentionKindSpec::KimiDelta { .. } => {
                return None;
            },
        };
        Some(ArchitectureError::Unlowerable { layer: Some(layer.index), feature })
    });
    refusal.map_or(Ok(()), Err)
}
