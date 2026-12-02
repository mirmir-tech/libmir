//! Kimi Delta Attention's tensor shapes.

use crate::{
    semantic::{LinearAttentionKindSpec, LinearAttentionSpec},
    weights::binding::{AttentionProjectionRole, LinearAttentionTensorRole as Role},
};

/// The logical shape of a Kimi Delta Attention tensor; its query, key, value
/// and output projections bind as attention projections.
pub(super) fn tensor(
    linear: &LinearAttentionSpec,
    rank: usize,
    hidden: usize,
    tensor: Role,
) -> Option<Vec<usize>> {
    let key = linear.key_heads.checked_mul(linear.key_head_dim)?;
    let value = linear.value_heads.checked_mul(linear.value_head_dim)?;
    let kernel = linear.convolution_kernel_size;
    Some(match tensor {
        Role::QueryConvolution | Role::KeyConvolution => vec![key, kernel, 1],
        Role::ValueConvolution => vec![value, kernel, 1],
        // `A_log` is stored `[1, 1, heads, 1]`, broadcast over a token's heads.
        Role::DecayLog => vec![1, 1, linear.value_heads, 1],
        Role::TimeBias => vec![key],
        Role::DecayDown | Role::GateDown => vec![rank, hidden],
        Role::DecayUp => vec![key, rank],
        Role::GateUp => vec![value, rank],
        Role::BetaProjection => vec![linear.value_heads, hidden],
        Role::Norm => vec![linear.value_head_dim],
        Role::Convolution
        | Role::QkvProjection
        | Role::GateProjection
        | Role::AlphaProjection
        | Role::OutputProjection => return None,
    })
}

/// The query, key, value and output projections of a Kimi Delta Attention
/// layer; Gated `DeltaNet` fuses its own.
pub(super) fn projection(
    linear: &LinearAttentionSpec,
    hidden: usize,
    projection: AttentionProjectionRole,
) -> Option<Vec<usize>> {
    if !matches!(linear.kind, LinearAttentionKindSpec::KimiDelta { .. }) {
        return None;
    }
    let key = linear.key_heads.checked_mul(linear.key_head_dim)?;
    let value = linear.value_heads.checked_mul(linear.value_head_dim)?;
    Some(match projection {
        AttentionProjectionRole::Query | AttentionProjectionRole::Key => vec![key, hidden],
        AttentionProjectionRole::Value => vec![value, hidden],
        AttentionProjectionRole::Output => vec![hidden, value],
        AttentionProjectionRole::Qkv => return None,
    })
}
