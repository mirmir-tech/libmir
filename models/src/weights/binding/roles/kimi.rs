//! Kimi Delta Attention's tensors, under `self_attn.` beside the query,
//! key, value and output projections they share with softmax attention.

use super::{LayerTensorRole, LinearAttentionTensorRole as Role};

/// The Kimi Delta Attention role of a layer tensor: its Hugging Face name
/// or its MLX conversion's (`q_conv.conv.weight` for `q_conv1d.weight`).
pub(super) fn kimi_delta(suffix: &str) -> Option<LayerTensorRole> {
    let tensor = match suffix.strip_prefix("self_attn.")? {
        "q_conv1d.weight" | "q_conv.conv.weight" => Role::QueryConvolution,
        "k_conv1d.weight" | "k_conv.conv.weight" => Role::KeyConvolution,
        "v_conv1d.weight" | "v_conv.conv.weight" => Role::ValueConvolution,
        "A_log" => Role::DecayLog,
        "dt_bias" => Role::TimeBias,
        "f_a_proj.weight" => Role::DecayDown,
        "f_b_proj.weight" => Role::DecayUp,
        "b_proj.weight" => Role::BetaProjection,
        "g_a_proj.weight" => Role::GateDown,
        "g_b_proj.weight" => Role::GateUp,
        "o_norm.weight" => Role::Norm,
        _ => return None,
    };
    Some(LayerTensorRole::LinearAttention { tensor })
}
