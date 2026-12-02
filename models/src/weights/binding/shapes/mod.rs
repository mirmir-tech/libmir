use super::{
    AttentionProjectionRole, ExpertProjectionRole, FeedForwardProjectionRole,
    LatentAttentionTensorRole, LatentProjectionRole, LayerTensorRole, LinearAttentionTensorRole,
    LogicalTensorRole, StateSpaceTensorRole,
};
use crate::semantic::{
    AttentionOutputSpec, DecoderLayerSpec, FeedForwardSpec, LinearAttentionKindSpec, MixerSpec,
    QkNormalization, SemanticModelSpec,
};

mod clamped;
mod feed_forward;
mod kimi;
mod latent;
mod per_layer;
mod prediction;
mod state_space;
mod transforms;

use feed_forward::{expert_width, routed, shared};
pub(in crate::weights::binding) use transforms::transforms;

pub(super) fn logical(
    spec: &SemanticModelSpec,
    role: &LogicalTensorRole,
    vision_projection: Option<[usize; 2]>,
) -> Option<Vec<usize>> {
    match role {
        LogicalTensorRole::Embedding => {
            Some(vec![spec.decoder.vocab_size, spec.decoder.hidden_size])
        },
        LogicalTensorRole::FinalNorm => Some(vec![spec.decoder.hidden_size]),
        LogicalTensorRole::Output => Some(vec![spec.decoder.vocab_size, spec.decoder.hidden_size]),
        LogicalTensorRole::VisionProjection => vision_projection.map(Vec::from),
        LogicalTensorRole::PerLayerEmbedding { tensor } => per_layer::embedding(spec, *tensor),
        LogicalTensorRole::Layer { index, tensor } => {
            layer(spec, spec.decoder.layers.get(*index)?, tensor)
        },
        LogicalTensorRole::Prediction { depth, tensor } => {
            prediction::logical(spec, *depth, tensor)
        },
        LogicalTensorRole::Auxiliary { .. } => None,
    }
}

/// Logical shape of a decoder- or prediction-layer tensor.
fn layer(
    spec: &SemanticModelSpec,
    layer: &DecoderLayerSpec,
    role: &LayerTensorRole,
) -> Option<Vec<usize>> {
    let hidden = spec.decoder.hidden_size;
    match role {
        LayerTensorRole::InputNorm
        | LayerTensorRole::PostAttentionNorm
        | LayerTensorRole::PreDenseNorm
        | LayerTensorRole::PostDenseNorm
        | LayerTensorRole::PreExpertNorm
        | LayerTensorRole::PostExpertNorm
        | LayerTensorRole::PostFeedForwardNorm
        | LayerTensorRole::RouterNormScale => Some(vec![hidden]),
        LayerTensorRole::RouterExpertScale => {
            routed(&layer.feed_forward).map(|routed| vec![routed.expert_count])
        },
        LayerTensorRole::LayerScale => Some(vec![1]),
        LayerTensorRole::PerLayerInput { tensor } => per_layer::input(spec, *tensor),
        LayerTensorRole::AttentionProjection { projection } => {
            if let MixerSpec::LinearAttention(linear) = &layer.mixer {
                return kimi::projection(linear, hidden, *projection);
            }
            let MixerSpec::SoftmaxAttention(attention) = &layer.mixer else {
                return latent::projection(&layer.mixer, hidden, *projection);
            };
            let query = attention.query_heads.checked_mul(attention.head_dim)?;
            let key_value = attention.key_value_heads.checked_mul(attention.head_dim)?;
            Some(match projection {
                AttentionProjectionRole::Query => vec![
                    if attention.output == AttentionOutputSpec::Gated {
                        query.checked_mul(2)?
                    } else {
                        query
                    },
                    hidden,
                ],
                AttentionProjectionRole::Key | AttentionProjectionRole::Value => {
                    vec![key_value, hidden]
                },
                AttentionProjectionRole::Qkv => {
                    vec![query.checked_add(key_value.checked_mul(2)?)?, hidden]
                },
                AttentionProjectionRole::Output => vec![hidden, query],
            })
        },
        LayerTensorRole::QueryNorm | LayerTensorRole::KeyNorm => {
            let MixerSpec::SoftmaxAttention(attention) = &layer.mixer else {
                return None;
            };
            // Norms across heads span the whole projection (`OLMo` 2).
            let heads = match (attention.qk_normalization, role) {
                (QkNormalization::QueryKeyRmsAcrossHeads, LayerTensorRole::QueryNorm) => {
                    attention.query_heads
                },
                (QkNormalization::QueryKeyRmsAcrossHeads, _) => attention.key_value_heads,
                _ => 1,
            };
            Some(vec![heads * attention.head_dim])
        },
        LayerTensorRole::AttentionSinks => {
            let MixerSpec::SoftmaxAttention(attention) = &layer.mixer else {
                return None;
            };
            Some(vec![attention.query_heads])
        },
        LayerTensorRole::LinearAttention { tensor } => {
            linear_attention(&layer.mixer, hidden, *tensor)
        },
        LayerTensorRole::Router => router(&layer.feed_forward, hidden),
        LayerTensorRole::FeedForwardProjection { projection } => {
            dense(&layer.feed_forward, hidden, *projection)
        },
        LayerTensorRole::ExpertProjection { expert, projection } => {
            experts(&layer.feed_forward, hidden, *expert, *projection)
        },
        LayerTensorRole::SharedExpertProjection { projection } => {
            shared_expert(&layer.feed_forward, hidden, *projection)
        },
        LayerTensorRole::SharedExpertOutputGate => shared_output_gate(&layer.feed_forward, hidden),
        LayerTensorRole::StateSpace { tensor } => state_space::mixer(&layer.mixer, hidden, *tensor),
        LayerTensorRole::RouterCorrectionBias => state_space::correction_bias(&layer.feed_forward),
        LayerTensorRole::LatentProjection { projection } => {
            state_space::latent(&layer.feed_forward, hidden, *projection)
        },
        LayerTensorRole::LatentAttention { tensor } => {
            latent::tensor(&layer.mixer, hidden, *tensor)
        },
        LayerTensorRole::Auxiliary { .. } => None,
    }
}

fn linear_attention(
    mixer: &MixerSpec,
    hidden: usize,
    tensor: LinearAttentionTensorRole,
) -> Option<Vec<usize>> {
    let MixerSpec::LinearAttention(linear) = mixer else {
        return None;
    };
    if let LinearAttentionKindSpec::KimiDelta { gate_rank } = linear.kind {
        return kimi::tensor(linear, gate_rank, hidden, tensor);
    }
    let key = linear.key_heads.checked_mul(linear.key_head_dim)?;
    let value = linear.value_heads.checked_mul(linear.value_head_dim)?;
    let mixed_width = key.checked_mul(2)?.checked_add(value)?;
    Some(match tensor {
        LinearAttentionTensorRole::DecayLog | LinearAttentionTensorRole::TimeBias => {
            vec![linear.value_heads]
        },
        LinearAttentionTensorRole::Convolution => {
            vec![mixed_width, linear.convolution_kernel_size, 1]
        },
        LinearAttentionTensorRole::QkvProjection => vec![mixed_width, hidden],
        LinearAttentionTensorRole::GateProjection => vec![value, hidden],
        LinearAttentionTensorRole::AlphaProjection | LinearAttentionTensorRole::BetaProjection => {
            vec![linear.value_heads, hidden]
        },
        LinearAttentionTensorRole::Norm => vec![linear.value_head_dim],
        LinearAttentionTensorRole::OutputProjection => vec![hidden, value],
        LinearAttentionTensorRole::QueryConvolution
        | LinearAttentionTensorRole::KeyConvolution
        | LinearAttentionTensorRole::ValueConvolution
        | LinearAttentionTensorRole::DecayDown
        | LinearAttentionTensorRole::DecayUp
        | LinearAttentionTensorRole::GateDown
        | LinearAttentionTensorRole::GateUp => return None,
    })
}

fn router(feed_forward: &FeedForwardSpec, hidden: usize) -> Option<Vec<usize>> {
    let routed = routed(feed_forward)?;
    Some(vec![routed.expert_count, hidden])
}

fn dense(
    feed_forward: &FeedForwardSpec,
    hidden: usize,
    projection: FeedForwardProjectionRole,
) -> Option<Vec<usize>> {
    let intermediate_size = match feed_forward {
        FeedForwardSpec::Dense { intermediate_size, .. } => *intermediate_size,
        FeedForwardSpec::DenseAndRouted { dense_intermediate_size, .. } => *dense_intermediate_size,
        FeedForwardSpec::Routed { .. }
        | FeedForwardSpec::LatentRouted { .. }
        | FeedForwardSpec::None => return None,
    };
    Some(match projection {
        FeedForwardProjectionRole::Gate | FeedForwardProjectionRole::Up => {
            vec![intermediate_size, hidden]
        },
        FeedForwardProjectionRole::Down => vec![hidden, intermediate_size],
    })
}

fn experts(
    feed_forward: &FeedForwardSpec,
    hidden: usize,
    expert: Option<usize>,
    projection: ExpertProjectionRole,
) -> Option<Vec<usize>> {
    let routed = routed(feed_forward)?;
    let width = expert_width(feed_forward, hidden);
    let output = match projection {
        ExpertProjectionRole::Gate | ExpertProjectionRole::Up => routed.intermediate_size,
        ExpertProjectionRole::GateUp => routed.intermediate_size.checked_mul(2)?,
        ExpertProjectionRole::Down => width,
    };
    let input = if projection == ExpertProjectionRole::Down {
        routed.intermediate_size
    } else {
        width
    };
    match expert {
        Some(index) if index < routed.expert_count => Some(vec![output, input]),
        Some(_) => None,
        None => Some(vec![routed.expert_count, output, input]),
    }
}

fn shared_expert(
    feed_forward: &FeedForwardSpec,
    hidden: usize,
    projection: FeedForwardProjectionRole,
) -> Option<Vec<usize>> {
    let shared = shared(feed_forward)?;
    Some(match projection {
        FeedForwardProjectionRole::Gate | FeedForwardProjectionRole::Up => {
            vec![shared.intermediate_size, hidden]
        },
        FeedForwardProjectionRole::Down => vec![hidden, shared.intermediate_size],
    })
}

fn shared_output_gate(feed_forward: &FeedForwardSpec, hidden: usize) -> Option<Vec<usize>> {
    shared(feed_forward)?.gated_output.then_some(vec![1, hidden])
}
