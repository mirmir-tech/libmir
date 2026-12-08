//! Dense (BF16) experts of multi-head latent attention decoders, Kimi Linear's
//! with Kimi Delta Attention between latent layers, which CUDA routes through
//! its shared-routed stack.

use models::{
    execution::DecoderExecutionContract,
    semantic::{ActivationSpec, DecoderLayerSpec, FeedForwardSpec, MixerSpec, RouterNormalization},
    weights::{
        ExpertProjectionRole, MixedFeedForwardBindings, RoutedExpertBindings, TensorStorage,
    },
};

/// Every layer is latent attention, or linear attention between latent
/// layers, with a dense feed-forward, or routed `SwiGLU` experts plus shared
/// experts whose projections are all dense.
pub(super) fn supported(contract: &DecoderExecutionContract) -> bool {
    let layers = &contract.semantic.decoder.layers;
    layers.iter().any(|layer| matches!(layer.mixer, MixerSpec::LatentAttention(_)))
        && layers.iter().all(|layer| layer_supported(contract, layer))
}

fn layer_supported(contract: &DecoderExecutionContract, layer: &DecoderLayerSpec) -> bool {
    if !matches!(layer.mixer, MixerSpec::LatentAttention(_) | MixerSpec::LinearAttention(_)) {
        return false;
    }
    let FeedForwardSpec::Routed { routed, shared: Some(shared) } = &layer.feed_forward else {
        return matches!(layer.feed_forward, FeedForwardSpec::Dense { .. });
    };
    let routing = matches!(
        routed.router_normalization,
        RouterNormalization::SoftmaxTopK
            | RouterNormalization::SoftmaxProbabilityTopK
            | RouterNormalization::SigmoidBiasedTopK
    );
    matches!(routed.activation, ActivationSpec::SwiGlu)
        && matches!(shared.activation, ActivationSpec::SwiGlu)
        && routing
        && feed_forward(contract, layer.index).is_some_and(|bindings| {
            matches!(
                bindings,
                MixedFeedForwardBindings::SharedRouted(routed) if dense(routed.routed)
            )
        })
}

/// A latent layer's feed-forward bindings, or a linear layer's.
fn feed_forward(
    contract: &DecoderExecutionContract,
    index: usize,
) -> Option<MixedFeedForwardBindings<'_>> {
    contract
        .bindings
        .latent_decoder_layer(index)
        .map(|layer| layer.feed_forward)
        .or_else(|_| contract.bindings.mixed_decoder_layer(index).map(|layer| layer.feed_forward))
        .ok()
}

fn dense(bindings: RoutedExpertBindings<'_>) -> bool {
    let projections = match bindings {
        RoutedExpertBindings::InterleavedGateUp { gate_up, down } => vec![gate_up, down],
        RoutedExpertBindings::SeparateGateUp { gate, up, down } => vec![gate, up, down],
        RoutedExpertBindings::Individual { .. } => {
            let roles =
                [ExpertProjectionRole::Gate, ExpertProjectionRole::Up, ExpertProjectionRole::Down];
            if roles.iter().any(|role| bindings.individual(*role).is_empty()) {
                return false;
            }
            roles.into_iter().flat_map(|role| bindings.individual(role)).collect()
        },
        RoutedExpertBindings::UngatedStacked { .. } => return false,
    };
    projections
        .iter()
        .all(|binding| matches!(binding.storage, TensorStorage::Dense { .. }))
}
