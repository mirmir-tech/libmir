//! Kimi Delta Attention layers between latent attention layers (Kimi
//! Linear): the linear mixer over a Gated `DeltaNet` state, then the layer's
//! dense or shared-routed feed-forward.

use architecture::cuda::CudaLayer;
use models::{
    layout::DecoderConfig,
    semantic::{DecoderLayerSpec, LinearAttentionSpec},
    weights::{HybridMixerBindings, MixedDecoderLayerBindings, TensorCatalog},
};

use super::{super::SharedRoutedLayerTemplate, required_norm};
use crate::{
    CudaAffineGatedDeltaMoeLayer, CudaBackend, CudaKimiDeltaLayer, CudaTensorSet, Error,
    KimiDeltaLayerConfig, Result,
    backend::{
        feed_forward::{self, LayerNormConfig},
        hybrid_layer::LinearMixer,
    },
};

pub(super) fn layer(
    backend: &CudaBackend,
    decoder: &DecoderConfig,
    (tensors, catalog): (&CudaTensorSet, &TensorCatalog),
    (spec, lowered, linear): (&DecoderLayerSpec, &CudaLayer, &LinearAttentionSpec),
    bindings: MixedDecoderLayerBindings<'_>,
) -> Result<SharedRoutedLayerTemplate> {
    let HybridMixerBindings::KimiDelta(mixer) = bindings.mixer else {
        return Err(Error::UnsupportedDecoderLayer(format!(
            "linear layer {} of a latent decoder is not Kimi Delta Attention",
            spec.index
        )));
    };
    let hidden = decoder.hidden_size;
    let feed_forward = feed_forward::load(
        backend,
        hidden,
        tensors,
        catalog,
        (&spec.feed_forward, &lowered.feed_forward),
        bindings.feed_forward,
    )?;
    let config = KimiDeltaLayerConfig::from_spec(hidden, linear, decoder.rms_norm_eps)?;
    let mixer = CudaKimiDeltaLayer::load(backend, tensors, mixer, config)?;
    CudaAffineGatedDeltaMoeLayer::compose(
        backend,
        LayerNormConfig {
            hidden_size: hidden,
            rms_norm_epsilon: config.rms_norm_epsilon,
            norm_weight_shift: 0.0,
        },
        LinearMixer::KimiDelta(Box::new(mixer)),
        feed_forward,
        required_norm(tensors, &bindings.input_norm.source, hidden)?,
        required_norm(tensors, &bindings.post_attention_norm.source, hidden)?,
    )
    .map(|layer| SharedRoutedLayerTemplate::Linear(Box::new(layer)))
}
