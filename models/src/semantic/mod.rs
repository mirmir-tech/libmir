mod attention;
mod compile;
mod feed_forward;
mod model;
mod rotary;
mod route;
mod sidecar;
mod streams;
mod validation;

pub use attention::{
    AttentionOutputSpec, AttentionSpec, AttentionWindow, KeyIndexerSpec, KeyValueRelation,
    LatentAttentionSpec, LinearAttentionKindSpec, LinearAttentionSpec, MixerSpec,
    PositionEncodingSpec, QkNormalization, QueryTemperature, RopeScalingSpec, RotaryAlgorithm,
    RotaryLayoutSpec, RotaryPairingSpec, RotarySpec, StateSpaceSpec, StateSpaceStateDTypeSpec,
};
pub use feed_forward::{
    ActivationSpec, ExpertGroupLimit, FeedForwardSpec, RoutedExpertsSpec, RouterNormalization,
    SharedExpertSpec,
};
pub use model::{
    BlockLayoutSpec, DecoderLayerSpec, DecoderSpec, LayerBlockPosition, LayerCacheShape,
    NormPlacement, NormalizationKind, NormalizationSpec, PerLayerInputSpec, SemanticModelSpec,
};
pub use route::RoutedExpert;
pub use streams::{HyperConnectionsSpec, NgramEmbeddingSpec};

use crate::{
    error::Result,
    layout::{DecoderConfig, ModelLayout},
    weights::TensorCatalog,
};

impl SemanticModelSpec {
    pub fn discover(decoder: &DecoderConfig, tensors: &TensorCatalog) -> Result<Self> {
        let spec = compile::compile(decoder, tensors)?;
        validation::validate(&spec)?;
        Ok(spec)
    }

    pub fn from_layout(
        layout: &ModelLayout,
        decoder: &DecoderConfig,
        tensors: &TensorCatalog,
    ) -> Result<Self> {
        layout
            .model_spec_path
            .as_deref()
            .map_or_else(|| Self::discover(decoder, tensors), sidecar::read)
    }

    pub fn to_toml(&self) -> Result<String> {
        validation::validate(self)?;
        Ok(toml::to_string_pretty(self)?)
    }
}

#[cfg(test)]
mod tests;
