//! Qwen4's elements no backend runs yet: refused on Metal and CUDA alike
//! until their kernels land.

use models::semantic::{LinearAttentionKindSpec, MixerSpec, SemanticModelSpec};

use crate::{ArchitectureError, Result, Unlowerable};

/// Refuses hyper-connections, n-gram embeddings, indexed attention and the
/// sigmoid-gated delta rule.
pub fn unsupported_qwen4(spec: &SemanticModelSpec) -> Result<()> {
    let decoder = &spec.decoder;
    let model = |feature| ArchitectureError::Unlowerable { layer: None, feature };
    if decoder.hyper_connections.is_some() {
        return Err(model(Unlowerable::HyperConnections));
    }
    if let Some(ngram) = &decoder.ngram_embedding {
        return Err(ArchitectureError::Unlowerable {
            layer: Some(ngram.layer),
            feature: Unlowerable::NgramEmbedding,
        });
    }
    let refusal = decoder.layers.iter().find_map(|layer| {
        let feature = match &layer.mixer {
            MixerSpec::SoftmaxAttention(attention) if attention.key_indexer.is_some() => {
                Unlowerable::KeyIndexer
            },
            MixerSpec::LinearAttention(linear)
                if linear.kind == LinearAttentionKindSpec::SigmoidGatedDelta =>
            {
                Unlowerable::SigmoidGatedDelta
            },
            _ => return None,
        };
        Some(ArchitectureError::Unlowerable { layer: Some(layer.index), feature })
    });
    refusal.map_or(Ok(()), Err)
}
