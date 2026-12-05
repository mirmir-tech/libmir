use super::{
    AttentionLayerType, DecoderConfig, DecoderLayerSpec, NormalizationSpec, Result, TensorCatalog,
    layer,
};

/// Prediction modules whose tensors the checkpoint carries (Qwen3.5's
/// `mtp.*`): each a decoder layer with the full-attention layers' mixer and
/// the decoder's feed-forward. A routed module without its experts, as some
/// quantizers leave it, cannot run, so the decoder loads without modules.
pub(super) fn prediction_layers(
    decoder: &DecoderConfig,
    tensors: &TensorCatalog,
    norm: NormalizationSpec,
) -> Result<Vec<DecoderLayerSpec>> {
    let Some(depth) = decoder.prediction_depth else {
        return Ok(Vec::new());
    };
    let carries =
        |prefix: &str| tensors.tensors.iter().any(|tensor| tensor.name.starts_with(prefix));
    let Some(full) = (0..decoder.num_hidden_layers)
        .find(|&index| decoder.layer_type(index) == AttentionLayerType::Full)
        .filter(|_| carries("mtp."))
    else {
        return Ok(Vec::new());
    };
    let full = layer(decoder, tensors, full, norm)?;
    if full.feed_forward.routed().is_some() && !carries("mtp.layers.0.mlp.experts.") {
        return Ok(Vec::new());
    }
    Ok((0..depth.get())
        .map(|module| DecoderLayerSpec { index: module, ..full.clone() })
        .collect())
}
