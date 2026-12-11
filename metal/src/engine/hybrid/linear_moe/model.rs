use architecture::CacheLayout;
use models::{
    layout::DecoderConfig,
    semantic::DecoderSpec,
    weights::{HybridMixerBindings, WeightBindingPlan},
};

use super::layer::HybridLinearMoeLayer;
use crate::engine::{
    Array, DecoderCache, Error, ExpertFusionDecision, ModelTensors, NormWeight, Result, Stream,
    binding::{BoundEmbedding, BoundLinear, adjusted_norm},
    configure_expert_fusion, decode,
    decoder::{LayerContext, LayerLoopOptions, forward_layers, prefill_evaluation_step},
    fusion_planner::FusionPlanner,
    lowering::{FeedForwardLowering, LayerLowering, MixerLowering},
};

#[derive(Debug)]
pub struct HybridLinearMoeModel {
    pub(super) layers: Vec<HybridLinearMoeLayer>,
    cache_layout: CacheLayout,
    pub(super) cache_step: usize,
    pub(super) embedding: BoundEmbedding,
    /// `None`: logits project through the tied embedding (Qwen3.5-4B).
    pub(super) output: Option<BoundLinear>,
    pub(super) final_norm: NormWeight,
    pub(super) rms_norm_eps: f32,
    pub(super) hidden_size: usize,
    expert_fusion: ExpertFusionDecision,
    /// The multi-token prediction module, loaded for speculative decoding.
    pub(crate) prediction: Option<super::prediction::PredictionModule>,
}

impl HybridLinearMoeModel {
    #[cfg(test)]
    pub(crate) fn project_prefill_output(&self, hidden: &Array, stream: &Stream) -> Result<Array> {
        self.project_logits(hidden, stream)
    }

    pub(crate) fn project_logits(&self, hidden: &Array, stream: &Stream) -> Result<Array> {
        self.output.as_ref().map_or_else(
            || self.embedding.project(hidden, stream),
            |output| output.forward(hidden, stream),
        )
    }

    pub(crate) fn has_decode_plan_candidates(&self) -> bool {
        self.layers.iter().any(HybridLinearMoeLayer::has_decode_plan_candidates)
    }

    pub fn load(
        tensors: &ModelTensors,
        decoder: &DecoderConfig,
        spec: &DecoderSpec,
        bindings: &WeightBindingPlan,
        lowering: &[LayerLowering],
        cache_step: usize,
        stream: &Stream,
    ) -> Result<Self> {
        let latent = super::compatibility::check(decoder, lowering)?;
        // llama.cpp's GGUF conversion folds the unit offset into the norms.
        let folded = decoder
            .linear_attention
            .as_ref()
            .is_some_and(|linear| linear.layout == models::layout::LinearAttentionLayout::LlamaCpp);
        // Latent decoders keep plain RMS norm weights.
        let norm_shift = if folded || latent {
            0.0
        } else {
            norm_shift(tensors, bindings, lowering)?
        };
        let mut layers = Vec::with_capacity(decoder.num_hidden_layers);
        for (index, lowered) in lowering.iter().enumerate() {
            let layer = spec.layer(index)?;
            if let MixerLowering::Latent(_) = lowered.mixer {
                layers.push(HybridLinearMoeLayer::load_latent(
                    tensors,
                    layer,
                    index,
                    bindings.latent_decoder_layer(index)?,
                    stream,
                )?);
                continue;
            }
            layers.push(HybridLinearMoeLayer::load(
                tensors,
                decoder,
                layer,
                index,
                bindings.mixed_decoder_layer(index)?,
                norm_shift,
                stream,
            )?);
        }
        let boundary = bindings.decoder_boundary_with_tied_output(decoder.tie_word_embeddings)?;
        let expert_fusion = configure_expert_fusion(
            &mut layers,
            stream,
            FusionPlanner::new(stream).expert_mode(
                lowering
                    .iter()
                    .map(|layer| layer.feed_forward)
                    .find(|feed_forward| {
                        matches!(feed_forward, FeedForwardLowering::Routed { shared: Some(_), .. })
                    })
                    .as_ref()
                    .unwrap_or(&lowering[0].feed_forward),
            ),
        )?;
        super::decode_plan::prepare(&mut layers, stream)?;
        let cache_layout = CacheLayout::for_metal(spec);
        let prediction = super::prediction::PredictionModule::load(
            tensors, decoder, spec, &cache_layout, bindings, norm_shift, stream,
        )?;
        Ok(Self {
            prediction,
            layers,
            cache_layout,
            cache_step,
            embedding: BoundEmbedding::load(tensors, boundary.embedding, stream)?,
            output: (!decoder.tie_word_embeddings)
                .then(|| BoundLinear::load_output_head(tensors, boundary.output, stream))
                .transpose()?,
            final_norm: adjusted_norm(tensors, boundary.final_norm, norm_shift, stream)?,
            rms_norm_eps: decoder.rms_norm_eps.to_string().parse()?,
            hidden_size: decoder.hidden_size,
            expert_fusion,
        })
    }

    pub fn new_cache(&self, stream: &Stream) -> Result<DecoderCache> {
        DecoderCache::from_layout(
            &self.cache_layout,
            self.cache_step,
            crate::engine::KvPageFormat::resolve(stream.config().kv_cache.dtype)?,
            stream.config().kv_cache.block_size,
            stream.config().kv_cache.block_count as usize,
            stream.paged_arenas(),
        )
    }

    pub fn forward_decode(
        &self,
        token_ids: &Array,
        cache: &mut DecoderCache,
        position: i32,
        stream: &Stream,
    ) -> Result<Array> {
        let hidden = self.forward_hidden(token_ids, cache, position, false, stream)?;
        let logits = self.project_logits(&hidden, stream)?;
        decode::graph::export_once(&logits, stream)?;
        Ok(logits)
    }

    pub fn forward_prefill(
        &self,
        token_ids: &Array,
        cache: &mut DecoderCache,
        position: i32,
        stream: &Stream,
    ) -> Result<Array> {
        self.forward_hidden(token_ids, cache, position, true, stream)
    }

    #[must_use]
    pub fn fusion_summary(&self) -> (usize, usize, usize, usize) {
        let expert_gate_up =
            self.layers.iter().filter(|layer| layer.has_fused_expert_gate_up()).count();
        (0, 0, 0, expert_gate_up)
    }

    #[must_use]
    pub fn expert_fusion_summary(&self) -> String {
        self.expert_fusion.summary()
    }

    fn forward_hidden(
        &self,
        token_ids: &Array,
        cache: &mut DecoderCache,
        position: i32,
        causal: bool,
        stream: &Stream,
    ) -> Result<Array> {
        let hidden = self.embedding.lookup(token_ids, stream)?;
        self.forward_embedded(hidden, cache, position, causal, None, stream)
    }

    pub(super) fn forward_embedded(
        &self,
        hidden: Array,
        cache: &mut DecoderCache,
        position: i32,
        causal: bool,
        positions: Option<&Array>,
        stream: &Stream,
    ) -> Result<Array> {
        let profile = stream.config().diagnostics.profile_layers;
        let profile_graph = stream.config().diagnostics.profile_graph_build;
        let shape = hidden.shape()?;
        let sequence = usize::try_from(*shape.get(1).ok_or_else(|| {
            Error::InvalidModel("hybrid linear-MoE hidden state has no sequence axis".into())
        })?)?;
        let evaluation_step = if causal {
            prefill_evaluation_step(1, sequence, usize::try_from(position)?, self.layers.len())
        } else {
            None
        };
        let hidden = forward_layers(
            &self.layers,
            hidden,
            cache,
            LayerContext {
                position,
                causal,
                positions,
                image: None,
                stream,
            },
            LayerLoopOptions::new(profile, evaluation_step, profile_graph),
        )?;
        let output = self.final_norm.apply(&hidden, self.rms_norm_eps, stream)?;
        Ok(output)
    }
}

fn norm_shift(
    tensors: &ModelTensors,
    bindings: &WeightBindingPlan,
    lowering: &[LayerLowering],
) -> Result<f32> {
    let index = lowering
        .iter()
        .position(|layer| layer.mixer == MixerLowering::Linear)
        .ok_or_else(|| Error::InvalidModel("missing linear attention layer".into()))?;
    let layer = bindings.mixed_decoder_layer(index)?;
    let HybridMixerBindings::Linear(linear) = layer.mixer else {
        return Err(Error::InvalidModel("linear layer has no linear mixer binding".into()));
    };
    let weight = tensors.get(&linear.convolution.source)?;
    let last_dimension = weight.shape()?.last().copied().unwrap_or_default();
    Ok(if last_dimension == 1 {
        0.0
    } else {
        1.0
    })
}
