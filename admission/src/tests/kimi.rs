//! Kimi Linear: Kimi Delta Attention layers between unrotated latent
//! attention layers, in the geometry of `arch-btw/mock-kimi-linear` with a
//! latent wide enough for CUDA's latent kernels.

use models::{
    execution::TaskExecutionPlan,
    layout::DecoderConfig,
    semantic::{
        LinearAttentionKindSpec, LinearAttentionSpec, MixerSpec, PositionEncodingSpec,
        SemanticModelSpec,
    },
    weights::TensorCatalog,
};
use serde_json::json;

use super::fixtures::AnyResult;
use crate::{
    ArchitectureError, Unlowerable,
    cuda::{self, CudaDecoderRuntime},
    metal,
};

fn kimi_contract() -> AnyResult<(TaskExecutionPlan, SemanticModelSpec)> {
    let decoder = DecoderConfig::from_value(&json!({
        "architectures": ["KimiLinearForCausalLM"], "model_type": "kimi_linear",
        "hidden_size": 256, "intermediate_size": 512, "moe_intermediate_size": 128,
        "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 4,
        "head_dim": 64, "vocab_size": 1024, "kv_lora_rank": 64, "q_lora_rank": null,
        "qk_nope_head_dim": 32, "qk_rope_head_dim": 32, "v_head_dim": 64,
        "mla_use_nope": true, "first_k_dense_replace": 1, "moe_layer_freq": 1,
        "num_experts": 4, "num_experts_per_token": 2, "num_shared_experts": 1,
        "num_expert_group": 1, "topk_group": 1, "moe_router_activation_func": "sigmoid",
        "moe_renormalize": true, "routed_scaling_factor": 2.446, "use_grouped_topk": true,
        "linear_attn_config": {
            "full_attn_layers": [2, 4], "kda_layers": [1, 3], "head_dim": 64,
            "num_heads": 4, "short_conv_kernel_size": 4
        },
        "rope_theta": 10000.0, "rope_scaling": null, "rms_norm_eps": 1e-6,
        "tie_word_embeddings": false, "hidden_act": "silu"
    }))?;
    let semantic = SemanticModelSpec::discover(&decoder, &TensorCatalog { tensors: Vec::new() })?;
    Ok((TaskExecutionPlan::Generation { decoder }, semantic))
}

/// CUDA's latent-attention runtime takes the Kimi Delta layers between the
/// unrotated latent ones, as Metal's does.
#[test]
fn admits_kimi_linear_on_the_latent_runtimes() -> AnyResult<()> {
    let (task, semantic) = kimi_contract()?;
    let layers = &semantic.decoder.layers;
    assert!(layers.iter().any(|layer| matches!(
        &layer.mixer,
        MixerSpec::LinearAttention(linear)
            if matches!(linear.kind, LinearAttentionKindSpec::KimiDelta { .. })
    )));
    assert!(layers.iter().any(|layer| matches!(
        &layer.mixer,
        MixerSpec::LatentAttention(latent) if latent.position == PositionEncodingSpec::None
    )));
    let admitted = cuda::admit(&task, Some(&semantic))?;
    assert_eq!(admitted.runtime(), Some(CudaDecoderRuntime::LatentAttention));
    assert!(metal::admit(&task, Some(&semantic)).is_ok());
    Ok(())
}

/// Applies `change` to every Kimi Delta Attention layer's spec.
fn linear_layers(semantic: &mut SemanticModelSpec, change: impl Fn(&mut LinearAttentionSpec)) {
    for layer in &mut semantic.decoder.layers {
        if let MixerSpec::LinearAttention(linear) = &mut layer.mixer {
            change(linear);
        }
    }
}

fn refusal(feature: Unlowerable) -> ArchitectureError {
    ArchitectureError::Unlowerable { layer: Some(0), feature }
}

/// Heads the delta kernels do not hold, or unequal key and value heads, stop
/// at admission on both backends rather than at their loaders.
#[test]
fn refuses_kimi_delta_heads_without_a_kernel() -> AnyResult<()> {
    for (heads, dims) in [((4, 4), (48, 48)), ((4, 4), (512, 512)), ((2, 4), (64, 64))] {
        let (task, mut semantic) = kimi_contract()?;
        linear_layers(&mut semantic, |linear| {
            (linear.key_heads, linear.value_heads) = heads;
            (linear.key_head_dim, linear.value_head_dim) = dims;
        });
        let expected = Some(refusal(Unlowerable::KimiDeltaGeometry {
            key_heads: heads.0,
            value_heads: heads.1,
            key_head_dim: dims.0,
            value_head_dim: dims.1,
        }));
        assert_eq!(cuda::admit(&task, Some(&semantic)).err(), expected);
        assert_eq!(metal::admit(&task, Some(&semantic)).err(), expected);
    }
    Ok(())
}

/// Gated `DeltaNet` between latent layers and Kimi Delta Attention without
/// them have no runtime that loads them, on either backend.
#[test]
fn refuses_linear_layers_beside_the_wrong_mixers() -> AnyResult<()> {
    let (task, mut semantic) = kimi_contract()?;
    linear_layers(&mut semantic, |linear| linear.kind = LinearAttentionKindSpec::GatedDelta);
    let expected = Some(refusal(Unlowerable::GatedDeltaBesideLatent));
    assert_eq!(cuda::admit(&task, Some(&semantic)).err(), expected);
    assert_eq!(metal::admit(&task, Some(&semantic)).err(), expected);

    let (task, mut semantic) = kimi_contract()?;
    let delta = semantic.decoder.layers[0].mixer.clone();
    for layer in &mut semantic.decoder.layers {
        layer.mixer = delta.clone();
    }
    let expected = Some(refusal(Unlowerable::KimiDeltaWithoutLatent));
    assert_eq!(cuda::admit(&task, Some(&semantic)).err(), expected);
    assert_eq!(metal::admit(&task, Some(&semantic)).err(), expected);
    Ok(())
}
