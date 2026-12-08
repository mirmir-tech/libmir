//! Kimi Linear: Kimi Delta Attention layers between unrotated latent
//! attention, from `arch-btw/mock-kimi-linear`'s `config.json` (2026-12-02).

use serde_json::{Value, json};

use super::*;
use crate::{
    layout::{AttentionLayerType, LinearAttentionKind},
    semantic::RouterNormalization,
};

pub(in crate::layout::decoder::tests) fn kimi_linear() -> Value {
    json!({
        "architectures": ["KimiLinearForCausalLM"], "model_type": "kimi_linear",
        "hidden_size": 256, "intermediate_size": 512, "moe_intermediate_size": 128,
        "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 4,
        "head_dim": 64, "vocab_size": 200_000, "kv_lora_rank": 32, "q_lora_rank": null,
        "qk_nope_head_dim": 32, "qk_rope_head_dim": 32, "v_head_dim": 64,
        "mla_use_nope": true, "first_k_dense_replace": 0, "moe_layer_freq": 1,
        "num_experts": 4, "num_experts_per_token": 2, "num_shared_experts": 1,
        "num_expert_group": 1, "topk_group": 1, "moe_router_activation_func": "sigmoid",
        "moe_renormalize": true, "routed_scaling_factor": 1.0, "use_grouped_topk": true,
        "linear_attn_config": {
            "full_attn_layers": [2, 4], "kda_layers": [1, 3], "head_dim": 64,
            "num_heads": 4, "short_conv_kernel_size": 4
        },
        "rope_theta": 10000.0, "rope_scaling": null, "rms_norm_eps": 1e-6,
        "tie_word_embeddings": false, "hidden_act": "silu"
    })
}

#[test]
fn reads_kimi_linear_delta_and_unrotated_latent_layers() -> Result<()> {
    let decoder = DecoderConfig::from_value(&kimi_linear())?;
    assert_eq!(
        decoder.layer_types,
        [
            AttentionLayerType::Linear,
            AttentionLayerType::Latent,
            AttentionLayerType::Linear,
            AttentionLayerType::Latent,
        ]
    );
    let linear = decoder
        .linear_attention
        .as_ref()
        .ok_or(crate::ModelsError::InvalidConfig("missing linear attention".into()))?;
    assert_eq!(linear.kind, LinearAttentionKind::KimiDelta);
    assert_eq!((linear.key_heads, linear.value_heads, linear.key_head_dim), (4, 4, 64));
    assert_eq!(linear.convolution_kernel_size, 4);
    let latent = decoder
        .latent
        .as_ref()
        .ok_or(crate::ModelsError::InvalidConfig("missing latent attention".into()))?;
    assert_eq!(latent.attention.rotary_pairing, None);
    assert_eq!(decoder.top_k_experts, Some(2));
    assert_eq!(decoder.expert_router, RouterNormalization::SigmoidBiasedTopK);
    Ok(())
}

/// Kimi Linear declares its context only as `model_max_length`; a tokenizer
/// sentinel there declares nothing and leaves the default.
#[test]
fn reads_the_context_from_model_max_length_but_not_a_sentinel() -> Result<()> {
    let mut config = kimi_linear();
    config["model_max_length"] = json!(1_048_576);
    assert_eq!(DecoderConfig::from_value(&config)?.max_position_embeddings, 1_048_576);
    for sentinel in [json!(1e30), json!(1_000_000_000_000_000_u64)] {
        config["model_max_length"] = sentinel;
        assert_eq!(DecoderConfig::from_value(&config)?.max_position_embeddings, 4096);
    }
    Ok(())
}

#[test]
fn refuses_kimi_layer_lists_that_miss_or_repeat_a_layer() {
    for lists in [
        json!({"kda_layers": [1, 3], "full_attn_layers": [2]}),
        json!({
            "kda_layers": [1, 2, 3],
            "full_attn_layers": [2, 4]
        }),
    ] {
        let mut config = kimi_linear();
        let attention = &mut config["linear_attn_config"];
        attention["kda_layers"] = lists["kda_layers"].clone();
        attention["full_attn_layers"] = lists["full_attn_layers"].clone();
        assert!(DecoderConfig::from_value(&config).is_err());
    }
}
