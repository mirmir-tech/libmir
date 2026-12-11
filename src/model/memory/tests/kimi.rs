//! Kimi Linear: Kimi Delta Attention keeps Gated `DeltaNet`'s per-sequence
//! state, and only its latent attention layers grow with the context.

use models::layout::DecoderConfig;
use serde_json::json;

use super::{super::*, decoder_budget};

#[test]
fn prices_kimi_delta_state_per_sequence_and_latent_layers_per_token() -> crate::Result<()> {
    // The geometry of `arch-btw/mock-kimi-linear`: layers 1 and 3 (1-indexed)
    // are Kimi Delta Attention, 2 and 4 unrotated latent attention.
    let decoder = DecoderConfig::from_value(&json!({
        "architectures": ["KimiLinearForCausalLM"], "model_type": "kimi_linear",
        "hidden_size": 256, "intermediate_size": 512, "moe_intermediate_size": 128,
        "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 4,
        "head_dim": 64, "vocab_size": 1024, "kv_lora_rank": 32, "q_lora_rank": null,
        "qk_nope_head_dim": 32, "qk_rope_head_dim": 32, "v_head_dim": 64,
        "mla_use_nope": true, "first_k_dense_replace": 1, "moe_layer_freq": 1,
        "num_experts": 4, "num_experts_per_token": 2, "num_shared_experts": 1,
        "num_expert_group": 1, "topk_group": 1, "moe_router_activation_func": "sigmoid",
        "moe_renormalize": true, "routed_scaling_factor": 2.446,
        "linear_attn_config": {
            "full_attn_layers": [2, 4], "kda_layers": [1, 3], "head_dim": 64,
            "num_heads": 4, "short_conv_kernel_size": 4
        },
        "rms_norm_eps": 1e-5, "model_max_length": 1_048_576, "hidden_act": "silu"
    }))?;
    // The only declared context, through the decoder's own parser.
    assert_eq!(decoder.max_position_embeddings, 1_048_576);
    // Float32 state [heads, value, key] and BF16 history of the query, key and
    // value convolutions, per Kimi Delta layer.
    let state = 4 * 64 * 64 * 4;
    let history = 3 * 4 * 64 * 3 * 2;
    assert_eq!(session::state_bytes(&decoder, 0), 2 * (state + history));
    let (growing, _) = decoder_budget(&decoder, &RuntimeConfig::default(), BackendTarget::Cuda)?;
    // BF16: two latent layers of one 32-wide latent and one 32-wide key.
    assert_eq!(growing, 2 * (32 + 32) * 2);
    Ok(())
}
