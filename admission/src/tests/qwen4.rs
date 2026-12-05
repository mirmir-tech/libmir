//! Qwen4: a small decoder of Qwen4-35B-A3B's kinds (sigmoid-gated `DeltaNet`,
//! indexed attention every fourth layer, four residual streams, n-gram
//! embeddings on the second layer), which neither backend runs yet.

use models::{
    execution::TaskExecutionPlan,
    layout::DecoderConfig,
    semantic::{LinearAttentionKindSpec, MixerSpec, SemanticModelSpec},
    weights::TensorCatalog,
};
use serde_json::{Value, json};

use super::fixtures::AnyResult;
use crate::{ArchitectureError, Unlowerable, cuda, metal};

fn qwen4_contract() -> AnyResult<(TaskExecutionPlan, SemanticModelSpec)> {
    let mut config = json!({
        "model_type": "qwen4_moe_text", "hidden_size": 256, "num_hidden_layers": 4,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
        "vocab_size": 1024, "eos_token_id": 1000, "rms_norm_eps": 1e-6, "hidden_act": "silu",
        "tie_word_embeddings": false,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention",
            "full_attention"],
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 32, "linear_num_key_heads": 2,
        "linear_num_value_heads": 4, "linear_value_head_dim": 32,
        "output_gate_type": "sigmoid", "attn_output_gate": true,
        "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64, "partial_rotary_factor": 0.25,
        "rope_theta": 10_000_000
    });
    let qwen4 = json!({
        "hc_count": 4, "hc_lowrank": 16,
        "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 32,
        "indexer_budget": 64, "indexer_compress_ratio": 4,
        "ple_layer_ids": [2], "ple_embed_dim": 256, "ple_conv_kernel_size": 4,
        "ngram_size": 3, "heads_per_ngram": 8, "ngram_vocab_size_base": 1000,
        "make_ngram_vocab_size_divisible_by": 64
    });
    if let (Some(config), Value::Object(extra)) = (config.as_object_mut(), qwen4) {
        config.extend(extra);
    }
    let decoder = DecoderConfig::from_value(&config)?;
    let semantic = SemanticModelSpec::discover(&decoder, &TensorCatalog { tensors: Vec::new() })?;
    Ok((TaskExecutionPlan::Generation { decoder }, semantic))
}

/// The decoder carries every Qwen4 element where it belongs: streams and
/// n-grams on the decoder, the indexer on full attention only, the sigmoid
/// gate on the linear layers.
#[test]
fn compiles_qwen4_elements_onto_their_layers() -> AnyResult<()> {
    let (_, semantic) = qwen4_contract()?;
    let decoder = &semantic.decoder;
    assert!(decoder.hyper_connections.is_some());
    assert_eq!(decoder.ngram_embedding.as_ref().map(|ngram| ngram.layer), Some(1));
    let full = decoder.layers.get(3).and_then(|layer| layer.mixer.softmax_attention());
    assert!(full.is_some_and(|attention| attention.key_indexer.is_some()));
    assert!(decoder.layers[..3].iter().all(|layer| matches!(
        &layer.mixer,
        MixerSpec::LinearAttention(linear)
            if linear.kind == LinearAttentionKindSpec::SigmoidGatedDelta
    )));
    Ok(())
}

/// Neither backend admits Qwen4 before its kernels land.
#[test]
fn refuses_qwen4_on_both_backends() -> AnyResult<()> {
    let (task, semantic) = qwen4_contract()?;
    let refusal = Some(ArchitectureError::Unlowerable {
        layer: None,
        feature: Unlowerable::HyperConnections,
    });
    assert_eq!(cuda::admit(&task, Some(&semantic)).err(), refusal);
    assert_eq!(metal::admit(&task, Some(&semantic)).err(), refusal);
    Ok(())
}
