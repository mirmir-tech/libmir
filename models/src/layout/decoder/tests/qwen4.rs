//! Qwen4-35B-A3B: Gated `DeltaNet` gated by a sigmoid, indexed sparse
//! attention every fourth layer, four residual streams and hashed n-gram
//! embeddings, from `Qwen/Qwen4-35B-A3B`'s `config.json` (2026-12-05).

use serde_json::{Value, json};

use super::*;
use crate::{
    layout::{AttentionLayerType, LinearAttentionKind},
    semantic::{HyperConnectionsSpec, KeyIndexerSpec},
};

pub(in crate::layout::decoder::tests) fn qwen4() -> Value {
    let layer_types = (0..40)
        .map(|index| {
            if index % 4 == 3 {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
        .collect::<Vec<_>>();
    let mut text = json!({
        "model_type": "qwen4_moe_text", "hidden_size": 2048, "num_hidden_layers": 40,
        "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
        "vocab_size": 248_320, "eos_token_id": 248_044, "rms_norm_eps": 1e-6,
        "hidden_act": "silu", "attention_bias": false, "tie_word_embeddings": false,
        "full_attention_interval": 4, "layer_types": layer_types,
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
        "linear_num_key_heads": 16, "linear_num_value_heads": 32,
        "linear_value_head_dim": 128, "output_gate_type": "sigmoid",
        "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512, "max_position_embeddings": 1_048_576,
        "partial_rotary_factor": 0.25, "mtp_num_hidden_layers": 1,
        "rope_parameters": {
            "mrope_interleaved": true, "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25, "rope_theta": 10_000_000, "rope_type": "default"
        }
    });
    let qwen4 = json!({
        "hc_count": 4, "hc_lowrank": 256,
        "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128,
        "indexer_budget": 2048, "indexer_compress_ratio": 4,
        "ple_layer_ids": [2], "ple_embed_dim": 2048, "ple_conv_kernel_size": 4,
        "ngram_size": 3, "heads_per_ngram": 8, "ngram_vocab_size_base": 10_000_000,
        "make_ngram_vocab_size_divisible_by": 512, "split_ngram_parts": 128
    });
    if let (Some(text), Value::Object(extra)) = (text.as_object_mut(), qwen4) {
        text.extend(extra);
    }
    json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
        "tie_word_embeddings": false, "text_config": text
    })
}

#[test]
fn reads_qwen4_layers_streams_and_indexer() -> Result<()> {
    let decoder = DecoderConfig::from_value(&qwen4())?;
    assert_eq!(decoder.layer_types[3], AttentionLayerType::Full);
    assert_eq!(decoder.layer_types[38], AttentionLayerType::Linear);
    let linear = decoder.linear_attention.as_ref().ok_or_else(|| invalid("linear attention"))?;
    assert_eq!(linear.kind, LinearAttentionKind::SigmoidGatedDelta);
    assert_eq!((linear.key_heads, linear.value_heads), (16, 32));
    assert_eq!(decoder.hyper_connections, Some(HyperConnectionsSpec { streams: 4, rank: 256 }));
    assert_eq!(
        decoder.key_indexer,
        Some(KeyIndexerSpec {
            heads: 4,
            head_dim: 128,
            budget: 2048,
            group: 4
        })
    );
    Ok(())
}

/// The hash constants transformers derives from the seed match those
/// llama.cpp's converter writes into the GGUF file
/// (`qwen4exp.ple.layer_multipliers`, `head_vocab_sizes`, the table's rows).
#[test]
fn derives_qwen4_ngram_hash_as_the_gguf_file_records_it() -> Result<()> {
    let decoder = DecoderConfig::from_value(&qwen4())?;
    let ngram = decoder.ngram_embedding.ok_or_else(|| invalid("n-gram embedding"))?;
    assert_eq!(ngram.layer, 1);
    assert_eq!(ngram.multipliers, [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]);
    assert_eq!(ngram.head_sizes.len(), 16);
    assert_eq!(ngram.head_sizes[..3], [10_000_019, 10_000_079, 10_000_103]);
    assert_eq!(ngram.head_sizes[15], 10_000_339);
    assert_eq!((ngram.rows, ngram.row_width), (160_003_584, 128));
    assert_eq!((ngram.heads(), ngram.embedding_width(), ngram.history()), (16, 2048, 2));
    assert_eq!((ngram.convolution_kernel_size, ngram.eos_token), (4, 248_044));
    Ok(())
}

fn invalid(message: &str) -> crate::ModelsError {
    crate::ModelsError::InvalidConfig(message.into())
}
