use serde_json::json;

use super::*;

#[test]
fn reads_nested_text_context_len() -> Result<()> {
    let value = json!({
        "model_type": "gemma4",
        "dtype": "bfloat16",
        "quantization_config": {
            "bits": 4,
            "group_size": 64,
            "mode": "affine"
        },
        "text_config": {
            "max_position_embeddings": 262_144
        }
    });
    assert_eq!(read_context_len(&value)?, Some(262_144));
    assert_eq!(read_dtype(&value).as_deref(), Some("bfloat16"));
    assert_eq!(read_quantization(&value), Quantization::Int4);
    assert_eq!(read_quantization_usize(&value, "group_size")?, Some(64));
    assert_eq!(read_quantization_string(&value, "mode").as_deref(), Some("affine"));
    Ok(())
}

/// Kimi Linear's `config.json` declares its context only as
/// `model_max_length`; a declared position limit still takes precedence.
#[test]
fn reads_model_max_length_when_no_position_limit_is_declared() -> Result<()> {
    let kimi = json!({ "model_type": "kimi_linear", "model_max_length": 1_048_576 });
    assert_eq!(read_context_len(&kimi)?, Some(1_048_576));
    assert_eq!(ModelMetadata::from_value(&kimi)?.context_len, 1_048_576);
    let both = json!({ "max_position_embeddings": 32_768, "model_max_length": 1_048_576 });
    assert_eq!(read_context_len(&both)?, Some(32_768));
    // Tokenizer sentinels declare no context.
    for sentinel in [json!(1e30), json!(1_000_000_000_000_000_u64), json!("1048576")] {
        let value = json!({ "model_max_length": sentinel });
        assert_eq!(read_context_len(&value)?, None);
        assert_eq!(ModelMetadata::from_value(&value)?.context_len, 4096);
    }
    Ok(())
}

#[test]
fn reads_modelopt_nvfp4_contract() -> Result<()> {
    let value = json!({
        "quantization_config": {
            "quant_algo": "NVFP4",
            "quant_method": "modelopt",
            "config_groups": {
                "group_0": { "weights": { "num_bits": 4, "group_size": 16 } }
            }
        }
    });

    assert_eq!(read_quantization(&value), Quantization::NvFp4);
    assert_eq!(read_quantization_usize(&value, "group_size")?, Some(16));
    Ok(())
}

#[test]
fn reads_gpt_oss_mxfp4_contract() {
    let value = json!({
        "model_type": "gpt_oss",
        "architectures": ["GptOssForCausalLM"],
        "quantization_config": { "quant_method": "mxfp4" }
    });

    assert_eq!(read_quantization(&value), Quantization::MxFp4);
}

#[test]
fn reads_mlx_mxfp8_contract() -> Result<()> {
    let value = json!({
        "quantization": { "group_size": 32, "bits": 8, "mode": "mxfp8" }
    });

    assert_eq!(read_quantization(&value), Quantization::MxFp8);
    assert_eq!(read_quantization_usize(&value, "group_size")?, Some(32));
    Ok(())
}

#[test]
fn reads_bitsandbytes_nf4_contract() {
    let value = json!({
        "quantization_config": {
            "quant_method": "bitsandbytes",
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_compute_dtype": "bfloat16",
            "bnb_4bit_quant_storage": "bfloat16",
            "bnb_4bit_use_double_quant": true
        }
    });
    assert_eq!(read_quantization(&value), Quantization::Nf4);
}

#[test]
fn reads_compressed_tensors_w8a16_contract() {
    let value = json!({
        "dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "config_groups": {
                "group_0": { "weights": { "num_bits": 8, "strategy": "channel" } }
            }
        }
    });
    assert_eq!(read_quantization(&value), Quantization::Int8);
}

#[test]
fn reads_modelopt_mixed_precision_as_its_narrowest_algorithm() {
    let value = json!({
        "quantization_config": {
            "quant_algo": "MIXED_PRECISION",
            "quant_method": "modelopt_mixed",
            "config_groups": {
                "group_0": { "weights": { "num_bits": 8, "type": "float" } }
            },
            "quantized_layers": {
                "layers.0.mixer.in_proj": { "quant_algo": "FP8" },
                "layers.1.mixer.experts.0.up_proj": { "quant_algo": "NVFP4", "group_size": 16 }
            }
        }
    });
    assert_eq!(read_quantization(&value), Quantization::NvFp4);
}

#[test]
fn reads_float8_config_groups_as_fp8() {
    let value = json!({
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "config_groups": {
                "group_0": { "weights": { "num_bits": 8, "type": "float", "strategy": "tensor" } }
            }
        }
    });
    assert_eq!(read_quantization(&value), Quantization::Fp8);
}

#[test]
fn reads_context_len_from_a_nested_llm_config() -> Result<()> {
    let value = json!({
        "model_type": "nemotron_h_omni",
        "llm_config": { "max_position_embeddings": 1_048_576, "dtype": "bfloat16" }
    });
    assert_eq!(read_context_len(&value)?, Some(1_048_576));
    assert_eq!(read_dtype(&value).as_deref(), Some("bfloat16"));
    Ok(())
}
