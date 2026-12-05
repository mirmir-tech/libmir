use serde_json::Value;

use super::parse::{invalid, optional_string, optional_usize, require_usize};
use crate::error::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionOutput {
    Direct,
    Gated,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinearAttentionConfig {
    pub convolution_kernel_size: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_head_dim: usize,
    pub value_head_dim: usize,
    pub layout: LinearAttentionLayout,
    pub kind: LinearAttentionKind,
}

/// The delta rule of a model's linear-attention layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearAttentionKind {
    /// Gated `DeltaNet` (`linear_conv_kernel_dim` and its siblings).
    GatedDelta,
    /// Kimi Delta Attention (Kimi Linear's `linear_attn_config`): equal key
    /// and value heads of one width, which its gate projections share as
    /// their rank.
    KimiDelta,
    /// Gated `DeltaNet` gating its output by a sigmoid (`output_gate_type`
    /// `sigmoid`, Qwen4) instead of `SiLU`.
    SigmoidGatedDelta,
}

/// How the stored `DeltaNet` tensors relate to the Hugging Face modules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearAttentionLayout {
    /// A Hugging Face checkpoint or its MLX conversion.
    Checkpoint,
    /// llama.cpp's GGUF conversion: `ssm_a = -exp(A_log)`, a `[channels,
    /// kernel]` convolution, unit offsets folded into every norm except the
    /// gated output norm, and value heads tiled across key heads
    /// (`[K0, K1, .., K0, K1, ..]`) when there are more value than key heads.
    LlamaCpp,
}

/// The `config.json` key GGUF imports write for llama.cpp's layout.
pub const LINEAR_ATTENTION_LAYOUT: &str = "mir_linear_attention_layout";
pub const LINEAR_ATTENTION_LAYOUT_LLAMA_CPP: &str = "llama_cpp";
/// Kimi Linear's nested linear-attention configuration.
pub(super) const KIMI_LINEAR_ATTENTION: &str = "linear_attn_config";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RotaryEmbeddingLayout {
    Standard,
    MultiSection(Vec<usize>),
    InterleavedMultiSection(Vec<usize>),
}

pub(super) fn linear_attention(value: &Value) -> Result<Option<LinearAttentionConfig>> {
    if let Some(kimi) = value.get(KIMI_LINEAR_ATTENTION) {
        let heads = require_usize(kimi, &["num_heads"])?;
        let head_dim = require_usize(kimi, &["head_dim"])?;
        return Ok(Some(LinearAttentionConfig {
            convolution_kernel_size: require_usize(kimi, &["short_conv_kernel_size"])?,
            key_heads: heads,
            value_heads: heads,
            key_head_dim: head_dim,
            value_head_dim: head_dim,
            layout: LinearAttentionLayout::Checkpoint,
            kind: LinearAttentionKind::KimiDelta,
        }));
    }
    let Some(convolution_kernel_size) = optional_usize(value, &["linear_conv_kernel_dim"])? else {
        return Ok(None);
    };
    Ok(Some(LinearAttentionConfig {
        convolution_kernel_size,
        key_heads: require_usize(value, &["linear_num_key_heads"])?,
        value_heads: require_usize(value, &["linear_num_value_heads"])?,
        key_head_dim: require_usize(value, &["linear_key_head_dim"])?,
        value_head_dim: require_usize(value, &["linear_value_head_dim"])?,
        layout: match optional_string(value, LINEAR_ATTENTION_LAYOUT)?.as_deref() {
            None => LinearAttentionLayout::Checkpoint,
            Some(LINEAR_ATTENTION_LAYOUT_LLAMA_CPP) => LinearAttentionLayout::LlamaCpp,
            Some(other) => {
                return Err(invalid(format!("unknown {LINEAR_ATTENTION_LAYOUT} `{other}`")));
            },
        },
        kind: match optional_string(value, "output_gate_type")?.as_deref() {
            None | Some("silu" | "swish") => LinearAttentionKind::GatedDelta,
            Some("sigmoid") => LinearAttentionKind::SigmoidGatedDelta,
            Some(other) => return Err(invalid(format!("unknown output_gate_type `{other}`"))),
        },
    }))
}

pub(super) fn attention_output(value: &Value) -> Result<AttentionOutput> {
    Ok(if optional_bool(value, "attn_output_gate")?.unwrap_or(false) {
        AttentionOutput::Gated
    } else {
        AttentionOutput::Direct
    })
}

pub(super) fn rope_layout(value: &Value) -> Result<RotaryEmbeddingLayout> {
    let sections = rope_sections(value)?;
    let interleaved = rope_interleaved(value)?;
    match (sections, interleaved) {
        (None, false) => Ok(RotaryEmbeddingLayout::Standard),
        (Some(sections), false) => Ok(RotaryEmbeddingLayout::MultiSection(sections)),
        (Some(sections), true) => Ok(RotaryEmbeddingLayout::InterleavedMultiSection(sections)),
        (None, true) => Err(invalid("mrope_interleaved requires mrope_section")),
    }
}

fn rope_sections(value: &Value) -> Result<Option<Vec<usize>>> {
    let Some(raw) = value
        .get("rope_parameters")
        .and_then(|parameters| parameters.get("mrope_section"))
    else {
        return Ok(None);
    };
    let Some(items) = raw.as_array() else {
        return Err(invalid("mrope_section must be an array"));
    };
    let sections = items
        .iter()
        .map(|item| {
            let number = item
                .as_u64()
                .ok_or_else(|| invalid("mrope_section entries must be unsigned integers"))?;
            Ok(usize::try_from(number)?)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Some(sections))
}

fn rope_interleaved(value: &Value) -> Result<bool> {
    let Some(raw) = value
        .get("rope_parameters")
        .and_then(|parameters| parameters.get("mrope_interleaved"))
    else {
        return Ok(false);
    };
    raw.as_bool().ok_or_else(|| invalid("mrope_interleaved must be a boolean"))
}

fn optional_bool(value: &Value, key: &str) -> Result<Option<bool>> {
    let Some(raw) = value.get(key) else {
        return Ok(None);
    };
    if raw.is_null() {
        return Ok(None);
    }
    raw.as_bool()
        .map(Some)
        .ok_or_else(|| invalid(format!("{key} must be a boolean")))
}

/// Per-layer input embeddings (Gemma 4's E models): every layer reads a
/// `width`-wide input from its own token embedding and a projection of the
/// token embeddings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PerLayerInputConfig {
    pub width: usize,
    pub vocab_size: usize,
}

pub(super) fn per_layer_input(value: &Value) -> Result<Option<PerLayerInputConfig>> {
    let Some(width) = optional_usize(value, &["hidden_size_per_layer_input"])?.filter(|&w| w > 0)
    else {
        return Ok(None);
    };
    let vocab_size = optional_usize(value, &["vocab_size_per_layer_input"])?
        .map_or_else(|| require_usize(value, &["vocab_size"]), Ok)?;
    Ok(Some(PerLayerInputConfig { width, vocab_size }))
}
