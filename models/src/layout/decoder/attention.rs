use serde_json::Value;

use super::{DecoderConfig, features::KIMI_LINEAR_ATTENTION, parse::invalid};
use crate::{error::Result, semantic::RotaryAlgorithm};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionLayerType {
    Full,
    Linear,
    Sliding,
    StateSpace,
    /// Full attention through a cached key/value latent
    /// ([`super::LatentAttentionConfig`]).
    Latent,
}

pub(super) fn layer_types(value: &Value, layer_count: usize) -> Result<Vec<AttentionLayerType>> {
    if let Some(kimi) = value.get(KIMI_LINEAR_ATTENTION).filter(|v| !v.is_null()) {
        return kimi_layer_types(kimi, layer_count);
    }
    let Some(raw) = value.get("layer_types") else {
        return pattern_layer_types(value, layer_count);
    };
    let Some(items) = raw.as_array() else {
        return Err(invalid("layer_types must be an array"));
    };
    if items.len() != layer_count {
        return Err(invalid(format!(
            "layer_types has {} entries, expected {layer_count}",
            items.len()
        )));
    }
    items.iter().map(layer_type).collect()
}

/// Kimi Linear's 1-based `kda_layers` and `full_attn_layers`, which
/// together name every layer once.
fn kimi_layer_types(config: &Value, layer_count: usize) -> Result<Vec<AttentionLayerType>> {
    let layers = |key: &str| -> Result<Vec<usize>> {
        let Some(items) = config.get(key).and_then(Value::as_array) else {
            return Err(invalid(format!("{KIMI_LINEAR_ATTENTION}.{key} must be an array")));
        };
        items
            .iter()
            .map(|item| {
                item.as_u64()
                    .and_then(|layer| usize::try_from(layer).ok())
                    .filter(|layer| (1..=layer_count).contains(layer))
                    .map(|layer| layer - 1)
                    .ok_or_else(|| invalid(format!("{KIMI_LINEAR_ATTENTION}.{key} names no layer")))
            })
            .collect()
    };
    let mut types = vec![None; layer_count];
    for (key, kind) in
        [("kda_layers", AttentionLayerType::Linear), ("full_attn_layers", AttentionLayerType::Full)]
    {
        for layer in layers(key)? {
            if types[layer].replace(kind).is_some() {
                return Err(invalid(format!(
                    "{KIMI_LINEAR_ATTENTION} names layer {} twice",
                    layer + 1
                )));
            }
        }
    }
    types
        .into_iter()
        .enumerate()
        .map(|(layer, kind)| {
            kind.ok_or_else(|| {
                invalid(format!("{KIMI_LINEAR_ATTENTION} omits layer {}", layer + 1))
            })
        })
        .collect()
}

/// Gemma 3's `sliding_window_pattern = n`: every `n`-th layer attends
/// globally and the others in the window (`Gemma3DecoderLayer.is_sliding`).
fn pattern_layer_types(value: &Value, layer_count: usize) -> Result<Vec<AttentionLayerType>> {
    let pattern = value.get("sliding_window_pattern").filter(|pattern| !pattern.is_null());
    let windowed = value.get("sliding_window").is_some_and(|window| !window.is_null());
    let Some(pattern) = pattern.filter(|_| windowed) else {
        return Ok(vec![AttentionLayerType::Full; layer_count]);
    };
    let pattern = pattern
        .as_u64()
        .filter(|&pattern| pattern > 0)
        .ok_or_else(|| invalid("sliding_window_pattern must be a positive integer"))?;
    (1..=layer_count)
        .map(|layer| {
            Ok(if u64::try_from(layer)?.is_multiple_of(pattern) {
                AttentionLayerType::Full
            } else {
                AttentionLayerType::Sliding
            })
        })
        .collect()
}

pub(super) fn rope_theta(value: &Value, layer_type: &str) -> Option<f64> {
    value
        .get("rope_parameters")
        .and_then(|parameters| parameters.get(layer_type))
        .and_then(|typed| typed.get("rope_theta"))
        .and_then(Value::as_f64)
}

/// A layer type's own `rope_type`. Per-layer parameters carry no frequency
/// scaling (`rope_scaling` reads the model-wide ones), so a scaled type here
/// is refused rather than rotated unscaled.
pub(super) fn rope_type(value: &Value, layer_type: &str) -> Result<Option<RotaryAlgorithm>> {
    let Some(raw) = rope_field(value, layer_type, "rope_type") else {
        return Ok(None);
    };
    match raw.as_str() {
        Some("default") => Ok(Some(RotaryAlgorithm::Default)),
        Some("proportional") => Ok(Some(RotaryAlgorithm::Proportional)),
        Some(kind) => Err(invalid(format!("unsupported {layer_type} rope_type {kind}"))),
        None => Err(invalid("rope_type must be a string")),
    }
}

pub(super) fn partial_rotary_factor(value: &Value, layer_type: &str) -> Result<Option<f64>> {
    let Some(raw) = rope_field(value, layer_type, "partial_rotary_factor") else {
        return Ok(None);
    };
    raw.as_f64()
        .map(Some)
        .ok_or_else(|| invalid("partial_rotary_factor must be a number"))
}

fn rope_field<'a>(value: &'a Value, layer_type: &str, field: &str) -> Option<&'a Value> {
    value.get("rope_parameters")?.get(layer_type)?.get(field)
}

fn layer_type(value: &Value) -> Result<AttentionLayerType> {
    match value.as_str() {
        Some("full_attention") => Ok(AttentionLayerType::Full),
        Some("linear_attention") => Ok(AttentionLayerType::Linear),
        Some("sliding_attention") => Ok(AttentionLayerType::Sliding),
        Some(other) => Err(invalid(format!("unsupported layer_type {other}"))),
        None => Err(invalid("layer_types entries must be strings")),
    }
}

impl DecoderConfig {
    #[must_use]
    pub fn layer_type(&self, index: usize) -> AttentionLayerType {
        self.layer_types.get(index).copied().unwrap_or(AttentionLayerType::Full)
    }

    #[must_use]
    pub fn layer_sliding_window(&self, index: usize) -> Option<usize> {
        self.sliding_window
            .filter(|_| self.layer_type(index) == AttentionLayerType::Sliding)
    }

    /// The layer whose keys and values layer `index` reuses: for the last
    /// `kv_shared_layers` layers, the last earlier layer of the same type
    /// that computes its own (MLX-LM `Gemma4TextModel.previous_kvs`).
    #[must_use]
    pub fn key_value_source(&self, index: usize) -> Option<usize> {
        let first_shared = self.num_hidden_layers.checked_sub(self.kv_shared_layers)?;
        if index < first_shared || self.kv_shared_layers == 0 {
            return None;
        }
        let kind = self.layer_type(index);
        (0..first_shared).rev().find(|&source| self.layer_type(source) == kind)
    }

    #[must_use]
    pub fn layer_head_dim(&self, index: usize) -> usize {
        match self.layer_type(index) {
            AttentionLayerType::Full => self.global_head_dim.unwrap_or(self.head_dim),
            AttentionLayerType::Linear
            | AttentionLayerType::Sliding
            | AttentionLayerType::StateSpace
            | AttentionLayerType::Latent => self.head_dim,
        }
    }

    #[must_use]
    pub fn layer_key_value_heads(&self, index: usize) -> usize {
        if self.layer_type(index) == AttentionLayerType::Full && self.attention_k_eq_v {
            self.num_global_key_value_heads.unwrap_or(self.num_key_value_heads)
        } else {
            self.num_key_value_heads
        }
    }

    #[must_use]
    pub fn rope_theta_for_layer(&self, index: usize) -> Option<f64> {
        match self.layer_type(index) {
            AttentionLayerType::Full | AttentionLayerType::Latent => {
                self.full_attention_rope_theta.or(self.rope_theta)
            },
            AttentionLayerType::Linear | AttentionLayerType::StateSpace => None,
            AttentionLayerType::Sliding => self.sliding_attention_rope_theta.or(self.rope_theta),
        }
    }

    #[must_use]
    pub fn rope_type_for_layer(&self, index: usize) -> Option<RotaryAlgorithm> {
        match self.layer_type(index) {
            AttentionLayerType::Full | AttentionLayerType::Latent => self.full_attention_rope_type,
            AttentionLayerType::Linear | AttentionLayerType::StateSpace => None,
            AttentionLayerType::Sliding => self.sliding_attention_rope_type,
        }
    }

    #[must_use]
    pub fn partial_rotary_factor_for_layer(&self, index: usize) -> Option<f64> {
        match self.layer_type(index) {
            AttentionLayerType::Full | AttentionLayerType::Latent => {
                self.full_attention_partial_rotary_factor
            },
            AttentionLayerType::Linear | AttentionLayerType::StateSpace => None,
            AttentionLayerType::Sliding => self.sliding_attention_partial_rotary_factor,
        }
    }
}
