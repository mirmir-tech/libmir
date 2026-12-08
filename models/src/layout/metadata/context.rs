//! The context a configuration declares.

use serde_json::Value;

use super::config_sections;
use crate::error::Result;

/// Keys that declare the context as a position limit, by precedence.
pub(in crate::layout) const POSITION_KEYS: [&str; 4] =
    ["max_position_embeddings", "max_sequence_length", "seq_length", "n_positions"];

/// Contexts `model_max_length` may declare; larger values are tokenizer
/// sentinels (`1e30`), not contexts.
const MAX_DECLARED_CONTEXT: u64 = 1 << 32;

/// The context `section` declares only as `model_max_length` (Kimi Linear:
/// latent attention without positions and Kimi Delta Attention, 1M tokens),
/// read where no position key is present. Anything but an integer up to
/// 2^32 is a sentinel and declares nothing.
pub(in crate::layout) fn model_max_length(section: &Value) -> Option<usize> {
    section
        .get("model_max_length")
        .and_then(Value::as_u64)
        .filter(|context| *context > 0 && *context <= MAX_DECLARED_CONTEXT)
        .and_then(|context| usize::try_from(context).ok())
}

pub(super) fn read_context_len(value: &Value) -> Result<Option<usize>> {
    for section in config_sections(value) {
        for key in POSITION_KEYS {
            if let Some(raw) = section.get(key).and_then(Value::as_u64) {
                return Ok(Some(usize::try_from(raw)?));
            }
        }
        if let Some(context) = model_max_length(section) {
            return Ok(Some(context));
        }
    }
    Ok(None)
}
