use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

use serde_json::{Map, Value};

use super::token::TokenConfig;
use crate::error::Result;

const SPECIAL_FIELDS: &[&str] =
    &["bos_token", "eos_token", "unk_token", "pad_token", "additional_special_tokens"];

pub(super) struct SpecialTokens {
    pub(super) tokens: Vec<TokenConfig>,
    pub(super) eos: Vec<String>,
}

/// Reads `tokenizer_config.json` and then `special_tokens_map.json`. As in
/// Hugging Face, a field the tokenizer config sets wins: Kimi-Linear's map
/// still names `[extra_id_249]`-style tokens its tiktoken vocabulary lacks.
pub(super) fn read(paths: [Option<&Path>; 2]) -> Result<SpecialTokens> {
    let mut merged = Map::new();
    for path in paths.into_iter().flatten() {
        let value: Value = serde_json::from_str(&fs::read_to_string(path)?)?;
        let Value::Object(fields) = value else {
            continue;
        };
        for field in SPECIAL_FIELDS {
            if let Some(value) = fields.get(*field).filter(|value| !value.is_null()) {
                let _kept = merged.entry(*field).or_insert_with(|| value.clone());
            }
        }
    }
    read_value(&Value::Object(merged))
}

pub(super) fn read_value(value: &Value) -> Result<SpecialTokens> {
    let mut tokens = BTreeMap::new();
    let mut eos = BTreeSet::new();
    collect(value, &mut tokens, &mut eos)?;
    Ok(SpecialTokens {
        tokens: tokens.into_values().collect(),
        eos: eos.into_iter().collect(),
    })
}

fn collect(
    root: &Value,
    tokens: &mut BTreeMap<String, TokenConfig>,
    eos: &mut BTreeSet<String>,
) -> Result<()> {
    let Some(root) = root.as_object() else {
        return Ok(());
    };
    for field in SPECIAL_FIELDS {
        let Some(value) = root.get(*field) else {
            continue;
        };
        let found = collect_value(value, tokens)?;
        if *field == "eos_token" {
            eos.extend(found);
        }
    }
    Ok(())
}

fn collect_value(value: &Value, tokens: &mut BTreeMap<String, TokenConfig>) -> Result<Vec<String>> {
    match value {
        Value::String(content) => {
            let token = TokenConfig::legacy(content.clone()).special();
            let _old = tokens.insert(content.clone(), token);
            Ok(vec![content.clone()])
        },
        Value::Array(values) => values.iter().try_fold(Vec::new(), |mut found, value| {
            found.extend(collect_value(value, tokens)?);
            Ok(found)
        }),
        Value::Object(_) => {
            let token = TokenConfig::from_value(value)?.special();
            let content = token.content.clone();
            let _old = tokens.insert(content.clone(), token);
            Ok(vec![content])
        },
        Value::Null | Value::Bool(_) | Value::Number(_) => Ok(Vec::new()),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{collect, read};
    use crate::error::Result;

    #[test]
    fn collects_named_eos_and_additional_special_tokens() -> Result<()> {
        let value = json!({
            "eos_token": { "content": "</s>", "normalized": false },
            "additional_special_tokens": ["<image>"]
        });
        let mut tokens = std::collections::BTreeMap::new();
        let mut eos = std::collections::BTreeSet::new();

        collect(&value, &mut tokens, &mut eos)?;

        assert!(tokens.contains_key("</s>"));
        assert!(tokens.contains_key("<image>"));
        assert_eq!(eos, std::collections::BTreeSet::from(["</s>".into()]));
        Ok(())
    }

    #[test]
    fn the_tokenizer_config_wins_over_the_special_tokens_map() -> Result<()> {
        let directory =
            std::env::temp_dir().join(format!("libmir-special-tokens-{}", std::process::id()));
        std::fs::create_dir_all(&directory)?;
        let config = directory.join("tokenizer_config.json");
        let map = directory.join("special_tokens_map.json");
        std::fs::write(
            &config,
            r#"{"eos_token": "[EOS]", "unk_token": "[UNK]", "additional_special_tokens": ["<|im_end|>"]}"#,
        )?;
        std::fs::write(
            &map,
            r#"{"eos_token": "[EOS]", "unk_token": "[extra_id_249]", "pad_token": "[PAD]", "additional_special_tokens": ["[end_header_id]"]}"#,
        )?;

        let special = read([Some(&config), Some(&map)]);
        std::fs::remove_dir_all(&directory)?;
        let special = special?;

        let contents =
            special.tokens.iter().map(|token| token.content.as_str()).collect::<Vec<_>>();
        assert_eq!(contents, ["<|im_end|>", "[EOS]", "[PAD]", "[UNK]"]);
        assert_eq!(special.eos, ["[EOS]"]);
        Ok(())
    }
}
