//! Native spellings shared by every Gemma call grammar.

use std::fmt::Write;

use serde_json::{Map, Value};

use super::Builder;
use crate::{Result, generation::constraints::invalid};

impl Builder<'_> {
    pub(super) fn string(&self) -> String {
        // The body never spells `<|`, so it cannot fake the delimiter token.
        format!("<[{q}]> /(?:[^<]|<[^|])+/? <[{q}]>", q = self.quote)
    }

    /// Any native value, for an unconstrained subschema.
    pub(super) fn any(&mut self) -> Result<String> {
        if !self.any {
            self.any = true;
            let string = self.string();
            write!(
                self.rules,
                "gany: {string} | gnum | \"true\" | \"false\" | \"null\" | garr | gobj\n\
                 gnum: /-?(?:0|[1-9][0-9]*)(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?/\n\
                 garr: \"[\" (gany (\",\" gany)*)? \"]\"\n\
                 gobj: \"{{\" (gkv (\",\" gkv)*)? \"}}\"\n\
                 gkv: /[A-Za-z_][A-Za-z0-9_.-]*/ \":\" gany\n"
            )
            .map_err(fmt)?;
        }
        Ok("gany".into())
    }
}

/// `[` items `]` within `minItems`/`maxItems`; `None` past 64 items.
pub(super) fn repeat(items: &str, schema: &Map<String, Value>) -> Option<String> {
    let bound = |key| schema.get(key).map(Value::as_u64);
    let min = bound("minItems").unwrap_or(Some(0))?;
    let max = bound("maxItems").map_or(Some(None), |max| max.map(Some))?;
    if min > 64 || max.is_some_and(|max| max > 64 || max < min) {
        return None;
    }
    let more = |from: u64| {
        let to = max.map_or_else(String::new, |max| max.saturating_sub(1).to_string());
        format!("(\",\" {items}){{{from},{to}}}")
    };
    Some(match (min, max) {
        (_, Some(0)) => String::new(),
        (0, _) => format!("({items} {})?", more(0)),
        (min, _) => format!("{items} {}", more(min - 1)),
    })
}

pub(super) fn literal(text: &str) -> Result<String> {
    serde_json::to_string(text).map_err(|error| invalid(error.to_string()))
}

pub(super) fn fmt(error: std::fmt::Error) -> crate::Error {
    invalid(error.to_string())
}
