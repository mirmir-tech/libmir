//! Gemma 4's native call, `<|tool_call>call:name{key:value,…}<tool_call|>`,
//! bound to the tool's parameter schema.
//!
//! Numbers, booleans and `null` are spelled as in JSON, so those values are
//! `%json` with the whole subschema. Strings sit between `<|"|>` tokens,
//! keys are bare and in the template's sorted order, and arrays and objects
//! recurse. A string, array or object subschema with a constraint the native
//! spelling cannot express (a pattern, a format, a `$ref`) is generated as a
//! JSON value instead, which the call parser also reads.

use std::fmt::Write;

use serde_json::{Map, Value};

mod native;

use self::native::{fmt, literal, repeat};
use super::{super::invalid, json_options, tool_root};
use crate::Result;

/// The atomic tokens of the call envelope; `open` is `None` when the prompt
/// already ends with `<|tool_call>call:name{`.
pub(in crate::generation::constraints) struct Tokens {
    pub open: Option<u32>,
    pub close: u32,
    pub quote: u32,
}

pub(in crate::generation::constraints) fn compile(
    schema: &Value,
    name: &str,
    tokens: &Tokens,
) -> Result<String> {
    let (properties, required) = tool_root(schema)?;
    let required = required.iter().filter_map(Value::as_str).collect::<Vec<_>>();
    let mut builder = Builder {
        rules: String::new(),
        next: 0,
        quote: tokens.quote,
        definitions: schema.get("$defs"),
        any: false,
    };
    let arguments = builder.object(properties, &required)?;
    let mut start = String::from("start:");
    if let Some(open) = tokens.open {
        write!(start, " <[{open}]> {}", literal(&format!("call:{name}{{"))?).map_err(fmt)?;
    }
    writeln!(start, " {arguments} \"}}\" <[{}]>", tokens.close).map_err(fmt)?;
    Ok(start + &builder.rules)
}

struct Builder<'a> {
    rules: String,
    next: usize,
    quote: u32,
    definitions: Option<&'a Value>,
    any: bool,
}

impl Builder<'_> {
    fn value(&mut self, schema: &Value) -> Result<String> {
        let Some(object) = schema.as_object() else {
            return match schema {
                Value::Bool(true) => self.any(),
                _ => Err(invalid("unsupported tool parameter schema")),
            };
        };
        if ["$ref", "allOf", "not", "if"].iter().any(|key| object.contains_key(*key)) {
            return self.json(schema);
        }
        if let Some(Value::Array(values)) = object.get("enum") {
            return self.choices(schema, values);
        }
        if let Some(value) = object.get("const") {
            return self.choices(schema, std::slice::from_ref(value));
        }
        if let Some(Value::Array(options)) = object.get("anyOf").or_else(|| object.get("oneOf")) {
            let options =
                options.iter().map(|option| self.value(option)).collect::<Result<Vec<_>>>()?;
            return Ok(format!("({})", options.join(" | ")));
        }
        match object.get("type") {
            Some(Value::String(kind)) => self.typed(kind, object),
            Some(Value::Array(kinds)) => {
                let options = kinds
                    .iter()
                    .map(|kind| {
                        let kind = kind.as_str().ok_or_else(|| invalid("invalid schema type"))?;
                        let mut single = object.clone();
                        single.insert("type".into(), kind.into());
                        self.typed(kind, &single)
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(format!("({})", options.join(" | ")))
            },
            None if object.contains_key("properties") => self.typed("object", object),
            None if object.contains_key("items") => self.typed("array", object),
            None => self.any(),
            Some(_) => Err(invalid("invalid schema type")),
        }
    }

    fn typed(&mut self, kind: &str, schema: &Map<String, Value>) -> Result<String> {
        let has = |keys: &[&str]| keys.iter().any(|key| schema.contains_key(*key));
        match kind {
            "string" if !has(&["pattern", "format", "minLength", "maxLength"]) => Ok(self.string()),
            "array" if !has(&["uniqueItems", "contains", "prefixItems"]) => {
                let items = match schema.get("items") {
                    Some(items) => self.value(items)?,
                    None => self.any()?,
                };
                repeat(&items, schema).map_or_else(
                    || self.json(&Value::Object(schema.clone())),
                    |items| Ok(format!("\"[\" {items} \"]\"")),
                )
            },
            "object" if !has(&["patternProperties", "minProperties", "maxProperties"]) => {
                match schema.get("properties").and_then(Value::as_object) {
                    Some(properties) if !properties.is_empty() => {
                        let required: Vec<&str> = schema
                            .get("required")
                            .and_then(Value::as_array)
                            .map(|names| names.iter().filter_map(Value::as_str).collect())
                            .unwrap_or_default();
                        Ok(format!("\"{{\" {} \"}}\"", self.object(properties, &required)?))
                    },
                    _ => {
                        self.any()?;
                        Ok("gobj".into())
                    },
                }
            },
            _ => self.json(&Value::Object(schema.clone())),
        }
    }

    /// Declared properties, sorted, comma-separated, each optional one
    /// omissible. Tail rule `i` follows an emitted property.
    fn object(&mut self, properties: &Map<String, Value>, required: &[&str]) -> Result<String> {
        if properties.len() > 64 {
            return Err(invalid("tool schema exceeds constraint limits"));
        }
        let mut entries = properties.iter().collect::<Vec<_>>();
        entries.sort_by_key(|(name, _)| *name);
        let id = self.fresh();
        let mut tail = String::new();
        let mut head = String::new();
        for (index, (name, schema)) in entries.iter().enumerate().rev() {
            let key = self.key(name)?;
            let value = self.value(schema)?;
            let property = format!("{key} \":\" {value}");
            let needed = required.contains(&name.as_str());
            let comma = format!("\",\" {property} {tail}");
            let next_tail = if needed {
                comma
            } else {
                format!("({comma})?")
            };
            let first = format!("{property} {tail}");
            head = match (needed, head.is_empty()) {
                (true, _) => first,
                (false, true) => format!("({first})?"),
                (false, false) => format!("({first} | {head})"),
            };
            writeln!(self.rules, "g{id}h{index}: {head}").map_err(fmt)?;
            writeln!(self.rules, "g{id}t{index}: {next_tail}").map_err(fmt)?;
            head = format!("g{id}h{index}");
            tail = format!("g{id}t{index}");
        }
        Ok(head)
    }

    fn key(&self, name: &str) -> Result<String> {
        let bare = !name.is_empty()
            && name
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-' | b'.'));
        if bare {
            literal(name)
        } else {
            Ok(format!("<[{q}]> {} <[{q}]>", literal(name)?, q = self.quote))
        }
    }

    fn choices(&mut self, schema: &Value, values: &[Value]) -> Result<String> {
        // Only all-string choices have a native spelling.
        if !values.iter().all(Value::is_string) {
            return self.json(schema);
        }
        let options = values
            .iter()
            .filter_map(Value::as_str)
            .map(|text| {
                let q = self.quote;
                if text.is_empty() {
                    Ok(format!("<[{q}]> <[{q}]>"))
                } else {
                    Ok(format!("<[{q}]> {} <[{q}]>", literal(text)?))
                }
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(format!("({})", options.join(" | ")))
    }

    fn json(&mut self, schema: &Value) -> Result<String> {
        let mut value = schema.clone();
        json_options(&mut value);
        if let (Some(definitions), Some(object)) = (self.definitions, value.as_object_mut()) {
            object.insert("$defs".into(), definitions.clone());
        }
        let id = self.fresh();
        writeln!(self.rules, "g{id}: %json {value}").map_err(fmt)?;
        Ok(format!("g{id}"))
    }

    fn fresh(&mut self) -> usize {
        self.next += 1;
        self.next
    }
}
