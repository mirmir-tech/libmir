//! Gemma 4's native tool calls:
//! `<|tool_call>call:name{key:value,…}<tool_call|>`.
//!
//! Keys are bare; strings sit between `<|"|>` tokens and are never escaped;
//! numbers, booleans, `null`, arrays and objects are spelled as in JSON. A
//! value the model leaves unquoted is read as a number, boolean or `null`
//! when it is spelled as one, otherwise as text, unless the tool's schema
//! declares the property a string.

use foundation::conversation::{FunctionCall, Tool, ToolCall};
use models::chat::ToolSyntax;
use serde_json::{Map, Number, Value};

use super::invalid;
use crate::Result;

const QUOTE: &str = ToolSyntax::GEMMA_QUOTE;

pub(super) fn parse(input: &str, tools: &[Tool]) -> Result<Vec<ToolCall>> {
    let mut calls = Vec::new();
    let mut input = input.trim();
    while !input.is_empty() {
        let body = input
            .strip_prefix(ToolSyntax::Gemma.open())
            .ok_or_else(|| invalid("expected <|tool_call>"))?
            .trim_start()
            .strip_prefix("call:")
            .ok_or_else(|| invalid("expected call:"))?;
        let brace = body.find('{').ok_or_else(|| invalid("missing Gemma tool arguments"))?;
        let name = body[..brace].trim();
        if name.is_empty()
            || !name
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-' | b'.'))
        {
            return Err(invalid("invalid Gemma tool name"));
        }
        let schema = tools
            .iter()
            .find(|tool| tool.function.name == name)
            .map(|tool| &tool.function.parameters);
        let mut reader = Reader { input: &body[brace..] };
        let arguments = reader.object(schema)?;
        let rest = reader.input.trim_start();
        // A generation that stops right after the closing brace still
        // carries a complete call.
        input = rest
            .strip_prefix(ToolSyntax::Gemma.close())
            .map_or(rest, str::trim_start)
            .trim_start();
        if rest.len() == input.len() && !input.is_empty() {
            return Err(invalid("expected <tool_call|>"));
        }
        calls.push(ToolCall {
            id: format!("call{:05}", calls.len()),
            kind: "function".into(),
            function: FunctionCall { name: name.into(), arguments },
        });
    }
    Ok(calls)
}

#[derive(Clone, Copy)]
enum Within {
    Object,
    Array,
}

struct Reader<'a> {
    input: &'a str,
}

impl Reader<'_> {
    fn object(&mut self, schema: Option<&Value>) -> Result<Value> {
        self.expect('{')?;
        let mut fields = Map::new();
        if self.eat('}') {
            return Ok(Value::Object(fields));
        }
        loop {
            let key = self.key()?;
            self.expect(':')?;
            let property = schema
                .and_then(|schema| schema.get("properties"))
                .and_then(|properties| properties.get(&key));
            let value = self.value(property, Within::Object)?;
            if fields.insert(key, value).is_some() {
                return Err(invalid("duplicate Gemma tool argument"));
            }
            if self.eat('}') {
                return Ok(Value::Object(fields));
            }
            self.expect(',')?;
        }
    }

    fn array(&mut self, schema: Option<&Value>) -> Result<Value> {
        self.expect('[')?;
        let mut values = Vec::new();
        if self.eat(']') {
            return Ok(Value::Array(values));
        }
        let items = schema.and_then(|schema| schema.get("items"));
        loop {
            values.push(self.value(items, Within::Array)?);
            if self.eat(']') {
                return Ok(Value::Array(values));
            }
            self.expect(',')?;
        }
    }

    fn key(&mut self) -> Result<String> {
        self.skip();
        if self.input.starts_with(QUOTE) || self.input.starts_with('"') {
            return match self.value(None, Within::Object)? {
                Value::String(key) => Ok(key),
                _ => Err(invalid("invalid Gemma tool argument name")),
            };
        }
        let end = self.input.find(':').ok_or_else(|| invalid("unterminated Gemma argument"))?;
        let key = self.input[..end].trim();
        if key.is_empty() || key.contains(['{', '}', ',', '[', ']']) {
            return Err(invalid("invalid Gemma tool argument name"));
        }
        self.input = &self.input[end..];
        Ok(key.to_owned())
    }

    fn value(&mut self, schema: Option<&Value>, within: Within) -> Result<Value> {
        self.skip();
        if let Some(rest) = self.input.strip_prefix(QUOTE) {
            let end = rest.find(QUOTE).ok_or_else(|| invalid("unterminated Gemma string"))?;
            self.input = &rest[end + QUOTE.len()..];
            return Ok(Value::String(rest[..end].to_owned()));
        }
        match self.input.chars().next() {
            Some('{') => self.object(schema),
            Some('[') => self.array(schema),
            Some('"') => {
                let mut values =
                    serde_json::Deserializer::from_str(self.input).into_iter::<String>();
                let text = values
                    .next()
                    .ok_or_else(|| invalid("missing Gemma string"))?
                    .map_err(|error| invalid(format!("invalid Gemma string: {error}")))?;
                self.input = &self.input[values.byte_offset()..];
                Ok(Value::String(text))
            },
            Some(_) => self.bare(schema, within),
            None => Err(invalid("truncated Gemma tool call")),
        }
    }

    /// An unquoted scalar runs to the closing bracket, or to a comma that
    /// starts the next `key:` (any comma inside an array).
    fn bare(&mut self, schema: Option<&Value>, within: Within) -> Result<Value> {
        let end = bare_end(self.input, within).ok_or_else(|| invalid("truncated Gemma value"))?;
        let text = self.input[..end].trim();
        self.input = &self.input[end..];
        if text.is_empty() {
            return Err(invalid("empty Gemma tool argument"));
        }
        if declares_string(schema) {
            return Ok(Value::String(text.to_owned()));
        }
        Ok(match text {
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            "null" => Value::Null,
            _ => serde_json::from_str::<Number>(text)
                .map_or_else(|_| Value::String(text.to_owned()), Value::Number),
        })
    }

    fn skip(&mut self) {
        self.input = self.input.trim_start();
    }

    fn eat(&mut self, expected: char) -> bool {
        self.skip();
        self.input.strip_prefix(expected).is_some_and(|rest| {
            self.input = rest;
            true
        })
    }

    fn expect(&mut self, expected: char) -> Result<()> {
        if self.eat(expected) {
            Ok(())
        } else if self.input.is_empty() {
            Err(invalid("truncated Gemma tool call"))
        } else {
            Err(invalid(format!("expected `{expected}` in Gemma tool call")))
        }
    }
}

fn bare_end(input: &str, within: Within) -> Option<usize> {
    let close = match within {
        Within::Object => '}',
        Within::Array => ']',
    };
    for (at, character) in input.char_indices() {
        if character == close {
            return Some(at);
        }
        if character == ',' && (matches!(within, Within::Array) || starts_key(&input[at + 1..])) {
            return Some(at);
        }
    }
    None
}

/// Whether text after a comma begins another `key:` argument.
fn starts_key(rest: &str) -> bool {
    let rest = rest.trim_start();
    if let Some(quoted) = rest.strip_prefix(QUOTE) {
        return quoted
            .find(QUOTE)
            .is_some_and(|end| quoted[end + QUOTE.len()..].trim_start().starts_with(':'));
    }
    let name = rest
        .find(|c: char| !(c.is_alphanumeric() || matches!(c, '_' | '-' | '.')))
        .unwrap_or(rest.len());
    name > 0 && rest[name..].trim_start().starts_with(':')
}

fn declares_string(schema: Option<&Value>) -> bool {
    match schema.and_then(|schema| schema.get("type")) {
        Some(Value::String(kind)) => kind == "string",
        Some(Value::Array(kinds)) => {
            kinds.iter().any(|kind| kind == "string")
                && !kinds
                    .iter()
                    .any(|kind| matches!(kind.as_str(), Some("number" | "integer" | "boolean")))
        },
        _ => false,
    }
}
