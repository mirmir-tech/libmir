#![allow(
    clippy::literal_string_with_formatting_args,
    reason = "Gemma calls spell their braces literally"
)]

use foundation::conversation::{FunctionDefinition, Tool};
use serde_json::{Value, json};

use super::*;

fn tool(name: &str, parameters: Value) -> Tool {
    Tool {
        kind: "function".into(),
        function: FunctionDefinition {
            name: name.into(),
            description: None,
            parameters,
        },
    }
}

fn conversation() -> Conversation {
    Conversation {
        tools: vec![
            tool(
                "list_offers",
                json!({"type":"object","properties":{"active_only":{"type":"boolean"}}}),
            ),
            tool(
                "search_knowledge",
                json!({"type":"object","properties":{"query":{"type":"string"},"limit":{"type":"integer"}},"required":["query"]}),
            ),
            tool(
                "get_company_financials",
                json!({"type":"object","properties":{"name":{"type":"string"}}}),
            ),
            tool(
                "plan",
                json!({"type":"object","properties":{
                    "ticker":{"type":"string"},
                    "steps":{"type":"array","items":{"type":"object","properties":{"title":{"type":"string"},"weight":{"type":"number"}}}},
                    "meta":{"type":"object"}
                }}),
            ),
        ],
        tool_choice: ToolChoice::Auto,
        ..Default::default()
    }
}

fn calls(payload: &str) -> Result<Vec<(String, Value)>> {
    let normalized = normalize(payload, &conversation())?;
    Ok(ToolCall::parse_mistral(&normalized)
        .map_err(ToolCallError::Malformed)?
        .into_iter()
        .map(|call| (call.function.name, call.function.arguments))
        .collect())
}

fn one(payload: &str) -> Result<Value> {
    let mut calls = calls(payload)?;
    assert_eq!(calls.len(), 1);
    Ok(calls.remove(0).1)
}

#[test]
fn single_call_with_a_boolean() -> Result<()> {
    let arguments = one("<|tool_call>call:list_offers{active_only:true}<tool_call|>")?;
    assert_eq!(arguments, json!({"active_only":true}));
    assert_eq!(one("<|tool_call>call:list_offers{}<tool_call|>")?, json!({}));
    Ok(())
}

#[test]
fn quoted_strings_keep_spaces_colons_quotes_and_brackets() -> Result<()> {
    let text = r#"pre-ipo: "fund" deck, {v2} [draft] a,b:c"#;
    let payload = format!(
        "<|tool_call>call:search_knowledge{{limit:5,query:<|\"|>{text}<|\"|>}}<tool_call|>"
    );
    assert_eq!(one(&payload)?, json!({"query": text, "limit": 5}));
    Ok(())
}

/// Unquoted text, as when the delimiters were lost, stays one string up to
/// the next `key:`; a property declared string keeps numeric spelling.
#[test]
fn bare_values_fall_back_to_text() -> Result<()> {
    assert_eq!(
        one("<|tool_call>call:search_knowledge{query:pre-ipo fund deck}<tool_call|>")?,
        json!({"query":"pre-ipo fund deck"})
    );
    assert_eq!(
        one("<|tool_call>call:search_knowledge{query:Paris, France,limit:3}<tool_call|>")?,
        json!({"query":"Paris, France","limit":3})
    );
    assert_eq!(
        one("<|tool_call>call:search_knowledge{query:2023}<tool_call|>")?,
        json!({"query":"2023"})
    );
    Ok(())
}

#[test]
fn parallel_calls_in_one_turn() -> Result<()> {
    let payload = "<|tool_call>call:get_company_financials{name:<|\"|>Anthropic<|\"|>}<tool_call|>\
                   <|tool_call>call:get_company_financials{name:<|\"|>OpenAI<|\"|>}<tool_call|>";
    let parsed = calls(payload)?;
    assert_eq!(
        parsed,
        vec![
            ("get_company_financials".into(), json!({"name":"Anthropic"})),
            ("get_company_financials".into(), json!({"name":"OpenAI"})),
        ]
    );
    let ids = ToolCall::parse_mistral(&normalize(payload, &conversation())?)
        .map_err(ToolCallError::Malformed)?
        .into_iter()
        .map(|call| call.id)
        .collect::<Vec<_>>();
    assert_eq!(ids, ["call00000", "call00001"]);
    Ok(())
}

#[test]
fn nested_objects_arrays_numbers_and_null() -> Result<()> {
    let payload = "<|tool_call>call:plan{meta:{<|\"|>source key<|\"|>:<|\"|>a:b<|\"|>,depth:-2.5e1,none:null,tags:[<|\"|>x, y<|\"|>,7,false]},\
                   steps:[{title:<|\"|>Check {ARR}<|\"|>,weight:0.25},{title:<|\"|>Report<|\"|>,weight:1}],ticker:<|\"|>MSFT<|\"|>}<tool_call|>";
    assert_eq!(
        one(payload)?,
        json!({
            "meta":{"source key":"a:b","depth":-25.0,"none":null,"tags":["x, y",7,false]},
            "steps":[{"title":"Check {ARR}","weight":0.25},{"title":"Report","weight":1}],
            "ticker":"MSFT"
        })
    );
    Ok(())
}

#[test]
fn json_spelled_strings_are_accepted() -> Result<()> {
    assert_eq!(
        one(r#"<|tool_call>call:search_knowledge{"query":"say \"hi\""}<tool_call|>"#)?,
        json!({"query":"say \"hi\""})
    );
    Ok(())
}

/// A generation that ends right after a complete call still yields it;
/// anything incomplete or ambiguous is rejected, never repaired.
#[test]
fn truncated_or_malformed_calls_are_rejected() -> Result<()> {
    assert_eq!(
        one("<|tool_call>call:list_offers{active_only:false}")?,
        json!({"active_only":false})
    );
    for payload in [
        "<|tool_call>call:search_knowledge{query:<|\"|>open",
        "<|tool_call>call:search_knowledge{query:",
        "<|tool_call>call:search_knowledge{query:x",
        "<|tool_call>call:search_knowledge",
        "<|tool_call>search_knowledge{query:x}<tool_call|>",
        "<|tool_call>call:search_knowledge{query:x}junk",
        "<|tool_call>call:search_knowledge{query:x,query:y}<tool_call|>",
        "<|tool_call>call:bad name{}<tool_call|>",
        "<|tool_call>call:unknown{}<tool_call|>",
        "<|tool_call>call:plan{steps:[{title:x}}<tool_call|>",
    ] {
        assert!(normalize(payload, &conversation()).is_err(), "accepted {payload:?}");
    }
    Ok(())
}

#[test]
fn tool_choice_still_applies() {
    let payload = "<|tool_call>call:list_offers{}<tool_call|>";
    let mut request = conversation();
    request.tool_choice = ToolChoice::Function("search_knowledge".into());
    assert!(normalize(payload, &request).is_err());
    request.tool_choice = ToolChoice::None;
    assert!(normalize(payload, &request).is_err());
}
