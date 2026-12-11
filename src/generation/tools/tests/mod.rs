use foundation::conversation::{FunctionDefinition, Tool};
use serde_json::json;

use super::*;

fn conversation() -> Conversation {
    Conversation {
        tools: vec![Tool {
            kind: "function".into(),
            function: FunctionDefinition {
                name: "emit".into(),
                description: None,
                parameters: json!({"type":"object","properties":{"name":{"type":"string"},"year":{"type":"integer"},"items":{"type":"array"},"exhaustive":{"type":"boolean"}},"required":["name","year","items"]}),
            },
        }],
        tool_choice: ToolChoice::Function("emit".into()),
        ..Default::default()
    }
}

#[test]
fn normalizes_xml_to_openai_calls_without_losing_argument_types() -> Result<()> {
    let input = "<tool_call>\n<function=emit>\n<parameter=name>\n2023\n</parameter>\n<parameter=year>2023</parameter>\n<parameter=items>[{\"value\":4.5,\"known\":true,\"missing\":null}]</parameter>\n</function>\n</tool_call>";
    let normalized = normalize(input, &conversation())?;
    let calls = ToolCall::parse_mistral(&normalized).map_err(ToolCallError::Malformed)?;
    assert_eq!(
        calls[0].function.arguments,
        json!({"name":"2023","year":2023,"items":[{"value":4.5,"known":true,"missing":null}]})
    );
    Ok(())
}

#[test]
fn supports_json_tools_and_rejects_missing_or_wrong_required_calls() -> Result<()> {
    let request = conversation();
    let body = r#"[{"name":"emit","arguments":{"name":"n","year":2023,"items":[]}}]"#;
    let expected = json!({"name":"n","year":2023,"items":[]});
    for payload in [body.to_owned(), format!("<tool_call>{}</tool_call>", &body[1..body.len() - 1])]
    {
        let calls = ToolCall::parse_mistral(&normalize(&payload, &request)?)
            .map_err(ToolCallError::Malformed)?;
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "emit");
        assert_eq!(calls[0].function.arguments, expected);
    }
    assert!(normalize("", &request).is_err());
    assert!(normalize(&body.replace("emit", "wrong"), &request).is_err());
    assert!(normalize(body, &Conversation { tool_choice: ToolChoice::None, ..request }).is_err());
    Ok(())
}

#[test]
fn never_accepts_truncated_or_ambiguous_xml() {
    for input in [
        "<tool_call><function=emit>",
        "<tool_call><function=emit></function></tool_call>",
        "<tool_call><function=emit><parameter=year>not a number</parameter></function></tool_call>",
        "<tool_call><function=emit><parameter=year>2023</parameter><parameter=year>2024</parameter></function></tool_call>",
        "<tool_call><function=emit><parameter=unknown>x</parameter></function></tool_call>",
    ] {
        assert!(normalize(input, &conversation()).is_err());
    }
}

#[test]
fn malformed_nested_argument_reports_local_context_without_repairing_output() -> Result<()> {
    let input = "<tool_call><function=emit><parameter=name>valid</parameter><parameter=year>2023</parameter><parameter=items>[{\"value\":1 \"other\":2}]</parameter></function></tool_call>";
    let error = normalize(input, &conversation())
        .err()
        .ok_or_else(|| invalid("malformed JSON was accepted"))?;
    let Error::InvalidToolCall(detail) = error else {
        return Err(error);
    };
    let message = detail.to_string();
    assert!(message.contains("expected `,` or `}`"));
    assert!(message.contains("untrusted"));
    assert!(message.contains("other"));
    assert!(!message.contains("<parameter=name>"));
    Ok(())
}

#[test]
fn json_string_tags_do_not_terminate_tool_envelopes() -> Result<()> {
    let expected = json!({"name":"x </parameter> </function> </tool_call>","year":2023,"items":[{"text":"</tool_call>"}]});
    let xml = format!(
        "<tool_call><function=emit><parameter=name>{}</parameter><parameter=year>2023</parameter><parameter=items>{}</parameter></function></tool_call>",
        expected["name"], expected["items"]
    );
    let json_call =
        format!("<tool_call>{}</tool_call>", json!({"name":"emit","arguments":expected}));
    for text in [xml, json_call] {
        let parsed = normalize(&text, &conversation())?;
        let calls = ToolCall::parse_mistral(&parsed).map_err(ToolCallError::Malformed)?;
        assert_eq!(calls[0].function.arguments, expected);
    }
    Ok(())
}

#[test]
fn declared_booleans_accept_python_spelling_only() -> Result<()> {
    let call = |exhaustive: &str, year: &str| {
        format!(
            "<tool_call><function=emit><parameter=name>n</parameter><parameter=year>{year}</parameter><parameter=items>[]</parameter><parameter=exhaustive>{exhaustive}</parameter></function></tool_call>"
        )
    };
    for (spelling, value) in [("False", false), ("TRUE", true), ("false", false)] {
        let normalized = normalize(&call(spelling, "2023"), &conversation())?;
        let calls = ToolCall::parse_mistral(&normalized).map_err(ToolCallError::Malformed)?;
        assert_eq!(calls[0].function.arguments["exhaustive"], json!(value));
    }
    assert!(normalize(&call("False", "True"), &conversation()).is_err());
    assert!(normalize(&call("no", "2023"), &conversation()).is_err());
    Ok(())
}
mod gemma;
