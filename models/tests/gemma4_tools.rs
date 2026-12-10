//! Gemma 4 tool calling against a real checkpoint's template and tokenizer
//! (`MODEL`, e.g. a snapshot of `nvidia/Gemma-4-26B-A4B-NVFP4`).

use foundation::conversation::{
    Conversation, FunctionCall, FunctionDefinition, Message, Tool, ToolCall, ToolChoice,
};
use libmir_models::{
    chat::{ChatTemplate, ReasoningMode},
    generation::{GenerationChannel, OutputNormalizer},
    layout::ModelLayout,
    tokenizer::TextTokenizer,
};
use serde_json::json;

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn model() -> Result<(ChatTemplate, TextTokenizer), Box<dyn std::error::Error>> {
    let layout = ModelLayout::inspect(std::path::Path::new(&std::env::var("MODEL")?))?;
    Ok((ChatTemplate::from_layout(&layout)?, TextTokenizer::from_layout(&layout)?))
}

fn message(role: &str, content: &str) -> Message {
    Message {
        role: role.into(),
        content: content.into(),
        reasoning_content: None,
        tool_calls: None,
        tool_call_id: None,
    }
}

fn conversation() -> Conversation {
    let mut assistant = message("assistant", "");
    assistant.tool_calls = Some(vec![ToolCall {
        id: "call00000".into(),
        kind: "function".into(),
        function: FunctionCall {
            name: "get_company_financials".into(),
            arguments: json!({"name":"Anthropic","years":[2025]}),
        },
    }]);
    let mut result = message("tool", "{\"revenue\": \"n/a\"}");
    result.tool_call_id = Some("call00000".into());
    Conversation {
        messages: vec![
            message("system", "Be brief."),
            message("user", "Compare Anthropic and OpenAI."),
            assistant,
            result,
        ],
        tools: vec![Tool {
            kind: "function".into(),
            function: FunctionDefinition {
                name: "get_company_financials".into(),
                description: Some("Financials of a company".into()),
                parameters: json!({"type":"object","properties":{"name":{"type":"string"},"years":{"type":"array","items":{"type":"integer"}}},"required":["name"]}),
            },
        }],
        tool_choice: ToolChoice::Auto,
    }
}

#[test]
#[ignore = "reads a Gemma 4 checkpoint; set MODEL"]
fn renders_calls_and_results_in_the_native_protocol() -> TestResult {
    let (template, _) = model()?;
    let prompt = template.render_with_controls(&conversation(), ReasoningMode::Disabled.into())?;
    let text = &prompt.text;
    assert!(text.contains("<|tool>declaration:get_company_financials{"), "{text}");
    assert!(text.contains(
        "<|tool_call>call:get_company_financials{name:<|\"|>Anthropic<|\"|>,years:[2025]}<tool_call|>"
    ));
    assert!(text.contains(
        "<|tool_response>response:get_company_financials{value:<|\"|>{\"revenue\": \"n/a\"}<|\"|>}<tool_response|>"
    ));
    // The model continues its own turn after the tool result.
    assert!(text.ends_with("<tool_response|>"), "{text}");
    assert!(prompt.tool_prefix.is_none());
    Ok(())
}

#[test]
#[ignore = "reads a Gemma 4 checkpoint; set MODEL"]
fn named_tool_header_follows_the_closed_thought_channel() -> TestResult {
    let (template, _) = model()?;
    let mut request = conversation();
    request.messages.truncate(2);
    request.tool_choice = ToolChoice::Function("get_company_financials".into());
    let disabled = template.render_with_controls(&request, ReasoningMode::Disabled.into())?;
    assert!(
        disabled.text.ends_with(
            "<|turn>model\n<|channel>thought\n<channel|><|tool_call>call:get_company_financials{"
        ),
        "{}",
        disabled.text
    );
    let enabled = template.render_with_controls(&request, ReasoningMode::Enabled.into())?;
    assert!(enabled.tool_prefix.is_none());
    assert!(enabled.text.ends_with("<|turn>model\n"));
    assert_eq!(
        template.named_tool_prefix(&request)?.map(|prefix| prefix.text()),
        Some("<|tool_call>call:get_company_financials{".into())
    );
    Ok(())
}

/// Detokenized output keeps the special tool tokens on the tool channel and
/// reasoning on its own.
#[test]
#[ignore = "reads a Gemma 4 checkpoint; set MODEL"]
fn routes_generated_thought_and_parallel_calls() -> TestResult {
    let (_, tokenizer) = model()?;
    let output = "<|channel>thought\nTwo lookups.<channel|>\
                  <|tool_call>call:get_company_financials{name:<|\"|>Anthropic, Inc.<|\"|>}<tool_call|>\
                  <|tool_call>call:get_company_financials{name:<|\"|>OpenAI<|\"|>}<tool_call|><|tool_response>";
    let ids = tokenizer.encode_with_special_tokens(output, false)?.token_ids;
    assert!(tokenizer.stop_token_ids().contains(ids.last().ok_or("no tokens")?));
    let mut decoder = tokenizer.decoder();
    let mut normalizer = OutputNormalizer::new(&tokenizer, "<|turn>model\n");
    let (mut content, mut reasoning, mut tools) = (String::new(), String::new(), String::new());
    for id in &ids[..ids.len() - 1] {
        let piece = decoder.step(*id)?.unwrap_or_default();
        if let Some(token) = normalizer.push(*id, piece) {
            match token.channel {
                GenerationChannel::Content => content.push_str(&token.text),
                GenerationChannel::Reasoning => reasoning.push_str(&token.text),
                GenerationChannel::ToolCalls => tools.push_str(&token.text),
            }
        }
    }
    assert_eq!(content, "");
    assert_eq!(reasoning, "Two lookups.");
    assert_eq!(
        tools,
        "<|tool_call>call:get_company_financials{name:<|\"|>Anthropic, Inc.<|\"|>}<tool_call|>\
         <|tool_call>call:get_company_financials{name:<|\"|>OpenAI<|\"|>}<tool_call|>"
    );
    Ok(())
}
