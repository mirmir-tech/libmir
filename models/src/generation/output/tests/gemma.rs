use super::*;

const OPEN: u32 = 30;
const CLOSE: u32 = 31;
const QUOTE: u32 = 32;
const CHANNEL: u32 = 4;
const CHANNEL_END: u32 = 6;

fn gemma() -> Markers {
    Markers {
        channel: vec![CHANNEL],
        channel_end: vec![CHANNEL_END],
        tool_open: vec![(20, ToolSyntax::Xml), (OPEN, ToolSyntax::Gemma)],
        tool_close: vec![(21, ToolSyntax::Xml), (CLOSE, ToolSyntax::Gemma)],
        tool_quote: vec![QUOTE],
        ..Markers::default()
    }
}

fn collect(tokens: impl IntoIterator<Item = Option<GenerationToken>>) -> [String; 3] {
    let mut channels = [String::new(), String::new(), String::new()];
    for token in tokens.into_iter().flatten() {
        let index = match token.channel {
            GenerationChannel::Content => 0,
            GenerationChannel::Reasoning => 1,
            GenerationChannel::ToolCalls => 2,
        };
        channels[index].push_str(&token.text);
    }
    channels
}

/// Special tokens decode to nothing; the payload keeps their spelling.
#[test]
fn gemma_tool_calls_keep_their_protocol_tokens_after_thinking() {
    let mut n = normalizer(gemma());
    let pieces = [
        (CHANNEL, ""),
        (40, "thought\n"),
        (41, "Look it up."),
        (CHANNEL_END, ""),
        (OPEN, ""),
        (42, "call:search{query:"),
        (QUOTE, ""),
        (43, "a, b: c"),
        (QUOTE, ""),
        (44, "}"),
        (CLOSE, ""),
        (OPEN, ""),
        (45, "call:list{}"),
        (CLOSE, ""),
    ];
    let [content, reasoning, tools] = collect(pieces.map(|(id, text)| n.push(id, text.into())));
    assert_eq!(content, "");
    assert_eq!(reasoning, "Look it up.");
    assert_eq!(
        tools,
        "<|tool_call>call:search{query:<|\"|>a, b: c<|\"|>}<tool_call|><|tool_call>call:list{}<tool_call|>"
    );
}

#[test]
fn gemma_quote_outside_a_tool_call_stays_content() {
    let mut n = normalizer(gemma());
    let [content, _, tools] = collect([n.push(QUOTE, String::new()), n.push(40, "plain".into())]);
    assert_eq!(content, "plain");
    assert_eq!(tools, "");
}

#[test]
fn gemma_xml_close_does_not_end_a_gemma_block() {
    let mut n = normalizer(gemma());
    let [content, _, tools] = collect([
        n.push(OPEN, String::new()),
        n.push(21, "</tool_call>".into()),
        n.push(CLOSE, String::new()),
        n.push(40, "after".into()),
    ]);
    assert_eq!(tools, "<|tool_call></tool_call><tool_call|>");
    assert_eq!(content, "after");
}

/// A grammar-routed Gemma thought drops its channel name; tool tokens keep
/// their spelling only on the tool channel.
#[test]
fn constrained_gemma_thought_and_tool_literals() {
    let mut n = normalizer(gemma());
    let tool = Some(GenerationChannel::ToolCalls);
    let [content, reasoning, tools] = collect([
        n.push_literal(CHANNEL, String::new(), None),
        n.push_literal(40, "thought".into(), Some(GenerationChannel::Reasoning)),
        n.push_literal(41, "\nPlan.".into(), Some(GenerationChannel::Reasoning)),
        n.push_literal(CHANNEL_END, String::new(), None),
        n.push_literal(OPEN, String::new(), tool),
        n.push_literal(42, "call:f{a:".into(), tool),
        n.push_literal(QUOTE, String::new(), tool),
        n.push_literal(43, "x".into(), tool),
        n.push_literal(QUOTE, String::new(), tool),
        n.push_literal(44, "}".into(), tool),
        n.push_literal(CLOSE, String::new(), tool),
        n.push_literal(QUOTE, String::new(), Some(GenerationChannel::Content)),
    ]);
    assert_eq!(reasoning, "Plan.");
    assert_eq!(tools, "<|tool_call>call:f{a:<|\"|>x<|\"|>}<tool_call|>");
    assert_eq!(content, "");
}
