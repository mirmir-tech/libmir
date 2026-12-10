#![allow(
    clippy::literal_string_with_formatting_args,
    reason = "Gemma calls spell their braces literally"
)]

use llguidance::{Matcher, ParserFactory, api::TopLevelGrammar};
use serde_json::{Value, json};

use super::{super::grammar::gemma, TestResult};
use crate::model::constraints::tool_tokenizer;

const OPEN: u32 = 257;
const CLOSE: u32 = 258;
const QUOTE: u32 = 259;
const MARKERS: [(&str, u32); 3] =
    [("<|tool_call>", OPEN), ("<tool_call|>", CLOSE), ("<|\"|>", QUOTE)];

fn factory() -> TestResult<ParserFactory> {
    let mut vocab = serde_json::Map::new();
    let mut next = 256_u32;
    for byte in 0..256_u32 {
        let visible = (33..=126).contains(&byte) || (161..=172).contains(&byte) || byte >= 174;
        let point = if visible {
            byte
        } else {
            let value = next;
            next += 1;
            value
        };
        let character = char::from_u32(point).ok_or("invalid test alphabet")?;
        vocab.insert(character.to_string(), json!(byte));
    }
    let mut added = vec![
        json!({"id":256,"content":"<eos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}),
    ];
    vocab.insert("<eos>".into(), json!(256));
    for (text, id) in MARKERS {
        vocab.insert(text.into(), json!(id));
        added.push(json!({"id":id,"content":text,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}));
    }
    let serialized = json!({
        "version":"1.0", "truncation":null,"padding":null,"normalizer":null,"post_processor":null,
        "added_tokens":added,
        "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
        "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
        "model":{"type":"BPE","vocab":vocab,"merges":[]}
    });
    let env = tool_tokenizer(&serialized.to_string(), 260, &[256])?;
    Ok(ParserFactory::new_simple(&env)?)
}

/// Text tokens between atomic marker tokens.
fn tokens(factory: &ParserFactory, text: &str) -> Vec<u32> {
    let mut ids = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let next = MARKERS
            .iter()
            .filter_map(|(marker, id)| rest.find(marker).map(|at| (at, *marker, *id)))
            .min_by_key(|(at, _, _)| *at);
        let (at, marker, id) = next.unwrap_or((rest.len(), "", 0));
        ids.extend(factory.tok_env().tokenize(&rest[..at]));
        if marker.is_empty() {
            break;
        }
        ids.push(id);
        rest = &rest[at + marker.len()..];
    }
    ids
}

fn grammar(schema: &Value, prefilled: bool) -> TestResult<String> {
    let tokens = gemma::Tokens {
        open: (!prefilled).then_some(OPEN),
        close: CLOSE,
        quote: QUOTE,
    };
    Ok(gemma::compile(schema, "plan", &tokens)?)
}

fn accepts(schema: &Value, prefilled: bool, text: &str) -> TestResult<bool> {
    let factory = factory()?;
    let parser = factory.create_parser(TopLevelGrammar::from_lark(grammar(schema, prefilled)?));
    let mut matcher = Matcher::new(parser);
    assert!(matcher.grammar_warnings().is_empty(), "{:?}", matcher.grammar_warnings());
    for token in tokens(&factory, text) {
        if !matcher.compute_mask()?.is_allowed(token) {
            return Ok(false);
        }
        matcher.consume_token(token)?;
    }
    Ok(matcher.is_accepting()?)
}

fn schema() -> Value {
    json!({"type":"object","required":["query","mode"],"additionalProperties":false,"properties":{
        "query":{"type":"string"},
        "mode":{"enum":["fast","deep research"]},
        "limit":{"type":"integer","minimum":1,"maximum":50},
        "exact":{"type":"boolean"},
        "tags":{"type":"array","items":{"type":"string"},"maxItems":2},
        "filter":{"type":"object","required":["year"],"properties":{"year":{"type":["integer","null"]},"region":{"type":"string"}}},
        "code":{"type":"string","pattern":"^[A-Z]{3}$"}
    }})
}

const VALID: &str = "code:\"ABC\",exact:false,filter:{region:<|\"|>EU: north, \"west\"<|\"|>,year:null},limit:5,mode:<|\"|>deep research<|\"|>,query:<|\"|>pre-ipo {fund} deck<|\"|>,tags:[<|\"|>a<|\"|>,<|\"|><|\"|>]}<tool_call|>";

#[test]
fn native_call_follows_the_schema_in_sorted_order() -> TestResult {
    assert!(accepts(&schema(), true, VALID)?);
    assert!(accepts(&schema(), false, &format!("<|tool_call>call:plan{{{VALID}"))?);
    assert!(accepts(
        &schema(),
        true,
        "mode:<|\"|>fast<|\"|>,query:<|\"|><|\"|>}<tool_call|>"
    )?);
    Ok(())
}

#[test]
fn native_call_rejects_schema_violations() -> TestResult {
    for bad in [
        // Missing required `query`.
        "mode:<|\"|>fast<|\"|>}<tool_call|>",
        // Not in the enum.
        "mode:<|\"|>slow<|\"|>,query:<|\"|>q<|\"|>}<tool_call|>",
        // JSON quotes where the native delimiter belongs.
        "mode:<|\"|>fast<|\"|>,query:\"q\"}<tool_call|>",
        // Out of range, and a string for an integer.
        "limit:99,mode:<|\"|>fast<|\"|>,query:<|\"|>q<|\"|>}<tool_call|>",
        "limit:<|\"|>5<|\"|>,mode:<|\"|>fast<|\"|>,query:<|\"|>q<|\"|>}<tool_call|>",
        // Unsorted, undeclared, too many items, pattern mismatch.
        "query:<|\"|>q<|\"|>,mode:<|\"|>fast<|\"|>}<tool_call|>",
        "extra:1,mode:<|\"|>fast<|\"|>,query:<|\"|>q<|\"|>}<tool_call|>",
        "mode:<|\"|>fast<|\"|>,query:<|\"|>q<|\"|>,tags:[<|\"|>a<|\"|>,<|\"|>b<|\"|>,<|\"|>c<|\"|>]}<tool_call|>",
        "code:\"abc\",mode:<|\"|>fast<|\"|>,query:<|\"|>q<|\"|>}<tool_call|>",
        // A nested object missing its required key, and a missing close token.
        "filter:{},mode:<|\"|>fast<|\"|>,query:<|\"|>q<|\"|>}<tool_call|>",
        "mode:<|\"|>fast<|\"|>,query:<|\"|>q<|\"|>}",
    ] {
        assert!(!accepts(&schema(), true, bad)?, "accepted {bad:?}");
    }
    // Without the prefilled header the grammar must emit it.
    assert!(!accepts(&schema(), false, VALID)?);
    Ok(())
}

#[test]
fn unconstrained_values_take_any_native_value() -> TestResult {
    let schema = json!({"type":"object","properties":{"meta":{"type":"object"},"any":{}}});
    assert!(accepts(
        &schema,
        true,
        "any:[1,<|\"|>x<|\"|>,{k:true}],meta:{a:{b:[null,-2.5e3]},c:<|\"|>d<|\"|>}}<tool_call|>"
    )?);
    assert!(!accepts(&schema, true, "meta:{\"a\":1}}<tool_call|>")?);
    Ok(())
}

/// What the grammar admits, the call parser reads back as schema-valid JSON.
#[test]
fn generated_calls_parse_into_valid_arguments() -> TestResult {
    use foundation::conversation::{Conversation, FunctionDefinition, Tool, ToolCall, ToolChoice};
    let conversation = Conversation {
        tools: vec![Tool {
            kind: "function".into(),
            function: FunctionDefinition {
                name: "plan".into(),
                description: None,
                parameters: schema(),
            },
        }],
        tool_choice: ToolChoice::Function("plan".into()),
        ..Default::default()
    };
    let payload = format!("<|tool_call>call:plan{{{VALID}");
    let normalized = crate::generation::tools::normalize(&payload, &conversation)?;
    let calls = ToolCall::parse_mistral(&normalized)?;
    let arguments = &calls[0].function.arguments;
    assert_eq!(arguments["filter"], json!({"region":"EU: north, \"west\"","year":null}));
    assert_eq!(arguments["query"], json!("pre-ipo {fund} deck"));
    assert_eq!(arguments["tags"], json!(["a", ""]));
    assert!(jsonschema::validator_for(&schema())?.is_valid(arguments));
    Ok(())
}
