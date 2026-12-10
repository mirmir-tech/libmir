use std::collections::BTreeMap;

use tokenizers::Tokenizer;

use crate::chat::ToolSyntax;

#[derive(Debug, Clone, Default)]
pub struct OutputMarkerIds {
    pub reasoning: Vec<u32>,
    pub content: Vec<u32>,
    pub turn_start: Vec<u32>,
    pub channel: Vec<u32>,
    pub channel_body: Vec<u32>,
    pub channel_end: Vec<u32>,
    pub tool_calls: Vec<u32>,
    /// Atomic tokens opening a native tool-call block.
    pub tool_open: Vec<(u32, ToolSyntax)>,
    /// Atomic tokens closing a native tool-call block.
    pub tool_close: Vec<(u32, ToolSyntax)>,
    /// Gemma 4's `<|"|>` string delimiter inside a tool call.
    pub tool_quote: Vec<u32>,
}

impl OutputMarkerIds {
    #[must_use]
    pub fn opens_tool(&self, id: u32) -> Option<ToolSyntax> {
        self.tool_open.iter().find(|(open, _)| *open == id).map(|(_, syntax)| *syntax)
    }

    #[must_use]
    pub fn closes_tool(&self, id: u32, syntax: ToolSyntax) -> bool {
        self.tool_close.contains(&(id, syntax))
    }

    /// The literal spelling of a tool-call protocol token. Special tokens
    /// decode to nothing, yet the tool-call payload needs their text.
    #[must_use]
    pub fn tool_literal(&self, id: u32) -> Option<&'static str> {
        if let Some(syntax) = self.opens_tool(id) {
            return Some(syntax.open());
        }
        if let Some((_, syntax)) = self.tool_close.iter().find(|(close, _)| *close == id) {
            return Some(syntax.close());
        }
        self.tool_quote.contains(&id).then_some(ToolSyntax::GEMMA_QUOTE)
    }
}

pub(super) struct ProtocolTokenIds {
    pub(super) stop: Vec<u32>,
    pub(super) output: OutputMarkerIds,
}

impl ProtocolTokenIds {
    pub(super) fn resolve(
        tokenizer: &Tokenizer,
        added: &BTreeMap<String, u32>,
        configured_stop: &[u32],
        eos: &[u32],
    ) -> Self {
        Self {
            stop: stop_ids(tokenizer, configured_stop, eos),
            output: OutputMarkerIds {
                reasoning: ids(
                    tokenizer,
                    added,
                    &["<think>", "<|think|>", "<|analysis|>", "<|reasoning|>"],
                ),
                content: ids(tokenizer, added, &["</think>", "<|final|>", "<|content|>"]),
                turn_start: ids(tokenizer, added, &["<|start|>"]),
                channel: ids(tokenizer, added, &["<|channel>", "<|channel|>"]),
                channel_body: ids(tokenizer, added, &["<|message|>"]),
                channel_end: ids(tokenizer, added, &["<channel|>", "<|end|>", "<|return|>"]),
                tool_calls: ids(tokenizer, added, &["[TOOL_CALLS]"]),
                tool_open: syntax_ids(tokenizer, added, ToolSyntax::open),
                tool_close: syntax_ids(tokenizer, added, ToolSyntax::close),
                tool_quote: ids(tokenizer, added, &[ToolSyntax::GEMMA_QUOTE]),
            },
        }
    }
}

fn ids(tokenizer: &Tokenizer, added: &BTreeMap<String, u32>, tokens: &[&str]) -> Vec<u32> {
    tokens
        .iter()
        .filter_map(|token| added.get(*token).copied().or_else(|| tokenizer.token_to_id(token)))
        .collect()
}

fn syntax_ids(
    tokenizer: &Tokenizer,
    added: &BTreeMap<String, u32>,
    spelling: fn(ToolSyntax) -> &'static str,
) -> Vec<(u32, ToolSyntax)> {
    [ToolSyntax::Xml, ToolSyntax::Gemma]
        .into_iter()
        .filter_map(|syntax| Some((ids(tokenizer, added, &[spelling(syntax)]).pop()?, syntax)))
        .collect()
}

fn stop_ids(tokenizer: &Tokenizer, configured: &[u32], eos: &[u32]) -> Vec<u32> {
    let mut ids = configured.to_vec();
    extend_unique(&mut ids, eos.iter().copied());
    extend_unique(
        &mut ids,
        [
            "<eos>",
            "</s>",
            "<|endoftext|>",
            "<|im_end|>",
            "<end_of_turn>",
            "<turn|>",
            "<|eot_id|>",
            // Llama 4's turn and message ends (its `generation_config.json`).
            "<|eot|>",
            "<|eom|>",
            "<|end_of_text|>",
            "<|tool_response>",
        ]
        .into_iter()
        .filter_map(|token| tokenizer.token_to_id(token)),
    );
    // Phi-3 ends its turns with `<|end|>`; Harmony (gpt-oss) ends only a
    // message with it and stops at `<|return|>` or `<|call|>`, as llama.cpp
    // `llama_vocab::impl::load` distinguishes.
    if tokenizer.token_to_id("<|return|>").is_none()
        && let Some(end) = tokenizer.token_to_id("<|end|>")
    {
        extend_unique(&mut ids, [end]);
    }
    ids
}

fn extend_unique(ids: &mut Vec<u32>, values: impl IntoIterator<Item = u32>) {
    for id in values {
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
}

#[cfg(test)]
mod tests;
