use super::{GenerationChannel, State};

pub(super) fn prompt_requests_reasoning(prompt: &str) -> bool {
    unmatched(prompt, "<think>", "</think>")
        || unmatched(prompt, "<|analysis|>", "<|final|>")
        || unmatched(prompt, "<|channel>thought", "<channel|>")
        || unmatched(prompt, "<|channel|>analysis", "<|end|>")
}

fn unmatched(text: &str, start: &str, end: &str) -> bool {
    text.rfind(start)
        .is_some_and(|start| text.rfind(end).is_none_or(|end| start > end))
}

pub(super) const fn channel(state: &State) -> GenerationChannel {
    match state {
        State::Reasoning | State::ConstrainedReasoning(_) => GenerationChannel::Reasoning,
        State::ToolCalls | State::ToolBlock(_) | State::ConstrainedToolCalls => {
            GenerationChannel::ToolCalls
        },
        State::Content | State::RoleName | State::ChannelName(_) => GenerationChannel::Content,
    }
}

pub(super) fn named_channel(name: &str) -> GenerationChannel {
    match name.trim().to_ascii_lowercase().as_str() {
        "analysis" | "reasoning" | "thought" => GenerationChannel::Reasoning,
        "tool" | "tool_calls" => GenerationChannel::ToolCalls,
        _ => GenerationChannel::Content,
    }
}

pub(super) const fn state(channel: GenerationChannel) -> State {
    match channel {
        GenerationChannel::Content => State::Content,
        GenerationChannel::Reasoning => State::Reasoning,
        GenerationChannel::ToolCalls => State::ToolCalls,
    }
}
