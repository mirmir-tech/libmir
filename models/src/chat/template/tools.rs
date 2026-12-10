use foundation::conversation::{Conversation, ToolChoice};

use super::ReasoningMode;
use crate::{ModelsError, error::Result};

/// The native block a model wraps each tool call in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolSyntax {
    /// `<tool_call>\n<function=name>\n<parameter=key>value</parameter>…`
    /// (Qwen 3.5+, Nemotron-H).
    Xml,
    /// `<|tool_call>call:name{key:value,…}<tool_call|>` (Gemma 4), with
    /// strings between `<|"|>` tokens.
    Gemma,
}

impl ToolSyntax {
    /// Gemma 4's string delimiter, one atomic token.
    pub const GEMMA_QUOTE: &str = "<|\"|>";

    #[must_use]
    pub const fn open(self) -> &'static str {
        match self {
            Self::Xml => "<tool_call>",
            Self::Gemma => "<|tool_call>",
        }
    }

    #[must_use]
    pub const fn close(self) -> &'static str {
        match self {
            Self::Xml => "</tool_call>",
            Self::Gemma => "<tool_call|>",
        }
    }

    /// The syntax a chat template renders assistant tool calls in.
    fn of_template(body: &str) -> Option<Self> {
        if body.contains("<tool_call>") && body.contains("<function=") {
            Some(Self::Xml)
        } else if body.contains("<|tool_call>call:") {
            Some(Self::Gemma)
        } else {
            None
        }
    }
}

/// A native tool-call header for one explicitly named function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallPrefix {
    pub syntax: ToolSyntax,
    pub name: String,
}

impl ToolCallPrefix {
    #[must_use]
    pub fn text(&self) -> String {
        let name = &self.name;
        match self.syntax {
            ToolSyntax::Xml => format!("<tool_call>\n<function={name}>\n"),
            ToolSyntax::Gemma => format!("<|tool_call>call:{name}{{"),
        }
    }
}

/// The named tool's header, when the template's tool syntax is known.
/// Unless reasoning is disabled the model may reason first, so the header is
/// returned for the grammar to emit rather than added to the prompt.
pub(super) fn prefix(
    template: Option<&str>,
    conversation: &Conversation,
    reasoning: ReasoningMode,
) -> Result<Option<ToolCallPrefix>> {
    let ToolChoice::Function(name) = &conversation.tool_choice else {
        return Ok(None);
    };
    if !conversation.tools.iter().any(|tool| tool.function.name == *name) {
        return Err(ModelsError::InvalidConfig("named tool is absent from tools".into()));
    }
    // Preserve explicit/default reasoning. Only start the named function once
    // the no-thinking assistant prefix has already closed the reasoning block.
    let Some(syntax) = template.and_then(ToolSyntax::of_template) else {
        return Ok(None);
    };
    if reasoning != ReasoningMode::Disabled {
        return Ok(None);
    }
    named(syntax, name).map(Some)
}

/// The named tool's header in the template's syntax, wherever it goes.
pub(super) fn named_prefix(
    template: Option<&str>,
    conversation: &Conversation,
) -> Result<Option<ToolCallPrefix>> {
    let ToolChoice::Function(name) = &conversation.tool_choice else {
        return Ok(None);
    };
    let Some(syntax) = template.and_then(ToolSyntax::of_template) else {
        return Ok(None);
    };
    if !conversation.tools.iter().any(|tool| tool.function.name == *name) {
        return Err(ModelsError::InvalidConfig("named tool is absent from tools".into()));
    }
    named(syntax, name).map(Some)
}

fn named(syntax: ToolSyntax, name: &str) -> Result<ToolCallPrefix> {
    if name.is_empty()
        || !name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-' | b'.'))
    {
        return Err(ModelsError::InvalidConfig("named tool has an invalid name".into()));
    }
    Ok(ToolCallPrefix { syntax, name: name.to_owned() })
}
