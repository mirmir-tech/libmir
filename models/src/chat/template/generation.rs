//! Hugging Face's `{% generation %} … {% endgeneration %}` block, which
//! transformers' `AssistantTracker` extension adds to Jinja to mark the
//! assistant tokens for training masks. Rendering is unchanged by it, so it
//! becomes an always-true `if` that keeps each tag's whitespace control.

/// The template with every generation block tag rewritten.
pub(super) fn untag(body: &str) -> String {
    let mut output = String::with_capacity(body.len());
    let mut rest = body;
    while let Some(start) = rest.find("{%") {
        let (before, tag) = rest.split_at(start);
        output.push_str(before);
        let Some(end) = tag.find("%}") else {
            break;
        };
        let inner = &tag[2..end];
        let open = inner.strip_prefix('-').map_or(("{%", inner), |inner| ("{%-", inner));
        let close = open.1.strip_suffix('-').map_or((open.1, "%}"), |inner| (inner, "-%}"));
        match close.0.trim() {
            "generation" => output.extend([open.0, " if true ", close.1]),
            "endgeneration" => output.extend([open.0, " endif ", close.1]),
            _ => output.push_str(&tag[..end + 2]),
        }
        rest = &tag[end + 2..];
    }
    output.push_str(rest);
    output
}
