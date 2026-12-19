//! Truthful, architecture-aware streaming reasoning channel detector for Q-Synapse.
//!
//! Distinguishes literal emitted DeepSeek `<think>...</think>`, Gemma 4 `<|channel>thought...<channel|>`,
//! and legacy `<|thought>...<thought|>` spans from ordinary response text without fabricating reasoning.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningMarkerKind {
    DeepSeekThink,
    Gemma4Channel,
    LegacyThought,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamingReasoningState {
    pub kind: ReasoningMarkerKind,
    pub is_open: bool,
    pub reasoning_text: String,
    pub answer_text: String,
}

/// Detect an open (not yet closed) reasoning span during active token streaming.
/// Returns `None` when no canonical opening marker is present.
pub fn detect_open_streaming_reasoning(raw: &str) -> Option<StreamingReasoningState> {
    let candidates = [
        (
            "<|channel>thought\n",
            "<channel|>",
            ReasoningMarkerKind::Gemma4Channel,
        ),
        (
            "<|channel>thought",
            "<channel|>",
            ReasoningMarkerKind::Gemma4Channel,
        ),
        ("<think>", "</think>", ReasoningMarkerKind::DeepSeekThink),
        (
            "<|thought>",
            "<thought|>",
            ReasoningMarkerKind::LegacyThought,
        ),
    ];
    let (pos, open_tag, close_tag, kind) = candidates
        .into_iter()
        .filter_map(|(open, close, kind)| raw.find(open).map(|p| (p, open, close, kind)))
        .min_by_key(|&(p, _, _, _)| p)?;
    let start = pos + open_tag.len();
    if raw[start..].contains(close_tag) {
        return None;
    }
    Some(StreamingReasoningState {
        kind,
        is_open: true,
        reasoning_text: raw[start..].to_owned(),
        answer_text: raw[..pos].to_owned(),
    })
}

/// Friendly human-readable label for the detected reasoning channel.
pub fn reasoning_label(kind: ReasoningMarkerKind, is_open: bool) -> &'static str {
    match (kind, is_open) {
        (ReasoningMarkerKind::Gemma4Channel, true) => {
            "Reasoning in progress · Gemma 4 <|channel>thought…"
        }
        (ReasoningMarkerKind::Gemma4Channel, false) => "Thought · Gemma 4 <|channel>thought",
        (ReasoningMarkerKind::DeepSeekThink, true) => "Reasoning in progress · <think>…",
        (ReasoningMarkerKind::DeepSeekThink, false) => "Thought · <think>",
        (ReasoningMarkerKind::LegacyThought, true) => "Reasoning in progress · <|thought>…",
        (ReasoningMarkerKind::LegacyThought, false) => "Thought · <|thought>",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_open_deepseek_and_gemma_streaming_spans() {
        let ds = detect_open_streaming_reasoning("<think>step 1").unwrap();
        assert_eq!(ds.kind, ReasoningMarkerKind::DeepSeekThink);
        assert!(ds.is_open);
        assert_eq!(ds.reasoning_text, "step 1");

        let g4 = detect_open_streaming_reasoning("<|channel>thought\nchecking").unwrap();
        assert_eq!(g4.kind, ReasoningMarkerKind::Gemma4Channel);
        assert_eq!(g4.reasoning_text, "checking");

        assert!(detect_open_streaming_reasoning("<think>done</think>final").is_none());
        assert!(
            detect_open_streaming_reasoning("Ordinary analytical prose without tags.").is_none()
        );
    }
}
