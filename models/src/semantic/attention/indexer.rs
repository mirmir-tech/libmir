//! Attention over the keys an indexer selects (Qwen4's sparse attention).

use serde::{Deserialize, Serialize};

/// Keys chosen per query by a lightweight indexer instead of all of them.
///
/// Every `group` consecutive tokens pool their indexer key (one head of
/// `head_dim`, mean, RMS norm, rotated at the group's first position); a
/// query's `heads` indexer queries score each complete group by
/// `Σ relu(q·k) / √head_dim`, and the query attends to the best
/// `budget / group` groups' tokens and to the tokens of its unfinished group.
/// While a query sees at most `budget` complete-group tokens it attends to
/// every earlier token, as dense attention does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeyIndexerSpec {
    pub heads: usize,
    pub head_dim: usize,
    /// Tokens of complete groups a query attends to.
    pub budget: usize,
    /// Tokens pooled into one indexer key.
    pub group: usize,
}

impl KeyIndexerSpec {
    /// Complete groups a query attends to.
    #[must_use]
    pub const fn selected_groups(&self) -> usize {
        self.budget / self.group
    }
}
