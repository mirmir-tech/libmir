//! When expanding a launch's contexts repays its queries.

use super::run::repays;
use crate::kernels::LatentExpandedRow;

const fn row(start: usize, tokens: usize) -> LatentExpandedRow {
    LatentExpandedRow { start, tokens }
}

#[test]
fn one_sequence_repays_from_enough_queries_at_any_depth() {
    assert!(repays(&[row(0, 128)]));
    assert!(repays(&[row(120_000, 2_096)]));
    assert!(!repays(&[row(120_000, 127)]));
    // Short prompts expand whole, as before.
    assert!(repays(&[row(0, 100)]));
    assert!(!repays(&[row(4_000, 100)]));
}

#[test]
fn queries_repay_only_their_own_context() {
    // A lone query over a long context is not paid for by a short row's.
    assert!(!repays(&[row(373, 127), row(4_095, 1)]));
    assert!(repays(&[row(0, 2_096), row(2_096, 2_096)]));
    assert!(repays(&[row(0, 1_000), row(200, 200)]));
}
