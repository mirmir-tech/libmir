//! When expanding a launch's contexts repays its queries.

use super::run::{repays, windows_repay};
use crate::kernels::{LatentExpandedRow, LatentSegment, latent_segments};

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

#[test]
fn long_rows_attend_in_windows_beside_absorbed_rows() {
    let rows = [row(98_000, 2_048), row(4_000, 1), row(60_000, 1)];
    assert_eq!(
        latent_segments(&rows, windows_repay),
        Some(vec![
            LatentSegment::Windows { sequence: 0, queries: 0..2_048 },
            LatentSegment::Absorbed { queries: 2_048..2_050 },
        ])
    );
    let rows = [row(9_000, 30), row(50_000, 1_000), row(0, 900), row(7_000, 1)];
    assert_eq!(
        latent_segments(&rows, windows_repay),
        Some(vec![
            LatentSegment::Absorbed { queries: 0..30 },
            LatentSegment::Windows { sequence: 1, queries: 30..1_030 },
            LatentSegment::Windows { sequence: 2, queries: 1_030..1_930 },
            LatentSegment::Absorbed { queries: 1_930..1_931 },
        ])
    );
    assert_eq!(latent_segments(&[row(9_000, 30), row(50_000, 1)], windows_repay), None);
}
