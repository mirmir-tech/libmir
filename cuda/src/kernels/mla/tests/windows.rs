//! The context windows of one sequence longer than the expansion.

use super::super::{LatentExpandedRow, expanded::context_windows};

fn bounds(
    capacity: usize,
    start: usize,
    tokens: usize,
    block: usize,
) -> Option<Vec<(usize, usize, bool)>> {
    let row = LatentExpandedRow { start, tokens };
    context_windows(capacity, row, block).map(|windows| {
        let earlier = windows.earlier.iter().map(|keys| (keys.start, keys.end, false));
        earlier.chain([(windows.last.start, windows.last.end, true)]).collect()
    })
}

#[test]
fn windows_cover_the_context_on_aligned_starts() {
    // A context that fits is one causal window.
    assert_eq!(bounds(192, 50, 100, 16), Some(vec![(0, 150, true)]));
    // The last window starts on a 64-row page and holds the queries.
    assert_eq!(bounds(192, 100, 100, 16), Some(vec![(0, 64, false), (64, 200, true)]));
    assert_eq!(
        bounds(128, 240, 60, 16),
        Some(vec![(0, 128, false), (128, 192, false), (192, 300, true)])
    );
    // 96-row cache blocks align windows to 192 rows.
    assert_eq!(bounds(400, 500, 100, 96), Some(vec![(0, 384, false), (384, 600, true)]));
}

#[test]
fn queries_wider_than_a_window_step_have_no_windows() {
    assert_eq!(bounds(192, 1_000, 129, 16), None);
    assert_eq!(bounds(192, 1_000, 0, 16), None);
    assert_eq!(bounds(100, 1_000, 10, 64), None);
}
