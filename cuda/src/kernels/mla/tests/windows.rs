//! The context windows of one sequence longer than the expansion.

use models::layout::RotaryPairing;

use super::{
    super::{LatentExpandedRow, LatentUpLayout, expanded::context_windows},
    Scenario, run, spec,
};
use crate::Result;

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

/// One sequence over a context longer than the expansion holds, in windows
/// of 128 rows: the first chunk fits, later ones span two to three windows
/// (the earlier ones unmasked), and the last token attends alone; the
/// 192-wide `DeepSeek` keys and Kimi Linear's unrotated ones.
#[test]
fn windowed_prefill_matches_expanded_attention() -> Result<()> {
    for (rotary, layout) in
        [(Some(RotaryPairing::Interleaved), LatentUpLayout::Split), (None, LatentUpLayout::Fused)]
    {
        run(&Scenario {
            spec: spec(16, rotary, 60, 1),
            lengths: vec![320],
            launches: [0, 60, 120, 180, 240, 300, 319, 320]
                .windows(2)
                .map(|bounds| vec![(0, bounds[0]..bounds[1])])
                .collect(),
            rope_scale: 0.9,
            temperature: None,
            layout,
            expansion: Some(128),
        })?;
    }
    Ok(())
}

/// Decode rows before and after a prefill row whose context takes several
/// windows, in one launch; the sequences' block tables differ.
#[test]
fn windowed_prefill_beside_decode_matches_expanded_attention() -> Result<()> {
    // Sixteen heads attend on the tensor-core kernels, ten on the warp one.
    for (heads, rotary, layout) in [
        (16, Some(RotaryPairing::Interleaved), LatentUpLayout::Split),
        (16, None, LatentUpLayout::Fused),
        (10, None, LatentUpLayout::Split),
    ] {
        // Every launch holds sequence 0 and 2 decode rows around a chunk of 1.
        let mixed = (0..6).map(|step| {
            let (decode, chunk) = (50 + step, 10 + 50 * step);
            vec![(0, decode..decode + 1), (1, chunk..chunk + 50), (2, step..step + 1)]
        });
        run(&Scenario {
            spec: spec(heads, rotary, 60, 1),
            lengths: vec![56, 310, 6],
            launches: std::iter::once(vec![(0, 0..50), (1, 0..10)]).chain(mixed).collect(),
            rope_scale: 0.9,
            temperature: None,
            layout,
            expansion: Some(128),
        })?;
    }
    Ok(())
}

/// Two chunks over contexts of several windows in one launch, with a decode
/// row between them.
#[test]
fn several_windowed_rows_match_expanded_attention() -> Result<()> {
    let mixed = (0..5).map(|step| {
        let chunk = 20 + 25 * step;
        vec![(0, chunk..chunk + 25), (1, step..step + 1), (2, chunk - 20..chunk + 5)]
    });
    run(&Scenario {
        spec: spec(16, None, 60, 1),
        lengths: vec![150, 5, 150],
        launches: std::iter::once(vec![(0, 0..20)]).chain(mixed).collect(),
        rope_scale: 1.0,
        temperature: None,
        layout: LatentUpLayout::Fused,
        expansion: Some(128),
    })
}
