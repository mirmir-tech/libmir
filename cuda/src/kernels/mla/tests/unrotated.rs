//! Latent attention whose rope part never rotates.

use super::{Scenario, run, spec};
use crate::{Result, kernels::mla::LatentUpLayout};

/// Kimi Linear's `mla_use_nope`: the rope part attends as projected, on the
/// warp kernel and the tensor-core kernels, in decode and chunked prefill.
#[test]
fn unrotated_rope_part_matches_expanded_attention() -> Result<()> {
    for (heads, splits) in [(10, 3), (16, 1), (32, 3)] {
        run(&Scenario {
            spec: spec(heads, None, 20, splits),
            lengths: vec![25, 10],
            launches: vec![vec![(0, 0..20)], vec![(0, 20..25), (1, 0..9)], vec![(1, 9..10)]],
            rope_scale: 1.0,
            temperature: None,
            layout: LatentUpLayout::Split,
            expansion: None,
        })?;
    }
    Ok(())
}

/// Kimi Linear's latent geometry (512-wide latent, 128 + 64 query and key,
/// 128-wide values) prefilled expanded: the gathered rope keys and the
/// expanded queries carry the unrotated part.
#[test]
fn unrotated_rope_part_matches_in_expanded_prefill() -> Result<()> {
    run(&Scenario {
        spec: spec(16, None, 290, 1),
        lengths: vec![300, 40],
        launches: vec![vec![(0, 0..200)], vec![(0, 200..290), (1, 0..40)], vec![(0, 290..300)]],
        rope_scale: 1.0,
        temperature: None,
        layout: LatentUpLayout::Fused,
        expansion: Some(512),
    })
}
