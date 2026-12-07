//! Pages moved between blocks. The runtime moves idle cached blocks out of
//! the run a request resuming a shared context takes, so its block table stays
//! contiguous without evicting another prompt's cached continuation; every
//! layer arena then copies those blocks' pages to their new places, in place
//! (an update through MLX copied the whole arena whenever it could not take
//! over the arena's buffer).

use std::collections::HashSet;

use runtime::kv::BlockMove;

use super::{ArenaPages, PagedArenaPool, freed::lock_arena};
use crate::engine::{Array, BlockMoveError, Error, Result, Stream};

impl PagedArenaPool {
    /// Copies the pages of every moved block to its new block in each layer
    /// arena, giving arenas memory for the new blocks (at most `maximum`).
    /// The copies stay lazy until the arenas are next evaluated.
    pub(crate) fn move_pages(
        &self,
        moves: &[BlockMove],
        maximum: usize,
        stream: &Stream,
    ) -> Result<()> {
        if moves.is_empty() {
            return Ok(());
        }
        let count = i32::try_from(moves.len())?;
        let sources = moves.iter().map(|moved| moved.from.0).collect::<Vec<_>>();
        let targets = moves.iter().map(|moved| moved.to.0).collect::<Vec<_>>();
        let target_generations = moves.iter().map(|moved| moved.to_generation).collect::<Vec<_>>();
        validate_disjoint(&sources, &targets)?;
        let source_ids = Array::from_u32(&sources, &[count])?;
        let target_ids = Array::from_u32(&targets, &[count])?;
        let arenas = self.arena_handles()?;
        let copy = |array: &Array| -> Result<Array> {
            Array::from_native(stream.kernels().page_move(
                stream.native(),
                source_ids.native(),
                target_ids.native(),
                array.native(),
                moves.len(),
            )?)
        };
        for arena in arenas {
            let mut arena = lock_arena(&arena)?;
            if arena.provide(&targets, &target_generations, maximum, stream)? {
                self.note_outgrown();
            }
            for &source in &sources {
                if usize::try_from(source)? >= arena.capacity {
                    return Err(Error::KvBlockOutOfRange {
                        layer: 0,
                        block: source,
                        capacity: arena.capacity,
                    });
                }
            }
            arena.pages = match &arena.pages {
                ArenaPages::Native { keys, values } => {
                    ArenaPages::Native { keys: copy(keys)?, values: copy(values)? }
                },
                ArenaPages::Quantized { keys, values, key_scales, value_scales } => {
                    ArenaPages::Quantized {
                        keys: copy(keys)?,
                        values: copy(values)?,
                        key_scales: copy(key_scales)?,
                        value_scales: copy(value_scales)?,
                    }
                },
            };
        }
        Ok(())
    }
}

/// Ensures parallel in-place page moves have unique targets disjoint from
/// sources.
fn validate_disjoint(sources: &[u32], targets: &[u32]) -> Result<()> {
    let mut seen_targets = HashSet::with_capacity(targets.len());
    for &target in targets {
        if !seen_targets.insert(target) {
            return Err(BlockMoveError::DuplicateTarget.into());
        }
    }
    if sources.iter().any(|source| seen_targets.contains(source)) {
        return Err(BlockMoveError::OverlappingSourceAndTarget.into());
    }
    Ok(())
}
