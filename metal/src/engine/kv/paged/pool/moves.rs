//! Pages moved between blocks. The runtime moves idle cached blocks out of
//! the run a request resuming a shared context takes, so its block table stays
//! contiguous without evicting another prompt's cached continuation; every
//! layer arena then copies those blocks' pages to their new places.

use runtime::kv::BlockMove;

use super::{ArenaPages, PagedArenaPool};
use crate::engine::{Array, Error, Result, Stream};

/// Consecutive moves `(from, to, pages)` copied as one slice.
fn runs(moves: &[BlockMove]) -> Vec<(usize, usize, usize)> {
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    for BlockMove { from, to } in moves {
        let (from, to) = (from.0 as usize, to.0 as usize);
        match runs.last_mut() {
            Some((start, target, pages)) if *start + *pages == from && *target + *pages == to => {
                *pages += 1;
            },
            _ => runs.push((from, to, 1)),
        }
    }
    runs
}

/// Copies each run's pages within `array`. The pages are gathered into
/// their own buffer, not sliced: a slice shares the arena's buffer, and the
/// update would then copy the whole arena instead of writing it in place.
fn copy(array: &Array, runs: &[(usize, usize, usize)], stream: &Stream) -> Result<Array> {
    let dimensions = array.native().shape()?.dimensions().to_vec();
    let mut copied = Array::from_native(array.native().clone())?;
    for &(from, to, pages) in runs {
        let first = u32::try_from(from)?;
        let indices = (first..first + u32::try_from(pages)?).collect::<Vec<_>>();
        let indices = Array::from_u32(&indices, &[i32::try_from(pages)?])?;
        let source = copied.take(&indices, 1, stream)?;
        let mut start = vec![0; dimensions.len()];
        let mut stop = dimensions.clone();
        start[1] = to;
        stop[1] = to + pages;
        copied = copied.slice_update(&source, &start, &stop, stream)?;
    }
    Ok(copied)
}

impl PagedArenaPool {
    /// Copies the pages of every moved block to its new block in each layer
    /// arena, growing arenas to hold the new blocks (at most `maximum`). The
    /// copies stay lazy until the arenas are next evaluated.
    pub(crate) fn move_pages(
        &self,
        moves: &[BlockMove],
        maximum: usize,
        stream: &Stream,
    ) -> Result<()> {
        let Some(required) = moves.iter().map(|moved| moved.to.0 as usize + 1).max() else {
            return Ok(());
        };
        let runs = runs(moves);
        let arenas = self
            .arenas
            .lock()
            .map_err(|_| Error::InvalidModel("paged arena pool lock was poisoned".into()))?
            .values()
            .cloned()
            .collect::<Vec<_>>();
        for arena in arenas {
            let mut arena = arena
                .lock()
                .map_err(|_| Error::InvalidModel("paged arena lock was poisoned".into()))?;
            if arena.grow(required, maximum, stream)? {
                self.note_outgrown();
            }
            arena.pages = match &arena.pages {
                ArenaPages::Native { keys, values } => ArenaPages::Native {
                    keys: copy(keys, &runs, stream)?,
                    values: copy(values, &runs, stream)?,
                },
                ArenaPages::Quantized { keys, values, key_scales, value_scales } => {
                    ArenaPages::Quantized {
                        keys: copy(keys, &runs, stream)?,
                        values: copy(values, &runs, stream)?,
                        key_scales: copy(key_scales, &runs, stream)?,
                        value_scales: copy(value_scales, &runs, stream)?,
                    }
                },
            };
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use runtime::kv::{BlockId, BlockMove};

    use super::runs;

    /// Moves of consecutive blocks to consecutive blocks copy as one slice.
    #[test]
    fn consecutive_moves_copy_as_one_run() {
        let block_move = |from, to| BlockMove { from: BlockId(from), to: BlockId(to) };
        let moves = [block_move(2, 6), block_move(3, 7), block_move(4, 9), block_move(8, 10)];
        assert_eq!(runs(&moves), vec![(2, 6, 2), (4, 9, 1), (8, 10, 1)]);
    }
}
