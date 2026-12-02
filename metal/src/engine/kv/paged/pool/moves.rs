//! Pages moved between blocks. The runtime moves idle cached blocks out of
//! the run a request resuming a shared context takes, so its block table stays
//! contiguous without evicting another prompt's cached continuation; every
//! layer arena then copies those blocks' pages to their new places, in place
//! (an update through MLX copied the whole arena whenever it could not take
//! over the arena's buffer).

use runtime::kv::BlockMove;

use super::{ArenaPages, PagedArenaPool};
use crate::engine::{Array, Error, Result, Stream};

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
        let source_ids = Array::from_u32(&sources, &[count])?;
        let target_ids = Array::from_u32(&targets, &[count])?;
        let arenas = self
            .arenas
            .lock()
            .map_err(|_| Error::InvalidModel("paged arena pool lock was poisoned".into()))?
            .values()
            .cloned()
            .collect::<Vec<_>>();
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
            let mut arena = arena
                .lock()
                .map_err(|_| Error::InvalidModel("paged arena lock was poisoned".into()))?;
            if arena.provide(&targets, maximum, stream)? {
                self.note_outgrown();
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
