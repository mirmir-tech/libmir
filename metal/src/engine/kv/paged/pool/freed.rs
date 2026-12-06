//! Blocks the runtime freed. A sparse arena keeps their memory mapped until
//! pressure asks for it back, so a block reused soon costs no remapping.

use std::sync::{Arc, Mutex, MutexGuard};

use runtime::kv::BlockId;

use super::{Arena, PagedArenaPool, backing::Backing};
use crate::engine::{Error, Result};

pub(super) const POOL_LOCK_POISONED: &str = "paged arena pool lock was poisoned";
const ARENA_LOCK_POISONED: &str = "paged arena lock was poisoned";

pub(super) fn lock_arena(arena: &Mutex<Arena>) -> Result<MutexGuard<'_, Arena>> {
    arena.lock().map_err(|_| Error::InvalidModel(ARENA_LOCK_POISONED.into()))
}

impl PagedArenaPool {
    pub(super) fn arena_handles(&self) -> Result<Vec<Arc<Mutex<Arena>>>> {
        Ok(self
            .arenas
            .lock()
            .map_err(|_| Error::InvalidModel(POOL_LOCK_POISONED.into()))?
            .values()
            .cloned()
            .collect())
    }

    /// Records `blocks` the runtime freed in every sparse arena.
    pub(crate) fn note_freed(&self, blocks: &[BlockId]) -> Result<()> {
        if blocks.is_empty() {
            return Ok(());
        }
        let blocks = blocks.iter().map(|block| block.0).collect::<Vec<_>>();
        for arena in self.arena_handles()? {
            let mut arena = lock_arena(&arena)?;
            if let Backing::Sparse(sparse) = &mut arena.backing {
                sparse.note_freed(&blocks)?;
            }
        }
        Ok(())
    }

    /// Whether a sparse arena still maps blocks the runtime freed.
    pub(crate) fn holds_freed(&self) -> Result<bool> {
        for arena in self.arena_handles()? {
            let arena = lock_arena(&arena)?;
            if matches!(&arena.backing, Backing::Sparse(sparse) if sparse.has_freed()) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Unmaps the memory of freed blocks in every sparse arena. No work using
    /// them may be in flight. Returns the bytes given back.
    pub(crate) fn release_freed(&self) -> Result<usize> {
        let mut released = 0;
        for arena in self.arena_handles()? {
            let mut arena = lock_arena(&arena)?;
            if let Backing::Sparse(sparse) = &mut arena.backing {
                released += sparse.release_freed()?;
            }
        }
        Ok(released)
    }
}
