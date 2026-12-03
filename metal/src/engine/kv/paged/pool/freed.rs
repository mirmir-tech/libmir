//! Blocks the runtime freed. A sparse arena keeps their memory mapped until
//! pressure asks for it back, so a block reused soon costs no remapping.

use runtime::kv::BlockId;

use super::{PagedArenaPool, backing::Backing};
use crate::engine::{Error, Result};

impl PagedArenaPool {
    fn arena_handles(&self) -> Result<Vec<std::sync::Arc<std::sync::Mutex<super::Arena>>>> {
        Ok(self
            .arenas
            .lock()
            .map_err(|_| Error::InvalidModel("paged arena pool lock was poisoned".into()))?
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
            let mut arena = arena
                .lock()
                .map_err(|_| Error::InvalidModel("paged arena lock was poisoned".into()))?;
            if let Backing::Sparse(sparse) = &mut arena.backing {
                sparse.note_freed(&blocks)?;
            }
        }
        Ok(())
    }

    /// Whether a sparse arena still maps blocks the runtime freed.
    pub(crate) fn holds_freed(&self) -> Result<bool> {
        for arena in self.arena_handles()? {
            let arena = arena
                .lock()
                .map_err(|_| Error::InvalidModel("paged arena lock was poisoned".into()))?;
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
            let mut arena = arena
                .lock()
                .map_err(|_| Error::InvalidModel("paged arena lock was poisoned".into()))?;
            if let Backing::Sparse(sparse) = &mut arena.backing {
                released += sparse.release_freed()?;
            }
        }
        Ok(released)
    }
}
