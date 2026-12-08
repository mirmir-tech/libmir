use runtime::kv::{BlockMove, FreedBlock};

use super::{LoadedModel, memory_stats, pressure::prefix_reclamation_needed};
use crate::native::error::Result;

impl LoadedModel {
    /// Prepares the arenas before a request binds its table: copies the pages
    /// of blocks the runtime moved (its new blocks held another prompt's
    /// cached continuation, which now lives in the moved-to blocks), and
    /// notes the blocks it freed, whose memory returns under pressure.
    pub(in crate::native) fn move_blocks(
        &self,
        moves: &[BlockMove],
        freed: &[FreedBlock],
    ) -> Result<()> {
        let arenas = self.stream.paged_arenas();
        arenas.note_freed(freed)?;
        if !moves.is_empty() {
            let maximum = usize::try_from(self.stream.config().kv_cache.block_count)?;
            arenas.move_pages(moves, maximum, &self.stream)?;
            self.stream.eval_many_with_paged_arenas(&[])?;
        }
        // Pressure first: the tile check walks every freed block.
        if prefix_reclamation_needed(memory_stats()?) && arenas.can_release_tiles()? {
            // Flush any pending lazy paged-arena graphs and wait for queued
            // work before unmapping freed tiles.
            if moves.is_empty() {
                self.stream.eval_many_with_paged_arenas(&[])?;
            }
            self.stream.synchronize()?;
            let released = arenas.release_freed()?;
            tracing::debug!(released, "returned the memory of freed Metal K/V blocks");
        }
        Ok(())
    }
}
