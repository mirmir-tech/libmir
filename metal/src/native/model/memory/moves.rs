use runtime::kv::BlockMove;

use super::LoadedModel;
use crate::native::error::Result;

impl LoadedModel {
    /// Copies the pages of blocks the runtime moved for a request before the
    /// request binds its table: its new blocks held another prompt's cached
    /// continuation, which now lives in the moved-to blocks.
    pub(in crate::native) fn move_blocks(&self, moves: &[BlockMove]) -> Result<()> {
        if moves.is_empty() {
            return Ok(());
        }
        let maximum = usize::try_from(self.stream.config().kv_cache.block_count)?;
        self.stream.paged_arenas().move_pages(moves, maximum, &self.stream)?;
        Ok(self.stream.eval_many_with_paged_arenas(&[])?)
    }
}
