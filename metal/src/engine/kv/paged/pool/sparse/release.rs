//! Giving back the memory of blocks the runtime freed. A tile holds pages of
//! several neighbouring blocks of one head, so it returns only once every
//! block in it is free or was never written.

use std::{collections::BTreeSet, mem, ops::Range};

use mirtal::memory::SparseReleaseProbe;
use runtime::kv::FreedBlock;

use super::{SparsePages, runs};
use crate::engine::Result;

impl SparsePages {
    /// Records `blocks` the runtime freed; those this arena mapped at the same
    /// or older generation can give their memory back.
    pub(in crate::engine::kv::paged) fn note_freed(&mut self, blocks: &[FreedBlock]) -> Result<()> {
        for &FreedBlock { id, generation } in blocks {
            let block = usize::try_from(id.0)?;
            if self.committed.get(block).copied().unwrap_or(false)
                && generation >= self.block_generation[block]
            {
                let _new = self.freed.insert(block);
            }
        }
        Ok(())
    }

    /// Adds every tile range this arena can unmap to `probe`.
    pub(in crate::engine::kv::paged) fn add_to_release_probe(
        &self,
        probe: &mut SparseReleaseProbe,
    ) -> Result<()> {
        if self.freed.is_empty() {
            return Ok(());
        }
        for (plane, tiles) in self.planes.iter().zip(self.releasable_ranges()) {
            probe.add(&plane.buffer, &tiles)?;
        }
        Ok(())
    }

    /// Unmaps the tiles whose blocks are all free and forgets the freed
    /// blocks' memory. No work using them may be in flight. Returns the bytes
    /// given back.
    pub(in crate::engine::kv::paged) fn release_freed(&mut self) -> Result<usize> {
        if self.freed.is_empty() {
            return Ok(0);
        }
        let before: usize = self.planes.iter().map(|plane| plane.buffer.mapped_bytes()).sum();
        let releases = self.releasable_ranges();
        for (plane, tiles) in self.planes.iter_mut().zip(releases) {
            plane.buffer.release(&tiles)?;
        }
        for block in mem::take(&mut self.freed) {
            if self.committed[block] {
                self.committed[block] = false;
                self.committed_blocks -= 1;
            }
        }
        let after: usize = self.planes.iter().map(|plane| plane.buffer.mapped_bytes()).sum();
        Ok(before.saturating_sub(after))
    }

    fn releasable_ranges(&self) -> Vec<Vec<Range<usize>>> {
        let unused = |block: usize| !self.committed[block] || self.freed.contains(&block);
        let rows = self.kv_heads * self.capacity;
        let mut releases = Vec::with_capacity(self.planes.len());
        for plane in &self.planes {
            let tile = plane.buffer.tile_bytes();
            let bytes = plane.block_bytes;
            let mut tiles = BTreeSet::new();
            for &block in &self.freed {
                for head in 0..self.kv_heads {
                    let row = head * self.capacity + block;
                    for index in (row * bytes) / tile..((row + 1) * bytes).div_ceil(tile) {
                        // Every row any byte of this tile belongs to.
                        let first = index * tile / bytes;
                        let last = ((index + 1) * tile).div_ceil(bytes).min(rows);
                        if (first..last).all(|row| unused(row % self.capacity)) {
                            let _new = tiles.insert(index);
                        }
                    }
                }
            }
            releases.push(runs(tiles));
        }
        releases
    }
}
