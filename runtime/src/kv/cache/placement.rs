//! Where on-demand storage takes its blocks. A backend reading a table's
//! pages as one run (Metal) keeps its fast path only while the table's
//! blocks are consecutive, so a table grows right after its last block, or
//! takes the first run of free blocks long enough, before scattered ones.

use super::{BlockId, BlockMove, BlockTable, KvCache, KvResidency};
use crate::error::{Result, RuntimeError};

/// Evictions between looks for a free run in `evict_for_run`.
pub(super) const RUN_CHECK_EVICTIONS: usize = 64;

/// The share of a new run left free after the run before it.
const CONTINUATION_ROOM_DIVISOR: u32 = 8;

/// The fewest tokens a new run holds for room to be left before it, in
/// grown arenas.
const CONTINUATION_ROOM_MIN_TOKENS: usize = 24_576;

impl KvCache {
    /// Allocates a block for a table ending at `after`, right after it when
    /// storage grows on demand and that block is free.
    pub fn allocate_after(&mut self, after: Option<BlockId>) -> Result<BlockId> {
        self.ensure_free_blocks(1)?;
        self.reuse_resident_blocks(1)?;
        if let Some(start) = self.placement(1, after) {
            return self.take(BlockId(start));
        }
        let id = self
            .free
            .first()
            .copied()
            .ok_or_else(|| RuntimeError::KvCache("no free KV blocks".into()))?;
        self.take(id)
    }

    /// Allocates `count` blocks for a table ending at `after`, consecutive
    /// where storage grows on demand (`placement`).
    pub(crate) fn allocate_blocks_after(
        &mut self,
        count: usize,
        after: Option<BlockId>,
    ) -> Result<BlockTable> {
        self.ensure_free_blocks(count)?;
        self.reuse_resident_blocks(count)?;
        self.take_blocks_after(count, after)
    }

    /// [`Self::allocate_blocks_after`], first moving the idle cached blocks
    /// right after `after` out of the table's way (`relocation`): the moves
    /// the backend applies before the table's K/V is written.
    pub(crate) fn allocate_blocks_relocating(
        &mut self,
        count: usize,
        after: Option<BlockId>,
    ) -> Result<(BlockTable, Vec<BlockMove>)> {
        self.ensure_free_blocks(count)?;
        self.reuse_resident_blocks(count)?;
        let moves = self.relocate_after(after, count)?;
        Ok((self.take_blocks_after(count, after)?, moves))
    }

    fn take_blocks_after(&mut self, count: usize, after: Option<BlockId>) -> Result<BlockTable> {
        self.evict_for_run(count, after)?;
        let mut table = BlockTable::with_block_size(self.config.block_size);
        if let Some(start) = self.placement(count, after) {
            for id in (start..).take(count) {
                let block = self.take(BlockId(id))?;
                let generation = self.block(block)?.generation();
                table.push_with_generation(block, generation);
            }
            return Ok(table);
        }
        let mut last = after;
        for _ in 0..count {
            let block = self.allocate_after(last)?;
            let generation = self.block(block)?.generation();
            table.push_with_generation(block, generation);
            last = Some(block);
        }
        Ok(table)
    }

    /// The first of `count` consecutive free blocks to take for a table
    /// ending at `after`: right after it, else the first run long enough
    /// below the resident blocks, else the resident end. `None` takes the
    /// lowest free blocks.
    pub(super) fn placement(&self, count: usize, after: Option<BlockId>) -> Option<u32> {
        if !self.residency.on_demand() || count == 0 {
            return None;
        }
        let count = u32::try_from(count).ok()?;
        let free_run = |start: u32| {
            start.checked_add(count).is_some_and(|end| {
                end <= self.config.block_count
                    && (start..end).all(|id| self.free.contains(&BlockId(id)))
            })
        };
        if let Some(start) =
            after.and_then(|last| last.0.checked_add(1)).filter(|&start| free_run(start))
        {
            return Some(start);
        }
        if let Some(start) = self.run_below_resident(count) {
            return Some(start);
        }
        // A new run leaves room after the one before it, so that table can
        // continue in one run: a resumed context grows past its cached
        // blocks, and decoding grows every table. Mapped storage leaves room
        // after every run, as free blocks take no memory; grown arenas only
        // after long ones, where reading scattered pages costs more than the
        // room they grow by.
        let long = self.residency == KvResidency::Mapped
            || usize::try_from(count).map_or(true, |count| {
                count.saturating_mul(self.config.block_size) >= CONTINUATION_ROOM_MIN_TOKENS
            });
        let gap = if self.resident == 0 || !long {
            0
        } else {
            count / CONTINUATION_ROOM_DIVISOR
        };
        [self.resident.saturating_add(gap), self.resident]
            .into_iter()
            .find(|&start| free_run(start))
    }

    /// Evicts the oldest idle cached prefixes until `count` consecutive
    /// blocks are free for a table ending at `after`, at most four times the
    /// blocks it needs: a full cache gives back scattered blocks, and a table
    /// made of them reads its pages through the page table. A cached
    /// prefix's blocks were taken in a run, so the oldest free runs; the free
    /// runs are looked for every so many evictions, not after each.
    fn evict_for_run(&mut self, count: usize, after: Option<BlockId>) -> Result<()> {
        if !self.residency.on_demand() || count < 2 || self.placement(count, after).is_some() {
            return Ok(());
        }
        let mut evicted = 0;
        for hash in self.prefix.oldest_first() {
            if evicted >= count.saturating_mul(4) {
                break;
            }
            let Some(block) = self.prefix.peek(hash) else {
                continue;
            };
            if self.block(block)?.ref_count == 1 && self.evict_prefix(hash)? {
                evicted += 1;
                if evicted % RUN_CHECK_EVICTIONS == 0 && self.placement(count, after).is_some() {
                    break;
                }
            }
        }
        Ok(())
    }

    /// The first run of `count` consecutive free blocks below the resident
    /// ones.
    pub(super) fn run_below_resident(&self, count: u32) -> Option<u32> {
        let mut run_start = None;
        let mut previous = None;
        for &BlockId(id) in self.free.range(..BlockId(self.resident)) {
            if previous.and_then(|previous: u32| previous.checked_add(1)) != Some(id) {
                run_start = Some(id);
            }
            previous = Some(id);
            if let Some(start) = run_start
                && id - start + 1 >= count
            {
                return Some(start);
            }
        }
        None
    }

    /// Takes the free block `id`.
    pub(super) fn take(&mut self, id: BlockId) -> Result<BlockId> {
        if !self.free.remove(&id) {
            return Err(RuntimeError::KvCache("KV block is not free".into()));
        }
        self.resident = self.resident.max(id.0.saturating_add(1));
        self.block_mut(id)?.allocate();
        Ok(id)
    }
}
