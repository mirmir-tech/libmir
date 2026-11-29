//! Where on-demand storage takes its blocks. A backend reading a table's
//! pages as one run (Metal) keeps its fast path only while the table's
//! blocks are consecutive, so a table grows right after its last block, or
//! takes the first run of free blocks long enough, before scattered ones.

use super::{BlockHash, BlockId, BlockTable, KvCache, KvResidency};
use crate::error::{Result, RuntimeError};

/// Evictions between looks for a free run in `evict_for_run`.
pub(super) const RUN_CHECK_EVICTIONS: usize = 64;

impl KvCache {
    /// Allocates a block for a table ending at `after`, right after it when
    /// storage grows on demand and that block is free.
    pub fn allocate_after(&mut self, after: Option<BlockId>) -> Result<BlockId> {
        self.ensure_free_blocks(1)?;
        self.reuse_resident_blocks(1)?;
        self.clear_after(after, 1)?;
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
        self.clear_after(after, count)?;
        self.evict_for_run(count, after)?;
        let mut table = BlockTable::with_block_size(self.config.block_size);
        if let Some(start) = self.placement(count, after) {
            for id in (start..).take(count) {
                table.push(self.take(BlockId(id))?);
            }
            return Ok(table);
        }
        let mut last = after;
        for _ in 0..count {
            let block = self.allocate_after(last)?;
            table.push(block);
            last = Some(block);
        }
        Ok(table)
    }

    /// The first of `count` consecutive free blocks to take for a table
    /// ending at `after`: right after it, else the first run long enough
    /// below the resident blocks, else the resident end. `None` takes the
    /// lowest free blocks.
    pub(super) fn placement(&self, count: usize, after: Option<BlockId>) -> Option<u32> {
        if self.residency != KvResidency::OnDemand || count == 0 {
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
        free_run(self.resident).then_some(self.resident)
    }

    /// Evicts the idle cached continuation of the table's last block, `after`,
    /// among the `count` blocks right after it. The table this request
    /// extends matched `after` but not its continuation: the rest of a prompt
    /// it diverged from, such as the previous request's tail and answer after
    /// a shared context, which kept splits its table in two runs. Another
    /// prefix there, another context perhaps, stays cached.
    fn clear_after(&mut self, after: Option<BlockId>, count: usize) -> Result<()> {
        if self.residency != KvResidency::OnDemand {
            return Ok(());
        }
        let Some(after) = after else {
            return Ok(());
        };
        let Some(mut parent) = self.block(after)?.hash else {
            return Ok(());
        };
        for id in (after.0.saturating_add(1)..self.config.block_count).take(count) {
            let block = self.block(BlockId(id))?;
            if block.is_free() {
                continue;
            }
            match (block.hash, block.parent) {
                (Some(hash), Some(continued)) if continued == parent && block.ref_count == 1 => {
                    parent = hash;
                    let _released = self.evict_prefix(BlockHash(hash))?;
                },
                _ => break,
            }
        }
        Ok(())
    }

    /// Evicts the oldest idle cached prefixes until `count` consecutive
    /// blocks are free for a table ending at `after`, at most four times the
    /// blocks it needs: a full cache gives back scattered blocks, and a table
    /// made of them reads its pages through the page table. A cached
    /// prefix's blocks were taken in a run, so the oldest free runs; the free
    /// runs are looked for every so many evictions, not after each.
    fn evict_for_run(&mut self, count: usize, after: Option<BlockId>) -> Result<()> {
        if self.residency != KvResidency::OnDemand
            || count < 2
            || self.placement(count, after).is_some()
        {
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
