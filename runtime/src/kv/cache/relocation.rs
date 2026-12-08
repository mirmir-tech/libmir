//! Moves of idle cached blocks out of a table's way. A backend reading a
//! table's pages as one run (Metal) keeps its fast path only while the
//! table's blocks are consecutive; a request resuming a shared context finds
//! the blocks right after it holding another prompt's cached continuation,
//! such as the previous request's tail and answer. Evicting them broke that
//! prompt's cache, so they move instead: the runtime points their prefixes at
//! other blocks and the backend copies their K/V there before the table
//! takes them.

use super::{BlockHash, BlockId, KvCache};
use crate::error::Result;

/// A cached block moved from `from` to `to`: the backend copies the K/V of
/// `from` into `to` before anything writes `from` again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockMove {
    pub from: BlockId,
    pub to: BlockId,
    pub to_generation: u64,
}

impl KvCache {
    /// Moves the idle cached blocks among the `count` right after `after`
    /// to free blocks elsewhere, so a table ending at `after` continues in
    /// one run. Nothing moves when a request holds one of those blocks, or
    /// too few free blocks lie outside them.
    pub(super) fn relocate_after(
        &mut self,
        after: Option<BlockId>,
        count: usize,
    ) -> Result<Vec<BlockMove>> {
        let Some(start) = after
            .filter(|_| self.residency.on_demand())
            .and_then(|last| last.0.checked_add(1))
        else {
            return Ok(Vec::new());
        };
        let end = start
            .saturating_add(u32::try_from(count).unwrap_or(u32::MAX))
            .min(self.config.block_count);
        let mut cached = Vec::new();
        for id in start..end {
            let block = self.block(BlockId(id))?;
            if block.is_free() {
                continue;
            }
            match block.hash {
                Some(hash) if block.ref_count == 1 => cached.push((BlockId(id), hash)),
                _ => return Ok(Vec::new()),
            }
        }
        // The moved blocks keep one run where a free run outside the table's
        // takes them: scattered, their prefix reads its pages through its
        // page table when its own request resumes it.
        let run = u32::try_from(cached.len()).ok().and_then(|moved| {
            self.placement(cached.len(), None)
                .filter(|&first| first.saturating_add(moved) <= start || first >= end)
                .map(|first| (first..first + moved).map(BlockId).collect::<Vec<_>>())
        });
        let targets = run.unwrap_or_else(|| {
            self.free
                .iter()
                .copied()
                .filter(|id| !(start..end).contains(&id.0))
                .take(cached.len())
                .collect()
        });
        if targets.len() < cached.len() {
            return Ok(Vec::new());
        }
        let mut moves = Vec::with_capacity(cached.len());
        for ((from, hash), to) in cached.into_iter().zip(targets) {
            let (token_count, from_generation) = {
                let source = self.block(from)?;
                (source.token_count, source.generation())
            };
            let _taken = self.take(to)?;
            let to_generation = {
                let target = self.block_mut(to)?;
                target.hash = Some(hash);
                target.token_count = token_count;
                target.generation()
            };
            let _moved = self.prefix.relocate(BlockHash(hash), to);
            self.block_mut(from)?.reset();
            let _inserted = self.free.insert(from);
            self.note_freed(from, from_generation);
            moves.push(BlockMove { from, to, to_generation });
        }
        Ok(moves)
    }
}
