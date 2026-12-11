use super::KvCache;
use crate::error::{Result, RuntimeError};

impl KvCache {
    pub(super) fn ensure_free_blocks(&mut self, count: usize) -> Result<()> {
        if count > self.blocks.len() {
            return Err(RuntimeError::KvCapacity {
                requested: count,
                capacity: self.blocks.len(),
            });
        }
        if count <= self.free.len() {
            return Ok(());
        }
        for hash in self.prefix.oldest_first() {
            if count <= self.free.len() {
                break;
            }
            let Some(block) = self.prefix.peek(hash) else {
                continue;
            };
            if self.block(block)?.ref_count == 1 {
                let _evicted = self.evict_prefix(hash)?;
            } else {
                self.counters.protected_prefix_skips += 1;
            }
        }
        if count <= self.free.len() {
            Ok(())
        } else {
            Err(RuntimeError::KvCachePressure)
        }
    }

    /// Where storage follows the blocks written
    /// ([`super::KvResidency::on_demand`]), evicts the oldest unshared cached
    /// prefixes until `count` consecutive blocks are free below the resident
    /// ones, while those prefixes hold more blocks than live requests:
    /// storage then grows for live requests and keeps cached prefixes as
    /// large as them. Past half the cache, storage grows for live requests
    /// only: kept beside them, idle prefixes grew Metal's arenas past what
    /// the cache was sized for (Qwen3.8-27B ran out of GPU memory at 16k
    /// tokens and ten requests). A prefix's blocks were taken in a run, so
    /// evicting the oldest frees runs.
    pub(super) fn reuse_resident_blocks(&mut self, count: usize) -> Result<()> {
        if !self.residency.on_demand() {
            return Ok(());
        }
        let Ok(run) = u32::try_from(count) else {
            return Ok(());
        };
        if run == 0 || self.run_below_resident(run).is_some() {
            return Ok(());
        }
        let oldest = self.prefix.oldest_first();
        let mut idle = Vec::with_capacity(oldest.len());
        for hash in oldest {
            if let Some(block) = self.prefix.peek(hash)
                && self.block(block)?.ref_count == 1
            {
                idle.push(hash);
            }
        }
        let used = self.blocks.len() - self.free.len();
        let live = used - idle.len() + count;
        let mut cached = idle.len();
        let past_half = self.resident.saturating_add(run) > self.config.block_count / 2;
        for (evicted, hash) in idle.into_iter().enumerate() {
            if !past_half && cached <= live {
                break;
            }
            if self.evict_prefix(hash)? {
                cached -= 1;
                // Looked for every so many evictions, not after each.
                if evicted % super::placement::RUN_CHECK_EVICTIONS == 0
                    && self.run_below_resident(run).is_some()
                {
                    break;
                }
            }
        }
        Ok(())
    }
}
