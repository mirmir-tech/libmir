use super::{KvPrefillStep, KvSessionState};
use crate::{
    error::Result,
    kv::{BlockTable, KvCache},
};

impl KvSessionState {
    /// Allocates a fresh prefill table and prevents this session from
    /// publishing or reusing token-only prefix-cache entries.
    pub fn prepare_uncached_prefill_in_place(
        &mut self,
        cache: &mut KvCache,
        prompt_tokens: &[u32],
    ) -> Result<KvPrefillStep> {
        self.prepare_uncached_prefill_with_reserve_in_place(cache, prompt_tokens, 0)
    }

    pub fn prepare_uncached_prefill_with_reserve_in_place(
        &mut self,
        cache: &mut KvCache,
        prompt_tokens: &[u32],
        reserved_tokens: usize,
    ) -> Result<KvPrefillStep> {
        if !self.table.is_empty() {
            self.release(cache)?;
        }
        let capacity_tokens =
            prompt_tokens.len().checked_add(reserved_tokens).ok_or_else(|| {
                crate::error::RuntimeError::KvCache("session token capacity overflow".into())
            })?;
        let block_count = capacity_tokens.div_ceil(cache.block_size());
        let allocated = cache.allocate_blocks(block_count)?;
        let mut table = BlockTable::with_block_size(cache.block_size());
        for (&block, &generation) in allocated.blocks().iter().zip(allocated.generations()) {
            cache.mark_reused_by(&self.model, block);
            table.push_with_generation(block, generation);
        }
        table.set_token_len(prompt_tokens.len());
        self.table = table;
        self.tokens = prompt_tokens.to_vec();
        self.committed_blocks = 0;
        self.last_hash = None;
        self.prefix_cacheable = false;
        Ok(KvPrefillStep {
            session_id: self.session_id,
            cached_tokens: 0,
            missing_tokens: prompt_tokens.len(),
            write_offset: 0,
        })
    }
}
