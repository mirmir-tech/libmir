//! Concurrency warm-up: every decode batch shape and the cost of a session,
//! measured before the K/V budget is.

use runtime::backend::{ModelHandle, PrefillRequest, SamplingLogits};
use uuid::Uuid;

use super::MixedMixerExecution;
use crate::{CudaBackend, Result, engine::model::generation::PrefillChunk};

/// Prefill chunks per throwaway session: two exercise the reusable-prefix
/// path, as the profile warm-up does.
const WARM_SESSION_CHUNKS: usize = 2;

/// Prefills `rows` throwaway sessions through the traffic prefill path, so
/// they reuse its retained chunk shape instead of building a second prefill
/// workspace, then decodes them as
/// batches of every row count from `rows` down to one, then drops them. The
/// batches and what they allocate on first execution stay resident for the
/// memory measurement; the pool bytes one live session costs are recorded
/// for the budget's traffic slack.
pub(super) fn warm_concurrency(
    execution: &mut MixedMixerExecution,
    backend: &CudaBackend,
    rows: usize,
) -> Result<()> {
    let block_size = execution.template.cache_config().block_size;
    let Some(shape) = WarmShape::fit(
        execution.prefill_chunk_tokens,
        rows,
        block_size,
        execution.template.max_sequence_blocks(),
    ) else {
        // No session fits a sequence's table: the budget falls back to the
        // estimated session cost.
        return Ok(());
    };
    let WarmShape { chunk, tokens, blocks_per_session } = shape;
    // The provisional cache may hold fewer blocks than every session at once
    // (it never exceeds the estimate-based size, which a large model keeps
    // small); the sessions then share pages, whose contents nothing reads
    // back but these throwaway sessions.
    let arena = usize::try_from(execution.template.cache_config().block_count)?.max(1);
    let prompt = vec![1_u32; tokens];
    let model = ModelHandle {
        id: "warm-concurrency".into(),
        backend: "cuda".into(),
    };
    let used_before = execution.template.pool_used_bytes()?;
    let mut sequences = Vec::with_capacity(rows);
    let result = (|| {
        for row in 0..rows {
            let session_id = Uuid::new_v4();
            let mut table = runtime::kv::BlockTable::with_block_size(block_size);
            let first_block = row.saturating_mul(blocks_per_session);
            for block in first_block..first_block.saturating_add(blocks_per_session) {
                table.push(runtime::kv::BlockId(u32::try_from(block % arena)?));
            }
            table.set_token_len(tokens);
            let request = PrefillRequest {
                model: model.clone(),
                session_id,
                prompt_tokens: prompt.clone(),
                cache_checkpoints: Vec::new(),
                block_table: table.clone(),
                block_moves: Vec::new(),
                freed_blocks: Vec::new(),
                cached_tokens: 0,
                generation_tokens: None,
                sampling_logits: SamplingLogits::None,
            };
            for offset in (0..tokens).step_by(chunk) {
                let end = offset.saturating_add(chunk).min(tokens);
                let mut chunk_table = table.clone();
                chunk_table.set_token_len(end);
                super::batch::prefill(
                    execution,
                    backend,
                    &[PrefillChunk {
                        request: &request,
                        tokens: &prompt[offset..end],
                        offset,
                        table: &chunk_table,
                        final_chunk: end == tokens,
                    }],
                )?;
            }
            table.set_token_len(tokens.saturating_add(1));
            sequences.push(runtime::backend::DecodeSequence {
                session_id,
                token_id: 1,
                block_table: table,
                sampling_logits: SamplingLogits::None,
                speculation: None,
            });
        }
        let used_after = execution.template.pool_used_bytes()?;
        let session_bytes = used_after
            .saturating_sub(used_before)
            .checked_div(u64::try_from(rows)?)
            .unwrap_or(0);
        for count in (1..=rows).rev() {
            super::batch::decode(execution, backend, &sequences[..count])?;
            for sequence in &mut sequences[..count] {
                let len = sequence.block_table.token_len();
                sequence.block_table.set_token_len(len.saturating_add(1));
            }
        }
        tracing::debug!(
            rows,
            session_tokens = tokens,
            session_bytes,
            "warmed CUDA decode batch shapes"
        );
        execution.session_bytes = Some(session_bytes);
        Ok(())
    })();
    for sequence in &sequences {
        execution.sessions.remove(&sequence.session_id);
    }
    execution.checkpoints.clear();
    result
}

/// The throwaway sessions' geometry: up to two prefill chunks each, bounded
/// so a session's table, grown by one decode block per row, stays within the
/// blocks one sequence may address (the model context or the provisional
/// capacity, whichever is smaller).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct WarmShape {
    chunk: usize,
    tokens: usize,
    blocks_per_session: usize,
}

impl WarmShape {
    fn fit(chunk: usize, rows: usize, block_size: usize, max_blocks: usize) -> Option<Self> {
        let block_size = block_size.max(1);
        // Every row decodes once per batch width, so the tables grow by
        // `rows` tokens, plus one block of slack.
        let room = max_blocks.checked_sub(1)?.checked_mul(block_size)?.checked_sub(rows)?;
        let tokens = chunk.saturating_mul(WARM_SESSION_CHUNKS).min(room);
        (tokens > 0 && chunk > 0).then(|| Self {
            chunk,
            tokens,
            blocks_per_session: tokens.saturating_add(rows).div_ceil(block_size).saturating_add(1),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{WARM_SESSION_CHUNKS, WarmShape};

    #[test]
    fn warm_sessions_fit_the_sequence_table() -> Result<(), &'static str> {
        // A long context: two full chunks and their decode tokens.
        let wide = WarmShape::fit(2_096, 16, 16, 65_536);
        assert_eq!(
            wide,
            Some(WarmShape {
                chunk: 2_096,
                tokens: 4_192,
                blocks_per_session: 264
            })
        );
        // A 4,096-token context (256 blocks): the sessions shrink to the
        // table, decode tokens and the slack block included.
        let narrow = WarmShape::fit(2_096, 16, 16, 256).ok_or("a 4,096-token table fits")?;
        assert!(narrow.blocks_per_session <= 256);
        assert_eq!(narrow.tokens, 255 * 16 - 16);
        assert!(narrow.tokens < 2_096 * WARM_SESSION_CHUNKS);
        // A table too small for even the decode tokens warms nothing.
        assert_eq!(WarmShape::fit(2_096, 16, 16, 1), None);
        assert_eq!(WarmShape::fit(2_096, 64, 16, 4), None);
        Ok(())
    }
}
