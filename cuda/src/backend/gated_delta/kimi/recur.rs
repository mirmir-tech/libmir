//! The recurrence over one row of tokens: chunked where the row is long
//! enough and the chunked kernels serve the layer, serial otherwise.

use super::{
    execution::{CHUNKED_MIN_TOKENS, CudaKimiDeltaExecution},
    scratch::KimiDeltaScratch,
};
use crate::{
    Result,
    backend::gated_delta::CudaGatedDeltaState,
    kernels::{KimiDeltaChunkedInputs, KimiDeltaRecurrenceInputs},
};

impl CudaKimiDeltaExecution {
    /// Advances `state` by the `count` tokens from `offset`, writing their
    /// outputs to the same rows of the recurrent output.
    pub(super) fn recur(
        &self,
        scratch: &mut KimiDeltaScratch,
        state: &mut CudaGatedDeltaState,
        offset: usize,
        count: usize,
    ) -> Result<()> {
        let (width, heads) = (self.config.width()?, self.config.heads);
        let rows = |width: usize| offset * width..(offset + count) * width;
        let query = scratch.query.slice(rows(width))?;
        let key = scratch.key.slice(rows(width))?;
        let value = scratch.value.slice(rows(width))?;
        let update = scratch.update.slice(rows(heads))?;
        let mut output = scratch.recurrent.slice(rows(width))?;
        if let (Some(chunked), Some(intermediates)) = (&self.chunked, scratch.chunked.as_mut())
            && count >= CHUNKED_MIN_TOKENS
        {
            let inputs = KimiDeltaChunkedInputs {
                query: &query,
                key: &key,
                value: &value,
                decay_projection: &scratch.decay_projection.slice(rows(width))?,
                update: &update,
                a_log: &self.weights.a_log,
                dt_bias: &self.weights.dt_bias,
            };
            return state
                .execute_channel_decay_chunked(count, chunked, inputs, &mut output, intermediates);
        }
        let inputs = KimiDeltaRecurrenceInputs {
            query: &query,
            key: &key,
            value: &value,
            decay: &scratch.decay.slice(rows(width))?,
            update: &update,
        };
        state.execute_channel_decay(count, &self.kernels, inputs, &mut output)
    }
}
