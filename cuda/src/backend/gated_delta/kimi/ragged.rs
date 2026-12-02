use mircuda::{DeviceBuffer, bf16};

use super::execution::CudaKimiDeltaExecution;
use crate::{
    Error, Result,
    backend::gated_delta::{CudaGatedDeltaState, RowSegment, row_segments},
    kernels::KimiDeltaRecurrenceInputs,
};

impl CudaKimiDeltaExecution {
    /// Rows of `counts` tokens, one per state, packed one after another; a
    /// row with an armed checkpoint stages it at its position.
    // The scratch guard is used by the last statement; the lint cannot see it.
    #[allow(clippy::significant_drop_tightening)]
    pub(crate) fn execute_ragged(
        &mut self,
        input: &DeviceBuffer<bf16>,
        states: &mut [&mut CudaGatedDeltaState],
        counts: &[usize],
        output: &mut DeviceBuffer<bf16>,
    ) -> Result<()> {
        let total = counts.iter().try_fold(0_usize, |sum, count| sum.checked_add(*count));
        if states.is_empty()
            || states.len() != counts.len()
            || counts.contains(&0)
            || total.is_none_or(|total| total > self.tokens)
        {
            return Err(Error::InvalidDecoderKernel("Kimi Delta ragged row mismatch"));
        }
        for state in states.iter() {
            self.validate(input, state, output)?;
        }
        let shared = self.scratch.clone_handle();
        let mut guard = shared.lock()?;
        let scratch = &mut *guard;
        self.project(scratch, input)?;
        let segments = row_segments(states, counts)?;
        for RowSegment { row, offset, count, checkpoint } in segments.iter().copied() {
            let state = &mut *states[row];
            self.convolve(scratch, state, offset, count)?;
            if checkpoint {
                state.stage_convolution()?;
            }
        }
        if self.config.head_dim != 128 {
            self.split_normalize(scratch)?;
        }
        let (width, heads) = (self.config.width()?, self.config.heads);
        for RowSegment { row, offset, count, checkpoint } in segments {
            let state = &mut *states[row];
            let rows = |width: usize| offset * width..(offset + count) * width;
            state.execute_channel_decay(
                count,
                &self.kernels,
                KimiDeltaRecurrenceInputs {
                    query: &scratch.query.slice(rows(width))?,
                    key: &scratch.key.slice(rows(width))?,
                    value: &scratch.value.slice(rows(width))?,
                    decay: &scratch.decay.slice(rows(width))?,
                    update: &scratch.update.slice(rows(heads))?,
                },
                &mut scratch.recurrent.slice(rows(width))?,
            )?;
            if checkpoint {
                state.stage_state()?;
            }
        }
        self.finish(scratch, output)
    }
}
