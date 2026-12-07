use mircuda::{DeviceBuffer, bf16};

use super::{
    execution::{CHUNKED_MIN_TOKENS, CudaKimiDeltaExecution, FUSED_CONV_HEAD_DIM},
    project::GateComputation,
};
use crate::{
    Error, Result,
    backend::gated_delta::{CudaGatedDeltaState, RowSegment, row_segments},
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
        let segments = row_segments(states, counts)?;
        let gates = if self.chunked.is_some()
            && segments.iter().any(|segment| segment.count >= CHUNKED_MIN_TOKENS)
        {
            GateComputation::UpdateOnly
        } else {
            GateComputation::DecayAndUpdate
        };
        let shared = self.scratch.clone_handle();
        let mut guard = shared.lock()?;
        let scratch = &mut *guard;
        self.project(scratch, input, gates)?;
        for RowSegment { row, offset, count, checkpoint } in segments.iter().copied() {
            let state = &mut *states[row];
            self.convolve(scratch, state, offset, count)?;
            if checkpoint {
                state.stage_convolution()?;
            }
        }
        if self.config.head_dim != FUSED_CONV_HEAD_DIM {
            self.split_normalize(scratch)?;
        }
        for RowSegment { row, offset, count, checkpoint } in segments {
            let state = &mut *states[row];
            self.recur(scratch, state, offset, count, gates)?;
            if checkpoint {
                state.stage_state()?;
            }
        }
        self.finish(scratch, output)
    }
}
