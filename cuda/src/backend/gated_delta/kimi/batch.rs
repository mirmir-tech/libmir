//! Packed batches: rows of equal token counts whose states the layer packs
//! into Gated `DeltaNet`'s shared batch states.

use mircuda::{DeviceBuffer, bf16};

use super::{execution::CudaKimiDeltaExecution, project::GateComputation};
use crate::{
    Error, Result,
    backend::{
        gated_delta::{CudaGatedDeltaBatchState, CudaGatedDeltaState, GatedDeltaBatchKey},
        scratch_pool::SharedScratch,
    },
    kernels::KimiDeltaRecurrenceInputs,
};

impl CudaKimiDeltaExecution {
    pub(crate) fn prepare_packed(
        &mut self,
        input: &DeviceBuffer<bf16>,
        states: &[&mut CudaGatedDeltaState],
        output: &DeviceBuffer<bf16>,
    ) -> Result<()> {
        if states.is_empty() {
            return Err(Error::InvalidDecoderKernel("Kimi Delta packed batch is empty"));
        }
        if !self.tokens.is_multiple_of(states.len()) {
            return Err(Error::InvalidDecoderKernel("Kimi Delta packed row mismatch"));
        }
        let row_tokens = self.tokens / states.len();
        for state in states {
            self.validate(input, state, output)?;
        }
        let supported = match &self.batch_state {
            Some(batch) => batch.lock()?.supports(states.len(), row_tokens),
            None => false,
        };
        if !supported {
            self.batch_state = Some(self.acquire_batch_state(states.len(), row_tokens)?);
        }
        let shared = self.batch()?.clone_handle();
        let mut batch = shared.lock()?;
        batch.pack(states)
    }

    /// The layer's packed states shared by its batches of every row count,
    /// allocated for `batch_capacity` rows on first use; a wider batch gets
    /// states of its own.
    fn acquire_batch_state(
        &self,
        rows: usize,
        row_tokens: usize,
    ) -> Result<SharedScratch<CudaGatedDeltaBatchState>> {
        let config = self.config.state();
        let capacity = self.batch_capacity.max(rows);
        let key = GatedDeltaBatchKey {
            layer: self.weights.identity,
            config,
            tokens: row_tokens,
        };
        let shared = self.backend.inner.gated_delta_batches.acquire(key, || {
            CudaGatedDeltaBatchState::new(&self.backend, config, capacity, row_tokens)
        })?;
        if shared.lock()?.supports(rows, row_tokens) {
            return Ok(shared);
        }
        Ok(SharedScratch::new(CudaGatedDeltaBatchState::new(
            &self.backend, config, rows, row_tokens,
        )?))
    }

    // The scratch guard is used by the last statement; the lint cannot see it.
    #[allow(clippy::significant_drop_tightening)]
    pub(crate) fn execute_prepared_packed(
        &mut self,
        input: &DeviceBuffer<bf16>,
        output: &mut DeviceBuffer<bf16>,
    ) -> Result<()> {
        let shared = self.scratch.clone_handle();
        let mut guard = shared.lock()?;
        let scratch = &mut *guard;
        self.project(scratch, input, GateComputation::DecayAndUpdate)?;
        let batch_shared = self.batch()?.clone_handle();
        let mut batch_guard = batch_shared.lock()?;
        let batch = &mut *batch_guard;
        batch.convolve(&scratch.mixed, &self.weights.convolution, &mut scratch.convolved)?;
        self.split_normalize(scratch)?;
        batch.recur_channel_decay(
            &self.kernels,
            KimiDeltaRecurrenceInputs {
                query: &scratch.query,
                key: &scratch.key,
                value: &scratch.value,
                decay: &scratch.decay,
                update: &scratch.update,
            },
            &mut scratch.recurrent,
        )?;
        drop(batch_guard);
        self.finish(scratch, output)
    }

    pub(crate) fn commit_packed(&self, states: &mut [&mut CudaGatedDeltaState]) -> Result<()> {
        let shared = self.batch()?.clone_handle();
        let mut batch = shared.lock()?;
        batch.commit(states)
    }

    fn batch(&self) -> Result<&SharedScratch<CudaGatedDeltaBatchState>> {
        self.batch_state
            .as_ref()
            .ok_or(Error::InvalidDecoderKernel("Kimi Delta packed state was not prepared"))
    }
}
