//! Kimi Delta Attention's recurrence over the packed states: a decay per key
//! channel instead of per head.

use mircuda::{DeviceBuffer, bf16};

use super::CudaGatedDeltaBatchState;
use crate::{
    Error, Result,
    kernels::{KimiDeltaKernels, KimiDeltaRecurrenceInputs},
};

impl CudaGatedDeltaBatchState {
    /// Advances every packed row by its tokens of decay per key channel.
    pub(crate) fn recur_channel_decay(
        &mut self,
        kernels: &KimiDeltaKernels,
        inputs: KimiDeltaRecurrenceInputs<'_>,
        output: &mut DeviceBuffer<bf16>,
    ) -> Result<()> {
        let spec = kernels.spec();
        if self.rows == 0
            || self.config.key_heads != spec.heads
            || self.config.value_heads != spec.heads
            || self.config.key_dim != spec.key_dim
            || self.config.value_dim != spec.value_dim
        {
            return Err(Error::InvalidDecoderKernel("Kimi Delta packed state mismatch"));
        }
        let stream = self.backend.inner.stream.clone();
        kernels.recur(&stream, inputs, &mut self.state, output, (self.rows, self.tokens))
    }
}
