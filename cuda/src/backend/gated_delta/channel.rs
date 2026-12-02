//! Kimi Delta Attention's recurrence over a Gated `DeltaNet` state: the same
//! convolution history and `[heads, value_dim, key_dim]` recurrent state,
//! decayed per key channel instead of per head.

use mircuda::{DeviceBuffer, bf16};

use super::CudaGatedDeltaState;
use crate::{
    Error, Result,
    kernels::{KimiDeltaKernels, KimiDeltaRecurrenceInputs},
};

impl CudaGatedDeltaState {
    /// Advances the state by `tokens` tokens of decay per key channel.
    pub(crate) fn execute_channel_decay(
        &mut self,
        tokens: usize,
        kernels: &KimiDeltaKernels,
        inputs: KimiDeltaRecurrenceInputs<'_>,
        output: &mut DeviceBuffer<bf16>,
    ) -> Result<()> {
        self.materialize()?;
        let spec = kernels.spec();
        let config = self.config;
        if config.key_heads != spec.heads
            || config.value_heads != spec.heads
            || config.key_dim != spec.key_dim
            || config.value_dim != spec.value_dim
        {
            return Err(Error::InvalidDecoderKernel("Kimi Delta state geometry mismatch"));
        }
        kernels.recur(&self.backend.inner.stream, inputs, &mut self.state, output, (1, tokens))?;
        self.advance(tokens)
    }
}
