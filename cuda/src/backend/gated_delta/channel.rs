//! Kimi Delta Attention's recurrence over a Gated `DeltaNet` state: the same
//! convolution history and `[heads, value_dim, key_dim]` recurrent state,
//! decayed per key channel instead of per head.

use mircuda::{DeviceBuffer, bf16};

use super::CudaGatedDeltaState;
use crate::{
    Error, Result,
    kernels::{
        KimiDeltaChunked, KimiDeltaChunkedInputs, KimiDeltaChunkedScratch, KimiDeltaKernels,
        KimiDeltaRecurrenceInputs, KimiDeltaSpec,
    },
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
        self.check_channel_geometry(kernels.spec())?;
        kernels.recur(&self.backend.inner.stream, inputs, &mut self.state, output, (1, tokens))?;
        self.advance(tokens)
    }

    /// [`Self::execute_channel_decay`] in 64-token chunks: the same state
    /// after `tokens` tokens, from the raw decay projection.
    pub(crate) fn execute_channel_decay_chunked(
        &mut self,
        tokens: usize,
        chunked: &KimiDeltaChunked,
        inputs: KimiDeltaChunkedInputs<'_>,
        output: &mut DeviceBuffer<bf16>,
        scratch: &mut KimiDeltaChunkedScratch,
    ) -> Result<()> {
        self.materialize()?;
        self.check_channel_geometry(chunked.spec())?;
        let stream = &self.backend.inner.stream;
        chunked.execute(stream, inputs, &mut self.state, output, scratch, tokens)?;
        self.advance(tokens)
    }

    fn check_channel_geometry(&self, spec: KimiDeltaSpec) -> Result<()> {
        let config = self.config;
        if config.key_heads != spec.heads
            || config.value_heads != spec.heads
            || config.key_dim != spec.key_dim
            || config.value_dim != spec.value_dim
        {
            return Err(Error::InvalidDecoderKernel("Kimi Delta state geometry mismatch"));
        }
        Ok(())
    }
}
