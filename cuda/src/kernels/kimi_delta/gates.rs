use mircuda::{DeviceBuffer, LaunchConfig, Stream, bf16};

use super::{ELEMENTWISE_THREADS, KimiDeltaGateInputs, KimiDeltaKernels};
use crate::{
    Error, Result,
    kernels::geometry::{narrow, product, require},
};

impl KimiDeltaKernels {
    /// The decay of every key channel and the update of every head.
    pub fn gates(
        &self,
        stream: &Stream,
        inputs: KimiDeltaGateInputs<'_>,
        decay: &mut DeviceBuffer<f32>,
        update: &mut DeviceBuffer<f32>,
        tokens: usize,
    ) -> Result<()> {
        if tokens == 0 {
            return Err(Error::InvalidDecoderKernel("empty Kimi Delta gates"));
        }
        let channels = self.spec.channels()?;
        let decays = product(tokens, channels)?;
        let heads = product(tokens, self.spec.heads)?;
        require("Kimi Delta decay projection", decays, inputs.decay_projection.len())?;
        require("Kimi Delta beta", heads, inputs.beta.len())?;
        require("Kimi Delta A log", self.spec.heads, inputs.a_log.len())?;
        require("Kimi Delta time bias", channels, inputs.dt_bias.len())?;
        require("Kimi Delta decay", decays, decay.len())?;
        require("Kimi Delta update", heads, update.len())?;
        Ok(self.gates.launch(
            stream,
            LaunchConfig::for_elements(decays, ELEMENTWISE_THREADS)?,
            (
                inputs.decay_projection,
                inputs.beta,
                inputs.a_log,
                inputs.dt_bias,
                decay,
                update,
                narrow(tokens)?,
                narrow(self.spec.heads)?,
                narrow(self.spec.key_dim)?,
            ),
        )?)
    }

    /// Only the update `sigmoid(beta)` of every head, skipping per-channel
    /// FP32 decay when chunked prefill computes decay directly.
    pub fn update(
        &self,
        stream: &Stream,
        beta: &DeviceBuffer<bf16>,
        update: &mut DeviceBuffer<f32>,
        tokens: usize,
    ) -> Result<()> {
        if tokens == 0 {
            return Err(Error::InvalidDecoderKernel("empty Kimi Delta update"));
        }
        let heads = product(tokens, self.spec.heads)?;
        require("Kimi Delta beta", heads, beta.len())?;
        require("Kimi Delta update", heads, update.len())?;
        Ok(self.update.launch(
            stream,
            LaunchConfig::for_elements(heads, ELEMENTWISE_THREADS)?,
            (beta, update, narrow(tokens)?, narrow(self.spec.heads)?),
        )?)
    }
}
