//! The recurrence and the gated output of Kimi Delta Attention.

use mircuda::{DeviceBuffer, LaunchConfig, Stream, bf16};

use super::{
    KimiDeltaKernels, KimiDeltaRecurrenceInputs, PREFILL_COLUMNS, RECURRENCE_WARPS, WARP_SIZE,
};
use crate::{
    Error, Result,
    kernels::geometry::{narrow, product, require},
};

const MAX_NORM_THREADS: usize = 1024;

impl KimiDeltaKernels {
    /// Advances `rows` states `[rows, heads, value_dim, key_dim]` by `tokens`
    /// tokens each, writing every token's output.
    pub fn recur(
        &self,
        stream: &Stream,
        inputs: KimiDeltaRecurrenceInputs<'_>,
        state: &mut DeviceBuffer<f32>,
        output: &mut DeviceBuffer<bf16>,
        (rows, tokens): (usize, usize),
    ) -> Result<()> {
        let spec = self.spec;
        let packed = product(rows, tokens)?;
        let keys = product(packed, spec.channels()?)?;
        let values = product(product(packed, spec.heads)?, spec.value_dim)?;
        require("Kimi Delta query", keys, inputs.query.len())?;
        require("Kimi Delta key", keys, inputs.key.len())?;
        require("Kimi Delta value", values, inputs.value.len())?;
        require("Kimi Delta decay", keys, inputs.decay.len())?;
        require("Kimi Delta update", product(packed, spec.heads)?, inputs.update.len())?;
        require("Kimi Delta state", product(rows, spec.state_elements()?)?, state.len())?;
        require("Kimi Delta output", values, output.len())?;
        if packed == 0 {
            return Err(Error::InvalidDecoderKernel("empty Kimi Delta recurrence"));
        }
        // Rows of several tokens share each token's loads across columns.
        let columns = if tokens > 1 {
            PREFILL_COLUMNS
        } else {
            1
        };
        let config = LaunchConfig {
            grid: (
                narrow(rows)?,
                narrow(spec.value_dim.div_ceil(RECURRENCE_WARPS * columns))?,
                narrow(spec.heads)?,
            ),
            block: (narrow(WARP_SIZE)?, narrow(RECURRENCE_WARPS)?, 1),
            shared_memory_bytes: 0,
        };
        let arguments = (
            inputs.query,
            inputs.key,
            inputs.value,
            inputs.decay,
            inputs.update,
            state,
            output,
            narrow(rows)?,
            narrow(tokens)?,
            narrow(spec.heads)?,
            narrow(spec.key_dim)?,
            narrow(spec.value_dim)?,
        );
        if columns == 1 {
            self.recurrence.launch(stream, config, arguments)?;
        } else {
            self.recurrence_tiled.launch(stream, config, arguments)?;
        }
        Ok(())
    }

    /// `RMSNorm(o) · weight · sigmoid(gate)` of every token's head rows.
    pub fn norm_gate(
        &self,
        stream: &Stream,
        [input, gate, weight]: [&DeviceBuffer<bf16>; 3],
        output: &mut DeviceBuffer<bf16>,
        tokens: usize,
        epsilon: f32,
    ) -> Result<()> {
        if tokens == 0 {
            return Err(Error::InvalidDecoderKernel("empty Kimi Delta norm gate"));
        }
        if !epsilon.is_finite() || epsilon < 0.0 {
            return Err(Error::InvalidDecoderKernel("invalid Kimi Delta norm epsilon"));
        }
        let rows = product(tokens, self.spec.heads)?;
        let values = product(rows, self.spec.value_dim)?;
        require("Kimi Delta recurrent output", values, input.len())?;
        require("Kimi Delta output gate", values, gate.len())?;
        require("Kimi Delta output norm", self.spec.value_dim, weight.len())?;
        require("Kimi Delta gated output", values, output.len())?;
        let threads = self.spec.value_dim.next_multiple_of(WARP_SIZE).min(MAX_NORM_THREADS);
        Ok(self.norm_gate.launch(
            stream,
            LaunchConfig {
                grid: (narrow(rows)?, 1, 1),
                block: (narrow(threads)?, 1, 1),
                shared_memory_bytes: 0,
            },
            (
                input,
                gate,
                weight,
                output,
                narrow(rows)?,
                narrow(self.spec.value_dim)?,
                epsilon,
            ),
        )?)
    }
}
