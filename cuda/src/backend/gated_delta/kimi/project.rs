//! The stages around the recurrence: projections and gates before it, the
//! shared convolution, and the gated, normalized output after it.

use mircuda::{DeviceBuffer, bf16};

use super::{
    execution::{CudaKimiDeltaExecution, FUSED_CONV_HEAD_DIM, Projections, QKV_PROJECTIONS},
    scratch::KimiDeltaScratch,
};
use crate::{
    Error, Result, backend::gated_delta::CudaGatedDeltaState, kernels::KimiDeltaGateInputs,
};

/// Which gate tensors [`CudaKimiDeltaExecution::project`] materializes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GateComputation {
    /// Writes both FP32 per-channel `decay` and per-head `update` in one pass
    /// (decode and serial recurrence).
    DecayAndUpdate,
    /// Writes only per-head `update`; chunked prefill computes decay directly
    /// from `decay_projection`, and any short serial segment computes its own
    /// `decay` slice lazily in [`CudaKimiDeltaExecution::recur`].
    UpdateOnly,
}

impl CudaKimiDeltaExecution {
    /// Writes every token's `[q | k | v]` row, update, output gate, and
    /// optionally per-channel decay.
    pub(super) fn project(
        &mut self,
        scratch: &mut KimiDeltaScratch,
        input: &DeviceBuffer<bf16>,
        gates: GateComputation,
    ) -> Result<()> {
        let stream = &self.backend.inner.stream;
        match &mut self.projections {
            Projections::Stacked(projection) => projection.execute(input, &mut scratch.mixed)?,
            Projections::Separate(projections) => {
                let [query, key, value] = scratch
                    .separate
                    .as_mut()
                    .ok_or(Error::InvalidExecutionPlan("Kimi Delta projection rows are missing"))?;
                for (projection, output) in projections.iter_mut().zip([&mut *query, key, value]) {
                    projection.execute(input, output)?;
                }
                self.kernels.interleave(
                    stream,
                    [&*query, &*key, &*value],
                    &mut scratch.mixed,
                    self.tokens,
                )?;
            },
        }
        self.decay_down.execute(input, &mut scratch.rank)?;
        self.decay_up.execute(&scratch.rank, &mut scratch.decay_projection)?;
        self.beta.execute(input, &mut scratch.beta)?;
        match gates {
            GateComputation::DecayAndUpdate => self.kernels.gates(
                stream,
                KimiDeltaGateInputs {
                    decay_projection: &scratch.decay_projection,
                    beta: &scratch.beta,
                    a_log: &self.weights.a_log,
                    dt_bias: &self.weights.dt_bias,
                },
                &mut scratch.decay,
                &mut scratch.update,
                self.tokens,
            )?,
            GateComputation::UpdateOnly => {
                self.kernels.update(stream, &scratch.beta, &mut scratch.update, self.tokens)?;
            },
        }
        self.gate_down.execute(input, &mut scratch.rank)?;
        self.gate_up.execute(&scratch.rank, &mut scratch.gate)
    }

    /// Convolves `count` tokens from `offset` through `state`'s history: into
    /// split, normalized queries, keys and values for 128-wide heads, into
    /// `convolved` rows for [`Self::split_normalize`] otherwise.
    pub(super) fn convolve(
        &self,
        scratch: &KimiDeltaScratch,
        state: &mut CudaGatedDeltaState,
        offset: usize,
        count: usize,
    ) -> Result<()> {
        let width = self.config.width()?;
        let stride = width
            .checked_mul(QKV_PROJECTIONS)
            .ok_or(Error::InvalidDecoderKernel("Kimi Delta convolution stride overflow"))?;
        let rows = |width: usize| offset * width..(offset + count) * width;
        let mixed = scratch.mixed.slice(rows(stride))?;
        let convolution = &self.weights.convolution;
        if self.config.head_dim == FUSED_CONV_HEAD_DIM {
            return state.convolve_silu_split_normalize_strided(
                count,
                &mixed,
                convolution,
                &mut scratch.query.slice(rows(width))?,
                &mut scratch.key.slice(rows(width))?,
                &mut scratch.value.slice(rows(width))?,
                stride,
                0,
            );
        }
        let mut convolved = scratch.convolved.slice(rows(stride))?;
        state.convolve_silu_strided(count, &mixed, convolution, &mut convolved, stride, 0)
    }

    /// Splits every token's convolved row into unit-RMS queries scaled by
    /// `1 / Dk`, keys scaled by `Dk^-1/2`, and values.
    pub(super) fn split_normalize(&self, scratch: &mut KimiDeltaScratch) -> Result<()> {
        self.transforms.split_normalize(
            &self.backend.inner.stream,
            &scratch.convolved,
            &mut scratch.query,
            &mut scratch.key,
            &mut scratch.value,
        )
    }

    /// `o_proj(RMSNorm(o) · sigmoid(g))` of every token.
    pub(super) fn finish(
        &mut self,
        scratch: &mut KimiDeltaScratch,
        output: &mut DeviceBuffer<bf16>,
    ) -> Result<()> {
        self.kernels.norm_gate(
            &self.backend.inner.stream,
            [&scratch.recurrent, &scratch.gate, &self.weights.norm],
            &mut scratch.gated,
            self.tokens,
            self.config.rms_norm_epsilon,
        )?;
        self.output.execute(&scratch.gated, output)
    }
}
