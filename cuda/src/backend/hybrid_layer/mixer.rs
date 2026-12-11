//! The linear-attention mixer of a hybrid layer: Gated `DeltaNet` or Kimi
//! Delta Attention, both over a [`CudaGatedDeltaState`].

use mircuda::{DeviceBuffer, bf16};

use crate::{
    CudaAffineGatedDeltaExecution, CudaAffineGatedDeltaLayer, CudaGatedDeltaState,
    CudaKimiDeltaExecution, CudaKimiDeltaLayer, Result,
};

#[derive(Clone, Debug)]
pub(in crate::backend) enum LinearMixer {
    GatedDelta(Box<CudaAffineGatedDeltaLayer>),
    KimiDelta(Box<CudaKimiDeltaLayer>),
}

#[derive(Debug)]
pub(super) enum LinearMixerExecution {
    GatedDelta(Box<CudaAffineGatedDeltaExecution>),
    KimiDelta(Box<CudaKimiDeltaExecution>),
}

impl LinearMixer {
    pub(super) fn prepare(&self, tokens: usize) -> Result<LinearMixerExecution> {
        Ok(match self {
            Self::GatedDelta(layer) => {
                LinearMixerExecution::GatedDelta(Box::new(layer.prepare(tokens)?))
            },
            Self::KimiDelta(layer) => {
                LinearMixerExecution::KimiDelta(Box::new(layer.prepare(tokens)?))
            },
        })
    }

    pub(super) fn prepare_state(&self) -> Result<CudaGatedDeltaState> {
        match self {
            Self::GatedDelta(layer) => layer.prepare_state(),
            Self::KimiDelta(layer) => layer.prepare_state(),
        }
    }
}

impl LinearMixerExecution {
    pub(super) fn execute(
        &mut self,
        input: &DeviceBuffer<bf16>,
        state: &mut CudaGatedDeltaState,
        output: &mut DeviceBuffer<bf16>,
    ) -> Result<()> {
        match self {
            Self::GatedDelta(execution) => execution.execute(input, state, output),
            Self::KimiDelta(execution) => execution.execute(input, state, output),
        }
    }

    pub(super) fn set_batch_capacity(&mut self, rows: usize) {
        match self {
            Self::GatedDelta(execution) => execution.set_batch_capacity(rows),
            Self::KimiDelta(execution) => execution.set_batch_capacity(rows),
        }
    }

    pub(super) fn prepare_packed(
        &mut self,
        input: &DeviceBuffer<bf16>,
        states: &[&mut CudaGatedDeltaState],
        output: &DeviceBuffer<bf16>,
    ) -> Result<()> {
        match self {
            Self::GatedDelta(execution) => execution.prepare_packed(input, states, output),
            Self::KimiDelta(execution) => execution.prepare_packed(input, states, output),
        }
    }

    pub(super) fn execute_prepared_packed(
        &mut self,
        input: &DeviceBuffer<bf16>,
        output: &mut DeviceBuffer<bf16>,
    ) -> Result<()> {
        match self {
            Self::GatedDelta(execution) => execution.execute_prepared_packed(input, output),
            Self::KimiDelta(execution) => execution.execute_prepared_packed(input, output),
        }
    }

    pub(super) fn execute_ragged(
        &mut self,
        input: &DeviceBuffer<bf16>,
        states: &mut [&mut CudaGatedDeltaState],
        counts: &[usize],
        output: &mut DeviceBuffer<bf16>,
    ) -> Result<()> {
        match self {
            Self::GatedDelta(execution) => execution.execute_ragged(input, states, counts, output),
            Self::KimiDelta(execution) => execution.execute_ragged(input, states, counts, output),
        }
    }

    pub(super) fn commit_packed(&self, states: &mut [&mut CudaGatedDeltaState]) -> Result<()> {
        match self {
            Self::GatedDelta(execution) => execution.commit_packed(states),
            Self::KimiDelta(execution) => execution.commit_packed(states),
        }
    }
}
