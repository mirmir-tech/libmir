use mircuda::{DeviceBuffer, Stream, bf16};

use super::super::CudaBackend;
use crate::{
    Result,
    backend::scratch_pool::SharedScratch,
    kernels::{
        DenseGateUpLayout, DenseGatedActivation, SelectedDenseGateLaunch, SelectedDenseMoe,
        SelectedDenseReduceLaunch,
    },
};

mod canonical;
mod scratch;
mod tensor_core;
#[cfg(all(test, target_os = "linux"))]
mod tests;
mod weights;

pub(in crate::backend) use scratch::{SelectedDenseScratch, SelectedDenseScratchKey};
pub use weights::DenseExpertWeights;

/// What a selected-expert plan compiles in from its banks beyond their
/// geometry: how gate and up are stored, which banks are transposed and which
/// add a bias.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::backend) struct DenseExpertLayout {
    gate_up: DenseGateUpLayout,
    /// Gate, up and down.
    transposed: [bool; 3],
    bias: [bool; 3],
}

impl DenseExpertWeights {
    pub(in crate::backend) fn layout(&self) -> DenseExpertLayout {
        let gate_up = match &self.gate_up {
            weights::DenseGateUpWeights::Separate { .. } => DenseGateUpLayout::Separate,
            weights::DenseGateUpWeights::Fused { interleaved: true, .. } => {
                DenseGateUpLayout::FusedInterleaved
            },
            weights::DenseGateUpWeights::Fused { interleaved: false, .. } => {
                DenseGateUpLayout::FusedContiguous
            },
        };
        let (gate, up) = self.gate_up();
        let banks = [gate, up, &self.down];
        DenseExpertLayout {
            gate_up,
            transposed: banks.map(|bank| bank.transposed),
            bias: banks.map(|bank| bank.bias.is_some()),
        }
    }
}

#[derive(Debug)]
pub(in crate::backend) struct SelectedDenseMoeBf16 {
    operation: SelectedDenseMoe,
    layout: DenseExpertLayout,
    /// Buffers shared with every other plan of this shape.
    scratch: SharedScratch<SelectedDenseScratch>,
    stream: Stream,
}

impl SelectedDenseMoeBf16 {
    pub(in crate::backend) fn new(
        backend: &CudaBackend,
        tokens: usize,
        selected_count: usize,
        weights: &DenseExpertWeights,
        activation: DenseGatedActivation,
    ) -> Result<Self> {
        let spec = weights.spec(tokens, selected_count, activation)?;
        let operation = SelectedDenseMoe::compile(&backend.inner.compiler, spec)?;
        let key = SelectedDenseScratchKey {
            tokens,
            selected: selected_count,
            input: spec.input_features,
            output: spec.output_features,
            experts: spec.expert_count,
            expert_major: operation.prefers_expert_major(),
        };
        let scratch = backend
            .inner
            .selected_dense_scratch
            .acquire(key, || SelectedDenseScratch::new(backend, key, &operation))?;
        Ok(Self {
            operation,
            layout: weights.layout(),
            scratch,
            stream: backend.inner.stream.clone(),
        })
    }

    // The scratch guard is held to the last launch; the lint cannot see it.
    #[allow(clippy::significant_drop_tightening)]
    pub(in crate::backend) fn execute(
        &self,
        input: &DeviceBuffer<bf16>,
        selected: &DeviceBuffer<u32>,
        routing: &DeviceBuffer<bf16>,
        weights: &DenseExpertWeights,
        intermediate: &mut DeviceBuffer<bf16>,
        output: &mut DeviceBuffer<bf16>,
    ) -> Result<()> {
        if weights.layout() != self.layout {
            return Err(crate::Error::InvalidExecutionPlan(
                "selected-expert plan and late-bound bank layout differ",
            ));
        }
        let (gate, up) = weights.gate_up();
        let gate_weight = gate.weight.as_bf16().ok_or_else(|| dtype(&gate.weight))?;
        let up_weight = up.weight.as_bf16().ok_or_else(|| dtype(&up.weight))?;
        let fallback = input;
        let gate_bias = gate.bias.as_ref().and_then(crate::CudaTensor::as_bf16).unwrap_or(fallback);
        let up_bias = up.bias.as_ref().and_then(crate::CudaTensor::as_bf16).unwrap_or(fallback);
        let mut gate = SelectedDenseGateLaunch {
            input,
            selected,
            gate_weight,
            gate_bias,
            up_weight,
            up_bias,
            output: intermediate,
        };
        let mut guard = self.scratch.lock()?;
        let scratch = &mut *guard;
        let mut dispatch = scratch.dispatch.as_mut().map(scratch::ExpertMajorScratch::borrow);
        if let Some(dispatch) = dispatch.as_mut() {
            self.operation.prepare_expert_major(&self.stream, selected, dispatch)?;
            let down = &weights.down;
            let down_weight = down.weight.as_bf16().ok_or_else(|| dtype(&down.weight))?;
            let down_bias =
                down.bias.as_ref().and_then(crate::CudaTensor::as_bf16).unwrap_or(fallback);
            return scratch
                .tensor_core
                .as_mut()
                .ok_or(crate::Error::InvalidExecutionPlan(
                    "dense grouped tensor-core execution was not prepared",
                ))?
                .execute(
                    &self.operation,
                    &self.stream,
                    input,
                    selected,
                    routing,
                    gate_weight,
                    gate_bias,
                    down_weight,
                    down_bias,
                    intermediate,
                    &mut scratch.down_partial,
                    output,
                    dispatch,
                );
        }
        self.operation.gated(&self.stream, &mut gate)?;
        let partial = &mut scratch.down_partial;
        self.reduce(selected, routing, weights, (intermediate, partial), output, fallback)
    }

    fn reduce(
        &self,
        selected: &DeviceBuffer<u32>,
        routing: &DeviceBuffer<bf16>,
        weights: &DenseExpertWeights,
        (intermediate, partial): (&DeviceBuffer<bf16>, &mut DeviceBuffer<f32>),
        output: &mut DeviceBuffer<bf16>,
        fallback: &DeviceBuffer<bf16>,
    ) -> Result<()> {
        let down = &weights.down;
        let down_weight = down.weight.as_bf16().ok_or_else(|| dtype(&down.weight))?;
        let down_bias = down.bias.as_ref().and_then(crate::CudaTensor::as_bf16).unwrap_or(fallback);
        self.operation.reduce(
            &self.stream,
            &mut SelectedDenseReduceLaunch {
                input: intermediate,
                selected,
                routing,
                weight: down_weight,
                bias: down_bias,
                partial,
                output,
            },
        )
    }
}

fn dtype(tensor: &crate::CudaTensor) -> crate::Error {
    crate::Error::DTypeMismatch {
        name: tensor.name().into(),
        expected: "BF16",
    }
}
