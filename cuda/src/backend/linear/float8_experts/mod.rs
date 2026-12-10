//! Routed gated MLP over block-scaled E4M3 expert banks: gathered gate and
//! up projections, the gated activation, the gathered down projection and
//! the routing-weighted reduction, all on the device.

use mircuda::{DeviceBuffer, Stream, bf16};
use models::weights::{ExpertProjectionRole, RoutedExpertBindings, TensorCatalog};

use self::bank::Float8ExpertBank;
use super::selected::GatedActivation;
use crate::{
    CudaBackend, Error, Result,
    kernels::{ElementwiseBf16, Float8ExpertOperands, Float8ExpertSpec, Float8GatheredExperts},
};

mod bank;

/// The gate, up and down banks of a routed gated MLP.
#[derive(Clone, Debug)]
pub struct Float8ExpertWeights {
    gate: Float8ExpertBank,
    up: Float8ExpertBank,
    down: Float8ExpertBank,
}

impl Float8ExpertWeights {
    /// Stacks per-expert E4M3 projections; other layouts are not FP8 banks.
    pub fn load(
        backend: &CudaBackend,
        catalog: &TensorCatalog,
        bindings: RoutedExpertBindings<'_>,
        (experts, hidden, intermediate): (usize, usize, usize),
    ) -> Result<Self> {
        let RoutedExpertBindings::Individual { .. } = bindings else {
            return Err(Error::UnsupportedDecoderLayer(
                "CUDA FP8 experts require per-expert checkpoint tensors".into(),
            ));
        };
        let bank = |projection, output, input| {
            let tensors = bindings.individual(projection);
            if tensors.len() != experts {
                return Err(Error::UnsupportedDecoderLayer(format!(
                    "CUDA FP8 experts bind {} of {experts} {projection:?} projections",
                    tensors.len()
                )));
            }
            Float8ExpertBank::load(backend, catalog, &tensors, output, input)
        };
        Ok(Self {
            gate: bank(ExpertProjectionRole::Gate, intermediate, hidden)?,
            up: bank(ExpertProjectionRole::Up, intermediate, hidden)?,
            down: bank(ExpertProjectionRole::Down, hidden, intermediate)?,
        })
    }

    /// Whether every projection of `bindings` is FP8 storage.
    #[must_use]
    pub fn binds(bindings: RoutedExpertBindings<'_>) -> bool {
        let RoutedExpertBindings::Individual { .. } = bindings else {
            return false;
        };
        [ExpertProjectionRole::Gate, ExpertProjectionRole::Up, ExpertProjectionRole::Down]
            .into_iter()
            .all(|projection| {
                let tensors = bindings.individual(projection);
                !tensors.is_empty()
                    && tensors.iter().all(|binding| {
                        matches!(binding.storage, models::weights::TensorStorage::Float8 { .. })
                    })
            })
    }
}

/// Bound execution of a routed FP8 MLP for a fixed token count.
#[derive(Debug)]
pub struct Float8GatheredMoeBf16 {
    gate: Float8GatheredExperts,
    up: Float8GatheredExperts,
    down: Float8GatheredExperts,
    activation: crate::kernels::GatedActivation,
    gated: ElementwiseBf16,
    reduce: ElementwiseBf16,
    gate_output: DeviceBuffer<bf16>,
    up_output: DeviceBuffer<bf16>,
    activated: DeviceBuffer<bf16>,
    routed_output: DeviceBuffer<bf16>,
    stream: Stream,
    tokens: usize,
    selected_count: usize,
}

impl Float8GatheredMoeBf16 {
    pub fn new(
        backend: &CudaBackend,
        tokens: usize,
        selected_count: usize,
        activation: GatedActivation,
        weights: &Float8ExpertWeights,
    ) -> Result<Self> {
        let assignments = tokens
            .checked_mul(selected_count)
            .ok_or(Error::InvalidDecoderKernel("FP8 expert assignment size overflow"))?;
        let compile = |bank: &Float8ExpertBank, input_rows, selections_per_input| {
            Float8GatheredExperts::compile(
                &backend.inner.compiler,
                Float8ExpertSpec {
                    input_rows,
                    selections_per_input,
                    experts: bank.experts,
                    input_features: bank.input_features,
                    output_features: bank.output_features,
                    block: bank.block,
                },
            )
        };
        let intermediate = weights.gate.output_features;
        let hidden = weights.down.output_features;
        let elements = |features: usize| {
            assignments
                .checked_mul(features)
                .ok_or(Error::InvalidDecoderKernel("FP8 expert scratch size overflow"))
        };
        let allocate = |features| -> Result<DeviceBuffer<bf16>> {
            Ok(backend
                .inner
                .pool
                .allocate::<bf16>(&backend.inner.stream, elements(features)?)?)
        };
        Ok(Self {
            gate: compile(&weights.gate, tokens, selected_count)?,
            up: compile(&weights.up, tokens, selected_count)?,
            // The activated rows are already one per assignment.
            down: compile(&weights.down, assignments, 1)?,
            activation: activation.into(),
            gated: ElementwiseBf16::compile(&backend.inner.compiler, elements(intermediate)?)?,
            reduce: ElementwiseBf16::compile(&backend.inner.compiler, hidden)?,
            gate_output: allocate(intermediate)?,
            up_output: allocate(intermediate)?,
            activated: allocate(intermediate)?,
            routed_output: allocate(hidden)?,
            stream: backend.inner.stream.clone(),
            tokens,
            selected_count,
        })
    }

    /// Writes the routing-weighted sum of the selected experts to `output`.
    pub fn execute(
        &mut self,
        input: &DeviceBuffer<bf16>,
        selected: &DeviceBuffer<u32>,
        routing: &DeviceBuffer<bf16>,
        weights: &Float8ExpertWeights,
        output: &mut DeviceBuffer<bf16>,
    ) -> Result<()> {
        let stream = &self.stream;
        project(stream, &self.gate, &weights.gate, input, selected, &mut self.gate_output)?;
        project(stream, &self.up, &weights.up, input, selected, &mut self.up_output)?;
        self.gated.gated(
            stream,
            &self.gate_output,
            &self.up_output,
            &mut self.activated,
            self.activation,
        )?;
        project(
            stream,
            &self.down,
            &weights.down,
            &self.activated,
            selected,
            &mut self.routed_output,
        )?;
        self.reduce.weighted_reduce_batch(
            stream,
            &self.routed_output,
            routing,
            output,
            self.selected_count,
            self.tokens,
        )
    }
}

fn project(
    stream: &Stream,
    kernel: &Float8GatheredExperts,
    bank: &Float8ExpertBank,
    input: &DeviceBuffer<bf16>,
    selected: &DeviceBuffer<u32>,
    output: &mut DeviceBuffer<bf16>,
) -> Result<()> {
    kernel.execute(
        stream,
        &mut Float8ExpertOperands {
            input,
            weight: &bank.weight,
            scales: &bank.scales,
            selected,
            output,
        },
    )
}
