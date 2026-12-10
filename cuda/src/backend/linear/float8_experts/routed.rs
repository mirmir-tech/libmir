//! Bound execution of a routed FP8 MLP for a fixed token count.

use mircuda::{DeviceBuffer, Stream, VariableGroupedFp8Operands, bf16};

use super::{
    Float8ExpertWeights,
    bank::Float8ExpertBank,
    scratch::{Float8ExpertScratch, Float8ExpertScratchKey, ScratchMode},
};
use crate::{
    CudaBackend, Error, Result,
    backend::{linear::selected::GatedActivation, scratch_pool::SharedScratch},
    kernels::{
        DenseGateUpLayout, DenseGatedActivation, ElementwiseBf16, FLOAT8_ACTIVATION_GROUP,
        Float8ExpertActivations, Float8ExpertOperands, Float8ExpertSpec, Float8GatheredExperts,
        Float8Rows, Float8ScaleBlock, SelectedDenseMoe, SelectedDenseMoeSpec,
    },
};

/// Fewest tokens that group assignments by expert: below it every
/// assignment gathers its expert's rows, which reads no more weights.
const GROUPED_MIN_TOKENS: usize = 8;
/// The scale tiles grouped products are built for.
const GROUPED_BLOCK: Float8ScaleBlock = Float8ScaleBlock {
    rows: FLOAT8_ACTIVATION_GROUP,
    columns: FLOAT8_ACTIVATION_GROUP,
};

#[derive(Debug)]
struct Gathered {
    gate_up: Float8GatheredExperts,
    down: Float8GatheredExperts,
    reduce: ElementwiseBf16,
}

#[derive(Debug)]
enum Products {
    Gathered(Box<Gathered>),
    /// Expert-major dispatch and the compact routed reduction.
    Grouped(Box<SelectedDenseMoe>),
}

#[derive(Debug)]
pub struct Float8RoutedMoeBf16 {
    products: Products,
    activations: Float8ExpertActivations,
    activation: crate::kernels::GatedActivation,
    scratch: SharedScratch<Float8ExpertScratch>,
    stream: Stream,
    tokens: usize,
    selected_count: usize,
    intermediate: usize,
}

impl Float8RoutedMoeBf16 {
    pub fn new(
        backend: &CudaBackend,
        tokens: usize,
        selected_count: usize,
        activation: GatedActivation,
        weights: &Float8ExpertWeights,
    ) -> Result<Self> {
        let (hidden, intermediate) = (weights.hidden(), weights.intermediate());
        let grouped = tokens >= GROUPED_MIN_TOKENS
            && weights.gate_up.block == GROUPED_BLOCK
            && weights.down.block == GROUPED_BLOCK;
        let compiler = &backend.inner.compiler;
        let assignments = tokens
            .checked_mul(selected_count)
            .ok_or(Error::InvalidDecoderKernel("FP8 expert assignment size overflow"))?;
        let gathered = |bank: &Float8ExpertBank, input_rows, selections_per_input| {
            Float8GatheredExperts::compile(
                compiler,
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
        let products = if grouped {
            Products::Grouped(Box::new(SelectedDenseMoe::compile(
                compiler,
                SelectedDenseMoeSpec {
                    tokens,
                    input_features: hidden,
                    output_features: intermediate,
                    expert_count: weights.experts(),
                    selected_count,
                    gate_up_layout: DenseGateUpLayout::FusedContiguous,
                    gate_transposed: false,
                    up_transposed: false,
                    down_transposed: false,
                    gate_bias: false,
                    up_bias: false,
                    down_bias: false,
                    activation: DenseGatedActivation::SILU,
                },
            )?))
        } else {
            Products::Gathered(Box::new(Gathered {
                gate_up: gathered(&weights.gate_up, tokens, selected_count)?,
                // The activated rows are already one per assignment.
                down: gathered(&weights.down, assignments, 1)?,
                reduce: ElementwiseBf16::compile(compiler, hidden)?,
            }))
        };
        let key = Float8ExpertScratchKey {
            tokens,
            selected: selected_count,
            hidden,
            intermediate,
            experts: weights.experts(),
            grouped,
        };
        Ok(Self {
            products,
            activations: Float8ExpertActivations::compile(compiler)?,
            activation: activation.into(),
            scratch: backend
                .inner
                .float8_expert_scratch
                .acquire(key, || Float8ExpertScratch::new(backend, key))?,
            stream: backend.inner.stream.clone(),
            tokens,
            selected_count,
            intermediate,
        })
    }

    /// Writes the routing-weighted sum of the selected experts to `output`.
    // The scratch guard is held to the last launch; the lint cannot see it.
    #[allow(clippy::significant_drop_tightening)]
    pub fn execute(
        &self,
        input: &DeviceBuffer<bf16>,
        selected: &DeviceBuffer<u32>,
        routing: &DeviceBuffer<bf16>,
        weights: &Float8ExpertWeights,
        output: &mut DeviceBuffer<bf16>,
    ) -> Result<()> {
        let stream = &self.stream;
        let routes = self.tokens * self.selected_count;
        let shape = (routes, self.intermediate);
        let mut guard = self.scratch.lock()?;
        let Float8ExpertScratch { fused, projected, mode } = &mut *guard;
        match (&self.products, mode) {
            (Products::Gathered(products), ScratchMode::Gathered { activated }) => {
                let Gathered { gate_up, down, reduce } = &**products;
                gather(stream, gate_up, &weights.gate_up, input, selected, fused)?;
                self.activations.activate(stream, fused, activated, shape, self.activation)?;
                gather(stream, down, &weights.down, activated, selected, projected)?;
                reduce.weighted_reduce_batch(
                    stream,
                    projected,
                    routing,
                    output,
                    self.selected_count,
                    self.tokens,
                )
            },
            (Products::Grouped(dispatch), ScratchMode::Grouped(grouped)) => {
                let (mut routes_by_expert, (gate_up, down), mut hidden, mut activated) =
                    grouped.split();
                dispatch.prepare_expert_major(stream, selected, &mut routes_by_expert)?;
                self.activations.quantize_compact(
                    stream,
                    input,
                    routes_by_expert.assignments,
                    &mut hidden,
                    (self.tokens, self.selected_count, weights.hidden()),
                )?;
                let metadata = (&*routes_by_expert.counts, &*routes_by_expert.offsets);
                gate_up
                    .execute(stream, &mut operands(&hidden, &weights.gate_up, metadata, fused))?;
                self.activations
                    .activate_quantized(stream, fused, &mut activated, shape, self.activation)?;
                down.execute(
                    stream,
                    &mut operands(&activated, &weights.down, metadata, projected),
                )?;
                dispatch.route_compact(stream, projected, &routes_by_expert, routing, output)
            },
            _ => Err(Error::InvalidExecutionPlan("FP8 expert plan and scratch differ")),
        }
    }
}

/// One grouped product of `rows` through `bank` over the expert-major
/// `(counts, offsets)`.
fn operands<'a>(
    rows: &'a Float8Rows<'_>,
    bank: &'a Float8ExpertBank,
    (counts, offsets): (&'a DeviceBuffer<u32>, &'a DeviceBuffer<u32>),
    output: &'a mut DeviceBuffer<bf16>,
) -> VariableGroupedFp8Operands<'a> {
    VariableGroupedFp8Operands {
        input: rows.values,
        input_scales: rows.scales,
        weights: &bank.weight,
        weight_scales: &bank.scales,
        rows: counts,
        offsets,
        output,
    }
}

fn gather(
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
