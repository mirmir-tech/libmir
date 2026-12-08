//! Expanded latent attention for prefill.
//!
//! The visible context's latent rows expand into per-head keys and values
//! (`latent · W_UKᵀ`, `latent · W_UVᵀ`) and one fused attention pass over
//! them replaces the absorbed latent attention. Absorbed attention works in
//! the latent width (`latent_rank + rope_dim` per score, `latent_rank` per
//! value) and pays it for every query; expanding once per chunk is cheaper
//! when a chunk holds many queries.

mod context;
mod execute;
mod segments;
mod windows;

use std::collections::HashMap;

use mircuda::{
    Compiler, Context, CublasGemmOperand, CublasGemmPlan, CublasGemmSpec, DeviceBuffer,
    FmhaBf16Plan, FmhaBf16Spec, MemoryPool, Stream, bf16,
};

use super::{LatentAttentionSpec, LatentUpLayout};
use crate::{Error, Result, kernels::geometry::product};

/// Context rows the expansion plans round up to, and the page size the
/// fused attention reads the expanded keys and values in.
const CONTEXT_ROWS: usize = 64;
/// Elements in [`LatentExpansionBuffers::starts`]: `[q0, q1, ctx_len, c0, c1]`.
const STARTS_LEN: usize = 5;
const REGIONS_BASE: usize = 1;
const EXPANDED_KV_COPIES: usize = 2;
const QUERY_AND_OUTPUT_COPIES: usize = 2;
const STATISTICS_BUFFERS: usize = 2;

/// Plans of expanded attention for one layer geometry.
#[derive(Debug)]
pub struct LatentExpansion {
    spec: LatentAttentionSpec,
    layout: LatentUpLayout,
    /// The fused attention's head width: the query/key width rounded up.
    head_dim: usize,
    /// Context tokens the buffers hold.
    capacity: usize,
    attention: FmhaBf16Plan,
    /// Key and value up-projection plans by padded context rows.
    plans: HashMap<usize, [CublasGemmPlan<bf16, bf16>; 2]>,
    /// Combine the windows of a context longer than the capacity.
    window_kernels: windows::WindowKernels,
    context: Context,
}

/// Scratch of expanded attention, shared by every layer of one geometry.
#[derive(Debug)]
pub struct LatentExpansionBuffers {
    /// `[capacity, latent_rank + rope_dim]` cache rows of the context.
    latent: DeviceBuffer<bf16>,
    /// `[capacity, heads, head_dim]`.
    keys: DeviceBuffer<bf16>,
    values: DeviceBuffer<bf16>,
    /// `[queries, heads, head_dim]`.
    queries: DeviceBuffer<bf16>,
    /// `[queries, heads, head_dim]` when values are narrower than heads.
    output: Option<DeviceBuffer<bf16>>,
    /// Query starts, context length and context starts of one sequence.
    starts: DeviceBuffer<u32>,
    /// `[sequences + 1]` first key page of every sequence.
    regions: DeviceBuffer<u32>,
    /// `[sequences, capacity / CONTEXT_ROWS]` key pages of every sequence.
    table: DeviceBuffer<u32>,
    /// Sequences one launch holds.
    sequences: usize,
    /// `[heads, queries]` softmax statistics.
    statistics: DeviceBuffer<f32>,
    /// `[queries, heads, value_dim]` outputs and `[heads, queries]`
    /// log-sum-exps of the context windows so far.
    merged: DeviceBuffer<f32>,
    merged_statistics: DeviceBuffer<f32>,
}

impl LatentExpansion {
    /// Plans for contexts of up to `capacity` tokens; `None` when no fused
    /// attention width holds the query/key and value widths.
    pub fn new(
        (context, compiler): (&Context, &Compiler),
        stream: &Stream,
        spec: LatentAttentionSpec,
        layout: LatentUpLayout,
        capacity: usize,
    ) -> Result<Option<Self>> {
        let Some(head_dim) = head_dim(spec) else {
            return Ok(None);
        };
        if capacity == 0 {
            return Ok(None);
        }
        let attention = FmhaBf16Spec::new(spec.heads, spec.heads, head_dim, head_dim)?;
        Ok(Some(Self {
            spec,
            layout,
            head_dim,
            capacity: capacity.div_ceil(CONTEXT_ROWS) * CONTEXT_ROWS,
            attention: FmhaBf16Plan::new(context, stream, attention)?,
            plans: HashMap::new(),
            window_kernels: windows::WindowKernels::compile(compiler)?,
            context: context.clone(),
        }))
    }

    #[must_use]
    /// Bytes of [`LatentExpansionBuffers`] for `capacity` context tokens,
    /// `queries` query tokens and `sequences` sequences.
    pub fn buffer_bytes(
        spec: LatentAttentionSpec,
        capacity: usize,
        (queries, sequences): (usize, usize),
    ) -> usize {
        let head_rows = spec.heads * head_dim(spec).unwrap_or(0);
        let pages = capacity.div_ceil(CONTEXT_ROWS);
        let bf16_elements = capacity * (spec.row_width() + EXPANDED_KV_COPIES * head_rows)
            + QUERY_AND_OUTPUT_COPIES * queries * head_rows;
        let u32_elements = STARTS_LEN + REGIONS_BASE + sequences * (pages + 1);
        let f32_elements = queries * spec.heads * (spec.value_dim + STATISTICS_BUFFERS);
        bf16_elements * size_of::<bf16>()
            + u32_elements * size_of::<u32>()
            + f32_elements * size_of::<f32>()
    }

    /// Context tokens one expansion holds.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Whether one launch of `rows` fits these plans and `buffers`.
    #[must_use]
    pub fn admits(&self, buffers: &LatentExpansionBuffers, rows: &[LatentExpandedRow]) -> bool {
        let pages: usize = rows.iter().map(|row| row.context().div_ceil(CONTEXT_ROWS)).sum();
        !rows.is_empty() && rows.len() <= buffers.sequences && pages * CONTEXT_ROWS <= self.capacity
    }

    /// Scratch for launches of up to `queries` query tokens in up to
    /// `sequences` sequences.
    pub fn buffers(
        &self,
        pool: &MemoryPool,
        stream: &Stream,
        (queries, sequences): (usize, usize),
    ) -> Result<LatentExpansionBuffers> {
        let spec = self.spec;
        let rows = product(spec.heads, self.head_dim)?;
        let allocate = |elements| pool.allocate::<bf16>(stream, elements);
        let pages = self.capacity / CONTEXT_ROWS;
        Ok(LatentExpansionBuffers {
            latent: allocate(product(self.capacity, spec.row_width())?)?,
            keys: allocate(product(self.capacity, rows)?)?,
            values: allocate(product(self.capacity, rows)?)?,
            queries: allocate(product(queries, rows)?)?,
            output: if spec.value_dim < self.head_dim {
                Some(allocate(product(queries, rows)?)?)
            } else {
                None
            },
            starts: pool.allocate(stream, STARTS_LEN)?,
            regions: pool.allocate(stream, sequences + REGIONS_BASE)?,
            table: pool.allocate(stream, product(sequences, pages)?)?,
            sequences,
            statistics: pool.allocate(stream, product(queries, spec.heads)?)?,
            merged: pool.allocate(stream, product(queries, spec.heads * spec.value_dim)?)?,
            merged_statistics: pool.allocate(stream, product(queries, spec.heads)?)?,
        })
    }

    /// Key and value up-projections of `rows` context rows.
    fn plans(
        &mut self,
        stream: &Stream,
        rows: usize,
    ) -> Result<&mut [CublasGemmPlan<bf16, bf16>; 2]> {
        if !self.plans.contains_key(&rows) {
            let spec = self.spec;
            let (rank, nope, value) = (spec.latent_rank, spec.nope_dim, spec.value_dim);
            // Every head reads the same latent rows (batch stride 0).
            let latent = operand(spec.row_width(), 0, false);
            let output = operand(product(spec.heads, self.head_dim)?, self.head_dim, false);
            let (key, value_weights) = match self.layout {
                LatentUpLayout::Fused => {
                    let head = product(nope + value, rank)?;
                    (operand(rank, head, true), operand(rank, head, true))
                },
                LatentUpLayout::Split => (
                    operand(nope, product(rank, nope)?, false),
                    operand(rank, product(value, rank)?, true),
                ),
            };
            let plan = |n, right| {
                CublasGemmPlan::new(
                    &self.context,
                    stream,
                    CublasGemmSpec::new((rows, n, rank, spec.heads), latent, right, output)?,
                )
            };
            let plans = [plan(nope, key)?, plan(value, value_weights)?];
            self.plans.insert(rows, plans);
        }
        self.plans
            .get_mut(&rows)
            .ok_or(Error::InvalidPagedKv("latent expansion plan is missing"))
    }
}

/// The fused attention width for the query/key and value widths: paged
/// `FlashAttention` 2 runs 64-, 128-, 192- and 256-wide heads; wider
/// geometries keep absorbed attention.
const PAGED_HEAD_DIMS: [usize; 4] = [64, 128, 192, 256];

impl LatentExpansionBuffers {
    pub(super) fn check_window_capacity(
        &self,
        token_heads: usize,
        elements: usize,
        values: usize,
    ) -> Result<()> {
        let valid = self.sequences > 0
            && self.queries.len() >= elements
            && self.statistics.len() >= token_heads
            && self.merged.len() >= values
            && self.merged_statistics.len() >= token_heads
            && self.output.as_ref().is_none_or(|out| out.len() >= elements);
        if valid {
            Ok(())
        } else {
            Err(Error::InvalidPagedKv("latent expansion buffers too small for windows"))
        }
    }
}

fn head_dim(spec: LatentAttentionSpec) -> Option<usize> {
    let width = (spec.nope_dim + spec.rope_dim).max(spec.value_dim);
    PAGED_HEAD_DIMS.into_iter().find(|&dim| dim >= width)
}

const fn operand(leading: usize, stride: usize, transposed: bool) -> CublasGemmOperand {
    CublasGemmOperand { leading, stride, transposed }
}

pub use execute::{LatentExpandedMetadata, LatentExpandedRow, LatentExpandedRows};
pub use segments::{LatentSegment, LatentSegmentPlans, LatentSegmentedLaunch, latent_segments};
#[cfg(all(test, target_os = "linux"))]
pub(super) use windows::context_windows;
