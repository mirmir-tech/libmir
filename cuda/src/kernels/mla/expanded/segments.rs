//! Splits a packed launch whose contexts outgrow the expansion: long rows
//! attend on their own, window by window, and the rows between them (decode
//! rows, prompt tails) stay absorbed together.

use std::{
    collections::{HashMap, hash_map::Entry},
    ops::Range,
};

use mircuda::{Compiler, Context, DeviceBuffer, Stream, bf16};

use super::{LatentExpandedRow, LatentExpansion, LatentExpansionBuffers};
use crate::{
    Error, Result,
    kernels::mla::{
        LatentAbsorption, LatentAttention, LatentAttentionInputs, LatentAttentionLayer,
        LatentAttentionSpec, LatentAttentionWorkspace, LatentCacheView, LatentUpLayout,
    },
};

/// Absorption plans of partial launches kept at once.
const RETAINED_ABSORPTIONS: usize = 16;
/// Initial split count for the split-capable kernel template.
const INITIAL_SPLITS: usize = 2;

/// Consecutive queries of a launch that attend in one way.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LatentSegment {
    /// The queries of sequence `sequence`, window by window.
    Windows {
        sequence: usize,
        queries: Range<usize>,
    },
    Absorbed {
        queries: Range<usize>,
    },
}

/// The segments of `rows`, or `None` when no row attends in windows.
pub fn latent_segments(
    rows: &[LatentExpandedRow],
    windowed: impl Fn(LatentExpandedRow) -> bool,
) -> Option<Vec<LatentSegment>> {
    let mut segments = Vec::new();
    let mut end = 0;
    for (sequence, &row) in rows.iter().enumerate() {
        let queries = end..end + row.tokens;
        end = queries.end;
        if windowed(row) {
            segments.push(LatentSegment::Windows { sequence, queries });
        } else if let Some(LatentSegment::Absorbed { queries: previous }) = segments.last_mut() {
            previous.end = end;
        } else {
            segments.push(LatentSegment::Absorbed { queries });
        }
    }
    let windows = |segment: &LatentSegment| matches!(segment, LatentSegment::Windows { .. });
    segments.iter().any(windows).then_some(segments)
}

/// Plans of the absorbed segments: the split kernels that spread a few
/// queries over the device, and absorption plans by query count.
#[derive(Debug)]
pub struct LatentSegmentPlans {
    split: LatentAttention,
    absorptions: HashMap<(usize, LatentUpLayout), LatentAbsorption>,
}

impl LatentSegmentPlans {
    /// Plans for segments of launches with geometry `spec`.
    pub fn compile(compiler: &Compiler, spec: LatentAttentionSpec) -> Result<Self> {
        let spec = LatentAttentionSpec { splits: INITIAL_SPLITS, ..spec };
        Ok(Self {
            split: LatentAttention::compile(compiler, spec)?,
            absorptions: HashMap::new(),
        })
    }

    /// The attention of `tokens` queries and their absorption plan, within
    /// the workspace of `whole`.
    fn plan(
        &mut self,
        (context, stream): (&Context, &Stream),
        whole: &LatentAttention,
        layout: LatentUpLayout,
        tokens: usize,
    ) -> Result<(LatentAttention, &mut LatentAbsorption)> {
        let spec = whole.spec();
        let key = (tokens, layout);
        if !self.absorptions.contains_key(&key) && self.absorptions.len() >= RETAINED_ABSORPTIONS {
            self.absorptions.clear();
        }
        let absorption = match self.absorptions.entry(key) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                entry.insert(LatentAbsorption::new(context, stream, spec, layout, tokens)?)
            },
        };
        // The workspace holds the whole launch's queries times its splits.
        let held = spec.max_queries * spec.splits / tokens.max(1);
        let splits = LatentAttentionSpec::splits(spec.heads, tokens).min(held).max(1);
        let attention = if splits > 1 {
            self.split.with_splits(splits)
        } else {
            whole.with_splits(1)
        };
        Ok((attention, absorption))
    }
}

/// What the segments of one launch share.
#[derive(Debug)]
pub struct LatentSegmentedLaunch<'a> {
    pub context: &'a Context,
    pub stream: &'a Stream,
    pub attention: &'a LatentAttention,
    pub layer: &'a LatentAttentionLayer<'a>,
    pub rows: &'a [LatentExpandedRow],
    pub inputs: LatentAttentionInputs<'a>,
}

impl LatentSegmentedLaunch<'_> {
    // The output is written through its slices.
    #[allow(clippy::needless_pass_by_ref_mut)]
    pub fn execute(
        &self,
        segments: &[LatentSegment],
        plans: &mut LatentSegmentPlans,
        expansion: &mut LatentExpansion,
        cache: LatentCacheView<'_>,
        (workspace, buffers): (&mut LatentAttentionWorkspace, &mut LatentExpansionBuffers),
        output: &mut DeviceBuffer<bf16>,
    ) -> Result<()> {
        let spec = self.attention.spec();
        let LatentCacheView { pages, block_tables, table_stride } = cache;
        for segment in segments {
            let (LatentSegment::Windows { queries, .. } | LatentSegment::Absorbed { queries }) =
                segment;
            let width = spec.heads * spec.value_dim;
            let mut attended = output.slice(scaled(queries, width))?;
            let [query, latent] = [
                self.inputs
                    .query
                    .slice(scaled(queries, spec.heads * (spec.nope_dim + spec.rope_dim)))?,
                self.inputs.latent.slice(scaled(queries, spec.row_width()))?,
            ];
            let [positions, slot_mapping, query_sequences] = [
                self.inputs.positions.slice(queries.clone())?,
                self.inputs.slot_mapping.slice(queries.clone())?,
                self.inputs.query_sequences.slice(queries.clone())?,
            ];
            let inputs = LatentAttentionInputs {
                query: &query,
                latent: &latent,
                positions: &positions,
                slot_mapping: &slot_mapping,
                query_sequences: &query_sequences,
            };
            match segment {
                LatentSegment::Windows { sequence, .. } => {
                    let row = *self.rows.get(*sequence).ok_or(Error::InvalidPagedKv(
                        "latent window segment sequence is out of range",
                    ))?;
                    let first = sequence * table_stride;
                    let tables = block_tables.slice(first..first + table_stride)?;
                    let cache = LatentCacheView {
                        pages: &mut *pages,
                        block_tables: &tables,
                        table_stride,
                    };
                    let scratch = (&mut *workspace, &mut *buffers);
                    self.attention.execute_expanded_windows(
                        self.stream, expansion, self.layer, cache, inputs, row, scratch,
                        &mut attended,
                    )?;
                },
                LatentSegment::Absorbed { .. } => {
                    let layout = self.layer.up.layout();
                    let native = (self.context, self.stream);
                    let (attention, plan) =
                        plans.plan(native, self.attention, layout, queries.len())?;
                    let cache = LatentCacheView {
                        pages: &mut *pages,
                        block_tables,
                        table_stride,
                    };
                    attention.execute(
                        self.stream, plan, self.layer, cache, inputs, &mut *workspace,
                        &mut attended,
                    )?;
                },
            }
        }
        Ok(())
    }
}

fn scaled(queries: &Range<usize>, width: usize) -> Range<usize> {
    queries.start * width..queries.end * width
}
