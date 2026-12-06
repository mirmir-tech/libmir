//! One pass of the layer: norms, projections, latent attention (expanded
//! for one prefill sequence, absorbed otherwise) and the feed-forward tail.

use mircuda::{DeviceBuffer, bf16};

use super::{
    super::{LatentScratch, weights::QueryWeights},
    CudaLatentAttentionExecution, ExpandedExecution, LatentQuery, Placement, Query, bf16_buffer,
};
use crate::{
    CudaBackend, Error, PagedKvCache, Result,
    kernels::{
        LatentAbsorption, LatentAttention, LatentAttentionInputs, LatentAttentionLayer,
        LatentAttentionWorkspace, LatentCacheView, LatentExpandedRow, LatentExpandedRows,
        LatentExpansion, LatentExpansionBuffers, LatentRotary, LatentSegment,
        LatentSegmentedLaunch, latent_segments,
    },
};

impl CudaLatentAttentionExecution {
    // The scratch guard is used by the last statement; the lint cannot see it.
    #[allow(clippy::significant_drop_tightening)]
    pub(super) fn run(
        &mut self,
        input: &DeviceBuffer<bf16>,
        pages: &mut PagedKvCache,
        placement: &Placement<'_>,
        output: &mut DeviceBuffer<bf16>,
    ) -> Result<()> {
        let stream = self.backend.inner.stream.clone();
        let mut guard = self.scratch.lock()?;
        let scratch = &mut *guard;
        let latent_handle = self.latent_scratch.clone_handle();
        let mut latent_guard = latent_handle.lock()?;
        let LatentScratch {
            workspace,
            query: query_rows,
            latent,
            attended,
            query_latent,
            expansion: expansion_buffers,
        } = &mut *latent_guard;
        let weights = &self.layer.weights;
        self.input_norm.execute(
            &stream,
            input,
            bf16_buffer(&weights.input_norm)?,
            &mut scratch.normalized,
        )?;
        match &mut self.query {
            Query::Direct(projection) => {
                projection.execute(&scratch.normalized, query_rows)?;
            },
            Query::Latent(query) => {
                let LatentQuery { down, norm, up } = &mut **query;
                let (QueryWeights::Latent(query_weights), Some([raw, normalized])) =
                    (&weights.query, query_latent)
                else {
                    return Err(Error::InvalidDecoderKernel("query latent weights are missing"));
                };
                down.execute(&scratch.normalized, raw)?;
                norm.execute(&stream, raw, bf16_buffer(&query_weights.norm)?, normalized)?;
                up.execute(normalized, query_rows)?;
            },
        }
        self.key_value_down.execute(&scratch.normalized, latent)?;
        let layer = LatentAttentionLayer {
            latent_norm: bf16_buffer(&weights.key_value_norm)?,
            up: weights.up.weights(),
            rotary: self.layer.rotary.as_ref().map(|rotary| LatentRotary {
                inverse_frequencies: &rotary.inverse_frequencies,
                scale: rotary.scale,
            }),
            epsilon: self.geometry.latent_epsilon,
            softmax_scale: self.geometry.softmax_scale,
            temperature: self.geometry.temperature,
        };
        let cache = LatentCacheView {
            pages: pages.latent_rows_mut()?,
            block_tables: placement.tables,
            table_stride: placement.table_stride,
        };
        let inputs = LatentAttentionInputs {
            query: query_rows,
            latent,
            positions: placement.positions,
            slot_mapping: placement.slot_mapping,
            query_sequences: placement.sequences,
        };
        attend(
            (&self.backend, &self.attention, &mut self.absorption, &mut self.expanded),
            &layer,
            cache,
            inputs,
            placement.expanded,
            (workspace, expansion_buffers.as_mut()),
            attended,
        )?;
        self.output.execute(attended, &mut scratch.attention)?;
        self.tail.execute(input, scratch, output)
    }
}

fn attend(
    (backend, attention, absorption, expanded_execution): (
        &CudaBackend,
        &LatentAttention,
        &mut LatentAbsorption,
        &mut Option<ExpandedExecution>,
    ),
    layer: &LatentAttentionLayer<'_>,
    cache: LatentCacheView<'_>,
    inputs: LatentAttentionInputs<'_>,
    expanded_rows: Option<LatentExpandedRows<'_>>,
    (workspace, expansion_buffers): (
        &mut LatentAttentionWorkspace,
        Option<&mut LatentExpansionBuffers>,
    ),
    attended: &mut DeviceBuffer<bf16>,
) -> Result<()> {
    let stream = backend.inner.stream.clone();
    // Sequences whose queries repay expanding their contexts attend
    // expanded: at once where the contexts fit the expansion, long
    // sequences window by window; the rest stays absorbed.
    match (expanded_rows, expanded_execution, expansion_buffers) {
        (Some(rows), Some(expanded), Some(buffers))
            if repays(rows.rows()) && expanded.expansion.admits(buffers, rows.rows()) =>
        {
            let scratch = (workspace, buffers);
            attention.execute_expanded(
                &stream,
                &mut expanded.expansion,
                layer,
                cache,
                inputs,
                rows,
                scratch,
                attended,
            )
        },
        (Some(rows), Some(expanded), Some(buffers))
            if let Some(segments) =
                segments_for(&expanded.expansion, attention.spec().block_size, rows.rows()) =>
        {
            let launch = LatentSegmentedLaunch {
                context: &backend.inner.context,
                stream: &stream,
                attention,
                layer,
                rows: rows.rows(),
                inputs,
            };
            let scratch = (workspace, buffers);
            launch.execute(
                &segments,
                &mut expanded.segment_plans,
                &mut expanded.expansion,
                cache,
                scratch,
                attended,
            )
        },
        _ => attention.execute(&stream, absorption, layer, cache, inputs, workspace, attended),
    }
}

/// Whether expanding the sequences' contexts costs less than attending
/// absorbed. Expanding costs once per context row and saves on every query
/// over it (expanded attention runs several times narrower), so it repays
/// when the queries per context row, weighed by context, reach
/// [`EXPANDED_MIN_QUERIES`]: one sequence's queries repay only its context.
/// Contexts within [`EXPANDED_QUERY_RATIO`] rows per query expand as well,
/// as short prompts always have.
pub(super) fn repays(rows: &[LatentExpandedRow]) -> bool {
    if rows.is_empty() {
        return false;
    }
    let (queries, weighted, contexts) =
        rows.iter()
            .fold((0_usize, 0_usize, 0_usize), |(queries, weighted, contexts), row| {
                let context = row.context();
                (
                    queries.saturating_add(row.tokens),
                    weighted.saturating_add(context.saturating_mul(row.tokens)),
                    contexts.saturating_add(context),
                )
            });
    weighted >= contexts.saturating_mul(EXPANDED_MIN_QUERIES)
        || queries.saturating_mul(EXPANDED_QUERY_RATIO) >= contexts
}

/// How `rows` split, when some attend in windows.
fn segments_for(
    expansion: &LatentExpansion,
    block_size: usize,
    rows: &[LatentExpandedRow],
) -> Option<Vec<LatentSegment>> {
    latent_segments(rows, |row| windows_repay(row) && expansion.windows(row, block_size).is_some())
}

/// Whether a row attends in windows of its own beside other rows.
pub(super) const fn windows_repay(row: LatentExpandedRow) -> bool {
    row.tokens >= EXPANDED_MIN_QUERIES
}

/// Queries from which expanding repays at any depth. Expanded prefill
/// overtakes absorbed near 128-query chunks on DeepSeek-V2-Lite and between
/// 128 and 256 on Mistral Small 4 (over a 4096-token prefix), and near 40
/// on Kimi Linear (unrotated, 32 heads).
const EXPANDED_MIN_QUERIES: usize = 128;

/// Context rows per query within which expanding repays: about 22 on
/// Mistral Small 4 and 34 on `DeepSeek-V2-Lite` over a 4096-token prefix.
const EXPANDED_QUERY_RATIO: usize = 24;
