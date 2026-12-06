//! Expanded attention over a context longer than the expansion holds: the
//! context runs in windows of at most the capacity, each expanded and
//! attended on its own, and the windows' outputs combine through their
//! log-sum-exps. Earlier windows lie wholly before the queries, which see
//! every key of them; the last window holds the queries and the keys before
//! them, under the causal mask.

use std::{iter::once, ops::Range};

use mircuda::{
    CompileOptions, Compiler, DeviceBuffer, LaunchConfig, Stream, TypedKernel, bf16, cuda_export,
    cuda_kernel_file,
};

use super::{
    CONTEXT_ROWS, LatentExpandedRow, LatentExpansion, LatentExpansionBuffers,
    context::ExpandedExtent, execute::linear,
};
use crate::{
    Error, Result,
    kernels::{
        geometry::{narrow, product},
        mla::{
            LatentAttention, LatentAttentionInputs, LatentAttentionLayer, LatentAttentionWorkspace,
            LatentCacheView,
        },
    },
};

const STARTS_THREADS: u32 = 32;
const MERGE_WARP_ALIGNMENT: usize = 32;
const MERGE_MAX_THREADS: usize = 256;
const QUERY_STARTS_RANGE: Range<usize> = 0..2;
const CONTEXTS_RANGE: Range<usize> = 2..3;
const CONTEXT_STARTS_RANGE: Range<usize> = 3..5;

cuda_export!(
    pub(super) WindowMergeKernel = "libmir_cuda_latent_window_merge_bf16"(
        window: &DeviceBuffer<bf16>, window_lse: &DeviceBuffer<f32>,
        merged: &mut DeviceBuffer<f32>, merged_lse: &mut DeviceBuffer<f32>, tokens: u32,
        heads: u32, value_dim: u32, head_dim: u32, first: u32,
    )
);

cuda_export!(
    pub(super) WindowFinishKernel = "libmir_cuda_latent_window_finish_bf16"(
        merged: &DeviceBuffer<f32>, output: &mut DeviceBuffer<bf16>, elements: u32,
    )
);

#[derive(Clone, Debug)]
pub(super) struct WindowKernels {
    merge: TypedKernel<WindowMergeKernel>,
    finish: TypedKernel<WindowFinishKernel>,
}

impl WindowKernels {
    pub(super) fn compile(compiler: &Compiler) -> Result<Self> {
        let source = cuda_kernel_file!("../../../../kernels/latent_windows_bf16.cu");
        let module = compiler.compile(source, &CompileOptions::default())?;
        Ok(Self {
            merge: module.kernel()?,
            finish: module.kernel()?,
        })
    }
}

/// The context windows of one sequence, as key ranges: the earlier ones
/// lie wholly before its queries and attend unmasked; the last ends with the
/// queries and attends under the causal mask.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LatentContextWindows {
    pub earlier: Vec<Range<usize>>,
    pub last: Range<usize>,
}

/// How the queries see one window's keys.
#[derive(Clone, Copy, Debug)]
enum WindowMask {
    Unmasked,
    Causal,
}

impl LatentContextWindows {
    fn masked(&self) -> impl Iterator<Item = (Range<usize>, WindowMask)> + '_ {
        let earlier = self.earlier.iter().map(|keys| (keys.clone(), WindowMask::Unmasked));
        earlier.chain(once((self.last.clone(), WindowMask::Causal)))
    }
}

impl LatentExpansion {
    /// The windows of `row`'s context for cache blocks of `block_size` rows
    /// ([`context_windows`]).
    #[must_use]
    pub fn windows(
        &self,
        row: LatentExpandedRow,
        block_size: usize,
    ) -> Option<LatentContextWindows> {
        context_windows(self.capacity, row, block_size)
    }
}

/// The windows of `row`'s context: each starts on a cache block
/// and a page of the expansion and holds at most `capacity` rows. `None`
/// when the queries and one such alignment step do not fit one window.
pub(in crate::kernels::mla) fn context_windows(
    capacity: usize,
    row: LatentExpandedRow,
    block_size: usize,
) -> Option<LatentContextWindows> {
    let align = lcm(block_size, CONTEXT_ROWS)?;
    let width = capacity / align * align;
    if row.tokens == 0 || row.tokens + align > width {
        return None;
    }
    let context = row.context();
    let last = context.saturating_sub(width).div_ceil(align) * align;
    let earlier = (0..last).step_by(width).map(|start| start..(start + width).min(last)).collect();
    Some(LatentContextWindows { earlier, last: last..context })
}

fn lcm(left: usize, right: usize) -> Option<usize> {
    let gcd = |mut a: usize, mut b: usize| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    (left > 0 && right > 0).then(|| left / gcd(left, right) * right)
}

impl LatentAttention {
    /// [`Self::execute_expanded`] for one sequence whose context exceeds the
    /// expansion, window by window ([`LatentExpansion::windows`]).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_expanded_windows(
        &self,
        stream: &Stream,
        expansion: &mut LatentExpansion,
        layer: &LatentAttentionLayer<'_>,
        cache: LatentCacheView<'_>,
        inputs: LatentAttentionInputs<'_>,
        row: LatentExpandedRow,
        (workspace, buffers): (&mut LatentAttentionWorkspace, &mut LatentExpansionBuffers),
        output: &mut DeviceBuffer<bf16>,
    ) -> Result<()> {
        let spec = self.spec;
        let windows = expansion
            .windows(row, spec.block_size)
            .ok_or(Error::InvalidPagedKv("latent context windows do not fit the expansion"))?;
        let tokens = row.tokens;
        self.check_expanded(tokens, &inputs, output)?;
        let head_dim = expansion.head_dim;
        let token_heads = product(tokens, spec.heads)?;
        let elements = product(token_heads, head_dim)?;
        let values = product(token_heads, spec.value_dim)?;
        buffers.check_window_capacity(token_heads, elements, values)?;
        let LatentCacheView { pages, block_tables, table_stride } = cache;
        self.prepare_rows(stream, tokens, layer, pages, &inputs, workspace)?;
        self.expanded_queries(stream, head_dim, layer, &inputs, tokens, (workspace, buffers))?;
        let queries = buffers.queries.slice(0..elements)?;
        for (index, (window, mask)) in windows.masked().enumerate() {
            let keys = window.len();
            let config = LaunchConfig {
                grid: (1, 1, 1),
                block: (STARTS_THREADS, 1, 1),
                shared_memory_bytes: 0,
            };
            self.expanded.starts.launch(
                stream,
                config,
                (&mut buffers.starts, narrow(tokens)?, narrow(keys)?),
            )?;
            let [query_starts, contexts, context_starts] = [
                buffers.starts.slice(QUERY_STARTS_RANGE)?,
                buffers.starts.slice(CONTEXTS_RANGE)?,
                buffers.starts.slice(CONTEXT_STARTS_RANGE)?,
            ];
            let first_block = window.start / spec.block_size;
            let needed_blocks = keys.div_ceil(spec.block_size);
            if first_block.saturating_add(needed_blocks) > block_tables.len() {
                return Err(Error::InvalidPagedKv("latent window exceeds block table"));
            }
            let tables = block_tables.slice(first_block..block_tables.len())?;
            let extent = ExpandedExtent::of([keys]);
            let paging = (&*pages, &tables, table_stride);
            self.expand_context(stream, expansion, layer, paging, (extent, 1, &contexts), buffers)?;
            let (key_pages, value_pages) =
                (buffers.keys.reinterpret::<u8>()?, buffers.values.reinterpret::<u8>()?);
            let mut attended = buffers.output.as_ref().unwrap_or(output).slice(0..elements)?;
            let blocks = keys.div_ceil(CONTEXT_ROWS);
            let attention = &expansion.attention;
            let statistics = &mut buffers.statistics;
            let scale = layer.softmax_scale;
            match mask {
                WindowMask::Causal => attention.execute_paged_varlen(
                    stream, &queries, &key_pages, &value_pages, &mut attended, &query_starts,
                    &contexts, &context_starts, &buffers.table, statistics, 1, tokens, tokens,
                    keys, blocks, CONTEXT_ROWS, scale,
                )?,
                WindowMask::Unmasked => attention.execute_paged_varlen_unmasked(
                    stream, &queries, &key_pages, &value_pages, &mut attended, &query_starts,
                    &contexts, &context_starts, &buffers.table, statistics, 1, tokens, tokens,
                    keys, blocks, CONTEXT_ROWS, scale,
                )?,
            }
            expansion.window_kernels.merge.launch(
                stream,
                LaunchConfig {
                    grid: (narrow(token_heads)?, 1, 1),
                    block: (
                        narrow(
                            spec.value_dim
                                .next_multiple_of(MERGE_WARP_ALIGNMENT)
                                .min(MERGE_MAX_THREADS),
                        )?,
                        1,
                        1,
                    ),
                    shared_memory_bytes: 0,
                },
                (
                    &attended,
                    &buffers.statistics,
                    &mut buffers.merged,
                    &mut buffers.merged_statistics,
                    narrow(tokens)?,
                    narrow(spec.heads)?,
                    narrow(spec.value_dim)?,
                    narrow(head_dim)?,
                    u32::from(index == 0),
                ),
            )?;
        }
        Ok(expansion.window_kernels.finish.launch(
            stream,
            linear(values)?,
            (&buffers.merged, output, narrow(values)?),
        )?)
    }
}
