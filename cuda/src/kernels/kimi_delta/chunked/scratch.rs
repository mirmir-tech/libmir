use mircuda::{Context, DeviceBuffer, DeviceElement, MemoryPool, Stream, bf16};

use super::{CHUNK, KimiDeltaChunked};
use crate::{
    Error, Result,
    kernels::{KimiDeltaSpec, geometry::product},
};

/// Entries between consecutive `[0, n]` pairs of the length table.
const LENGTH_STRIDE: usize = 4;
const PAIR_WIDTH: usize = 2;

/// Intermediates of chunked KDA for sequences of up to `capacity` tokens,
/// and the index tables the kernels read in place of per-call uploads.
#[derive(Debug)]
pub struct KimiDeltaChunkedScratch {
    pub(super) capacity: usize,
    /// Chunk-local cumulative decay in base 2, `[tokens, heads, key_dim]`.
    pub(super) cumulative: DeviceBuffer<f32>,
    /// `β · K Kᵀ` and `Q Kᵀ` under the decay, `[tokens, heads, CHUNK]`.
    pub(super) key_key: DeviceBuffer<f32>,
    pub(super) query_key: DeviceBuffer<f32>,
    /// `(I + β K Kᵀ)⁻¹`, `[tokens, heads, CHUNK]`.
    pub(super) inverse: DeviceBuffer<bf16>,
    pub(super) w: DeviceBuffer<bf16>,
    pub(super) u: DeviceBuffer<bf16>,
    /// Keys decayed to their chunk's end.
    pub(super) decayed_key: DeviceBuffer<bf16>,
    /// The state at every chunk start, `[chunks, heads, value_dim, key_dim]`.
    pub(super) chunks: DeviceBuffer<bf16>,
    /// Values less the carried state's prediction.
    pub(super) value: DeviceBuffer<bf16>,
    /// `[0, n]` at `LENGTH_STRIDE · n` for every `n` up to the capacity:
    /// one sequence's `cu_seqlens` of any length, 16-byte aligned as the
    /// kernels were specialized for.
    pub(super) lengths: DeviceBuffer<i32>,
    /// `(0, c)` for every chunk `c`.
    pub(super) chunk_indices: DeviceBuffer<i32>,
    /// `[0]`: the one sequence's first chunk.
    pub(super) chunk_offsets: DeviceBuffer<i32>,
}

impl KimiDeltaChunkedScratch {
    pub fn new(
        context: &Context,
        pool: &MemoryPool,
        stream: &Stream,
        spec: KimiDeltaSpec,
        capacity: usize,
    ) -> Result<Self> {
        KimiDeltaChunked::validate(spec)?;
        if capacity == 0 {
            return Err(Error::InvalidDecoderKernel("chunked Kimi Delta scratch requires tokens"));
        }
        let tokens_heads = product(capacity, spec.heads)?;
        let matrix = product(tokens_heads, CHUNK)?;
        let keys = product(tokens_heads, spec.key_dim)?;
        let values = product(tokens_heads, spec.value_dim)?;
        let chunks = capacity.div_ceil(CHUNK);
        let states = product(chunks, spec.state_elements()?)?;
        let mut lengths = Vec::with_capacity(product(capacity + 1, LENGTH_STRIDE)?);
        for length in 0..=capacity {
            lengths.extend([0, i32::try_from(length)?, 0, 0]);
        }
        let mut indices = Vec::with_capacity(product(chunks, PAIR_WIDTH)?);
        for chunk in 0..chunks {
            indices.extend([0, i32::try_from(chunk)?]);
        }
        Ok(Self {
            capacity,
            cumulative: pool.allocate(stream, keys)?,
            key_key: pool.allocate(stream, matrix)?,
            query_key: pool.allocate(stream, matrix)?,
            inverse: pool.allocate(stream, matrix)?,
            w: pool.allocate(stream, keys)?,
            u: pool.allocate(stream, values)?,
            decayed_key: pool.allocate(stream, keys)?,
            chunks: pool.allocate(stream, states)?,
            value: pool.allocate(stream, values)?,
            lengths: upload(context, pool, stream, &lengths)?,
            chunk_indices: upload(context, pool, stream, &indices)?,
            chunk_offsets: upload(context, pool, stream, &[0, 0])?,
        })
    }

    /// One sequence's `cu_seqlens`, `[0, tokens]`.
    pub(super) fn lengths(&self, tokens: usize) -> Result<DeviceBuffer<i32>> {
        let start = product(tokens, LENGTH_STRIDE)?;
        Ok(self.lengths.slice(start..start + PAIR_WIDTH)?)
    }

    /// Fills every intermediate with NaN, so a read before a write shows.
    #[cfg(all(test, target_os = "linux"))]
    pub(crate) fn poison(&mut self, context: &Context, stream: &Stream) -> Result<()> {
        for buffer in [&mut self.cumulative, &mut self.key_key, &mut self.query_key] {
            let mut host = context.allocate_pinned(buffer.len())?;
            host.copy_from_slice(&vec![f32::NAN; buffer.len()])?;
            stream.copy_to_device(&mut host, buffer)?;
        }
        for buffer in [
            &mut self.inverse,
            &mut self.w,
            &mut self.u,
            &mut self.decayed_key,
            &mut self.chunks,
            &mut self.value,
        ] {
            let mut host = context.allocate_pinned(buffer.len())?;
            host.copy_from_slice(&vec![bf16::from_f32(f32::NAN); buffer.len()])?;
            stream.copy_to_device(&mut host, buffer)?;
        }
        Ok(())
    }
}

fn upload<T: DeviceElement>(
    context: &Context,
    pool: &MemoryPool,
    stream: &Stream,
    values: &[T],
) -> Result<DeviceBuffer<T>> {
    let mut host = context.allocate_pinned(values.len())?;
    host.copy_from_slice(values)?;
    let mut device = pool.allocate(stream, values.len())?;
    stream.copy_to_device(&mut host, &mut device)?;
    Ok(device)
}
