//! Arenas over placement sparse buffers. Each page array reserves the whole
//! configured cache as address space from the start, and a block takes memory
//! only once a session writes it: the arena never grows by copying, so the old
//! and new arrays are never resident together. A block's pages lie at
//! `[head, block]` for every head, so mapping a run of blocks maps one range
//! of tiles per head.

use std::ops::Range;

use mirtal::memory::SparseBuffer;

mod release;

use super::{ArenaKey, ArenaPages};
use crate::engine::{Array, Error, Result, Stream};

/// The sparse buffers under an arena's page arrays, in [`ArenaPages::arrays`]
/// order, and which blocks have memory.
#[derive(Debug)]
pub(in crate::engine::kv::paged) struct SparsePages {
    buffers: Vec<SparseBuffer>,
    /// Bytes one block of one head takes in each buffer.
    block_bytes: Vec<usize>,
    kv_heads: usize,
    capacity: usize,
    committed: Vec<bool>,
    committed_blocks: usize,
    /// Mapped blocks the runtime has freed since, whose tiles can return.
    freed: std::collections::BTreeSet<usize>,
}

impl SparsePages {
    /// Whether this device maps sparse buffers.
    pub(in crate::engine::kv::paged) fn supported() -> bool {
        SparseBuffer::supported()
    }

    /// Page arrays for `capacity` blocks over sparse buffers, none mapped.
    pub(in crate::engine::kv::paged) fn create(
        key: ArenaKey,
        capacity: usize,
    ) -> Result<(ArenaPages, Self)> {
        let pages = vec![key.kv_heads, capacity, key.page_size, key.stored_dim];
        let mut specs = vec![(pages.clone(), key.dtype), (pages, key.dtype)];
        if key.format.quantized() {
            let scales = vec![key.kv_heads, capacity, key.page_size];
            specs.extend([
                (scales.clone(), mirtal::DType::Float32),
                (scales, mirtal::DType::Float32),
            ]);
        }
        let mut buffers = Vec::with_capacity(specs.len());
        let mut arrays = Vec::with_capacity(specs.len());
        let mut block_bytes = Vec::with_capacity(specs.len());
        for (shape, dtype) in specs {
            // One block of one head: every dimension after the block's.
            let bytes = shape[2..].iter().product::<usize>() * usize::try_from(dtype.size())?;
            let buffer = SparseBuffer::new(key.kv_heads * capacity * bytes)?;
            let shape = shape
                .into_iter()
                .map(i32::try_from)
                .collect::<std::result::Result<Vec<_>, _>>()?;
            arrays.push(Array::from_native(buffer.array(&shape, dtype)?)?);
            buffers.push(buffer);
            block_bytes.push(bytes);
        }
        let mut arrays = arrays.into_iter();
        let mut next = || arrays.next().ok_or(Error::NullHandle("sparse page array"));
        let pages = if key.format.quantized() {
            ArenaPages::Quantized {
                keys: next()?,
                values: next()?,
                key_scales: next()?,
                value_scales: next()?,
            }
        } else {
            ArenaPages::Native { keys: next()?, values: next()? }
        };
        Ok((
            pages,
            Self {
                buffers,
                block_bytes,
                kv_heads: key.kv_heads,
                capacity,
                committed: vec![false; capacity],
                committed_blocks: 0,
                freed: std::collections::BTreeSet::new(),
            },
        ))
    }

    /// Blocks with memory.
    pub(in crate::engine::kv::paged) const fn committed_blocks(&self) -> usize {
        self.committed_blocks
    }

    /// Maps memory for the `blocks` that have none, and replaces `pages` with
    /// arrays the GPU reads only once the mappings are in place. Returns
    /// whether it mapped any.
    pub(in crate::engine::kv::paged) fn commit(
        &mut self,
        pages: &mut ArenaPages,
        blocks: &[u32],
        stream: &Stream,
    ) -> Result<bool> {
        let mut fresh = Vec::new();
        for &block in blocks {
            let block = usize::try_from(block)?;
            let _reused = self.freed.remove(&block);
            let slot = self.committed.get_mut(block).ok_or(Error::KvBlockOutOfRange {
                layer: 0,
                block: u32::try_from(block)?,
                capacity: self.capacity,
            })?;
            if !*slot {
                *slot = true;
                fresh.push(block);
            }
        }
        if fresh.is_empty() {
            return Ok(false);
        }
        self.committed_blocks += fresh.len();
        fresh.sort_unstable();
        let runs = runs(fresh.iter().copied());
        for (buffer, &bytes) in self.buffers.iter_mut().zip(&self.block_bytes) {
            let tile = buffer.tile_bytes();
            let mut tiles = Vec::with_capacity(runs.len() * self.kv_heads);
            for head in 0..self.kv_heads {
                for run in &runs {
                    let start = (head * self.capacity + run.start) * bytes;
                    let end = (head * self.capacity + run.end) * bytes;
                    tiles.push(start / tile..end.div_ceil(tile));
                }
            }
            buffer.commit(&tiles)?;
        }
        let ready = self
            .buffers
            .iter()
            .zip(pages.arrays())
            .map(|(buffer, array)| buffer.ready(array.native(), stream.native()))
            .collect::<mirtal::Result<Vec<_>>>()?;
        *pages = rebuild(pages, ready)?;
        Ok(true)
    }
}

/// Consecutive blocks of sorted `blocks`.
fn runs(blocks: impl IntoIterator<Item = usize>) -> Vec<Range<usize>> {
    let mut runs: Vec<Range<usize>> = Vec::new();
    for block in blocks {
        match runs.last_mut() {
            Some(run) if run.end == block => run.end += 1,
            _ => runs.push(block..block + 1),
        }
    }
    runs
}

fn rebuild(pages: &ArenaPages, arrays: Vec<mirtal::Array>) -> Result<ArenaPages> {
    let mut arrays = arrays.into_iter().map(Array::from_native);
    let mut next = || arrays.next().ok_or(Error::NullHandle("sparse page array"))?;
    Ok(match pages {
        ArenaPages::Native { .. } => ArenaPages::Native { keys: next()?, values: next()? },
        ArenaPages::Quantized { .. } => ArenaPages::Quantized {
            keys: next()?,
            values: next()?,
            key_scales: next()?,
            value_scales: next()?,
        },
    })
}

#[cfg(test)]
mod tests;
