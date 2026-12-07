//! Arenas over placement sparse buffers. Each page array reserves the whole
//! configured cache as address space from the start, and a block takes memory
//! only once a session writes it: the arena never grows by copying, so the old
//! and new arrays are never resident together. A block's pages lie at
//! `[head, block]` for every head, so mapping a run of blocks maps one range
//! of tiles per head.

use std::{collections::BTreeSet, ops::Range, result::Result as StdResult};

use mirtal::{DType, Result as MirtalResult, memory::SparseBuffer};

mod release;

use super::{ArenaKey, ArenaPages};
use crate::engine::{Array, Error, Result, Stream};

const SPARSE_PAGE_ARRAY_LABEL: &str = "sparse page array";

/// One sparse buffer and the byte span of a single `[head, block]` slice in it.
#[derive(Debug)]
struct SparsePlane {
    buffer: SparseBuffer,
    block_bytes: usize,
}

/// The sparse buffers under an arena's page arrays, in [`ArenaPages::arrays`]
/// order, and which blocks have memory.
#[derive(Debug)]
pub(in crate::engine::kv::paged) struct SparsePages {
    layer: usize,
    planes: Vec<SparsePlane>,
    kv_heads: usize,
    capacity: usize,
    committed: Vec<bool>,
    committed_blocks: usize,
    /// Latest runtime allocation generation committed for each block.
    block_generation: Vec<u64>,
    /// Mapped blocks the runtime has freed since, whose tiles can return.
    freed: BTreeSet<usize>,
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
            specs.extend([(scales.clone(), DType::Float32), (scales, DType::Float32)]);
        }
        let mut planes = Vec::with_capacity(specs.len());
        let mut arrays = Vec::with_capacity(specs.len());
        for (shape, dtype) in specs {
            // One block of one head: every dimension after the block's.
            let elements = shape[2..]
                .iter()
                .try_fold(1_usize, |acc, &dim| acc.checked_mul(dim))
                .ok_or(Error::ShapeOverflow)?;
            let bytes = elements
                .checked_mul(usize::try_from(dtype.size())?)
                .ok_or(Error::ShapeOverflow)?;
            let total_bytes = key
                .kv_heads
                .checked_mul(capacity)
                .and_then(|rows| rows.checked_mul(bytes))
                .ok_or(Error::ShapeOverflow)?;
            let buffer = SparseBuffer::new(total_bytes)?;
            let shape = shape.into_iter().map(i32::try_from).collect::<StdResult<Vec<_>, _>>()?;
            arrays.push(Array::from_native(buffer.array(&shape, dtype)?)?);
            planes.push(SparsePlane { buffer, block_bytes: bytes });
        }
        let pages = unpack_pages(key.format.quantized(), arrays)?;
        Ok((
            pages,
            Self {
                layer: key.layer,
                planes,
                kv_heads: key.kv_heads,
                capacity,
                committed: vec![false; capacity],
                committed_blocks: 0,
                block_generation: vec![0; capacity],
                freed: BTreeSet::new(),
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
        generations: &[u64],
        stream: &Stream,
    ) -> Result<bool> {
        let mut validated = Vec::with_capacity(blocks.len());
        let mut fresh = Vec::new();
        for (index, &block) in blocks.iter().enumerate() {
            let block_index = usize::try_from(block)?;
            let committed = *self.committed.get(block_index).ok_or(Error::KvBlockOutOfRange {
                layer: self.layer,
                block,
                capacity: self.capacity,
            })?;
            let generation = generations.get(index).copied().unwrap_or(0);
            validated.push((block_index, generation));
            if !committed {
                fresh.push(block_index);
            }
        }
        fresh.sort_unstable();
        fresh.dedup();
        if fresh.is_empty() {
            for (block, generation) in validated {
                self.block_generation[block] = self.block_generation[block].max(generation);
                let _reused = self.freed.remove(&block);
            }
            return Ok(false);
        }
        let runs = runs(fresh.iter().copied());
        let committed_planes = self.commit_planes(&runs)?;
        let ready = self
            .planes
            .iter()
            .zip(pages.arrays())
            .map(|(plane, array)| plane.buffer.ready(array.native(), stream.native()))
            .collect::<MirtalResult<Vec<_>>>();
        let ready = match ready {
            Ok(ready) => ready,
            Err(error) => {
                self.rollback_planes(&committed_planes);
                return Err(error.into());
            },
        };
        let wrapped = match ready.into_iter().map(Array::from_native).collect::<Result<Vec<_>>>() {
            Ok(wrapped) => wrapped,
            Err(error) => {
                self.rollback_planes(&committed_planes);
                return Err(error);
            },
        };
        *pages = unpack_pages(matches!(pages, ArenaPages::Quantized { .. }), wrapped)?;
        for (block, generation) in validated {
            self.block_generation[block] = self.block_generation[block].max(generation);
            let _reused = self.freed.remove(&block);
        }
        for block in &fresh {
            self.committed[*block] = true;
        }
        self.committed_blocks += fresh.len();
        Ok(true)
    }

    fn commit_planes(&mut self, runs: &[Range<usize>]) -> Result<Vec<(usize, Vec<Range<usize>>)>> {
        let mut committed = Vec::with_capacity(self.planes.len());
        for plane_index in 0..self.planes.len() {
            let (tiles, added) = {
                let plane = &self.planes[plane_index];
                let tile = plane.buffer.tile_bytes();
                let mut tiles = Vec::with_capacity(runs.len() * self.kv_heads);
                let mut unmapped = BTreeSet::new();
                for head in 0..self.kv_heads {
                    for run in runs {
                        let start = (head * self.capacity + run.start) * plane.block_bytes;
                        let end = (head * self.capacity + run.end) * plane.block_bytes;
                        let range = start / tile..end.div_ceil(tile);
                        for index in range.clone() {
                            if !plane.buffer.mapped(index)? {
                                let _new = unmapped.insert(index);
                            }
                        }
                        tiles.push(range);
                    }
                }
                (tiles, crate::engine::kv::paged::pool::sparse::runs(unmapped))
            };
            if let Err(error) = self.planes[plane_index].buffer.commit(&tiles) {
                self.rollback_planes(&committed);
                return Err(error.into());
            }
            committed.push((plane_index, added));
        }
        Ok(committed)
    }

    fn rollback_planes(&mut self, committed: &[(usize, Vec<Range<usize>>)]) {
        for (plane_index, ranges) in committed {
            if !ranges.is_empty() {
                drop(self.planes[*plane_index].buffer.release(ranges));
            }
        }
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

fn unpack_pages(quantized: bool, arrays: Vec<Array>) -> Result<ArenaPages> {
    let mut arrays = arrays.into_iter();
    let mut next = || arrays.next().ok_or(Error::NullHandle(SPARSE_PAGE_ARRAY_LABEL));
    Ok(if quantized {
        ArenaPages::Quantized {
            keys: next()?,
            values: next()?,
            key_scales: next()?,
            value_scales: next()?,
        }
    } else {
        ArenaPages::Native { keys: next()?, values: next()? }
    })
}

#[cfg(test)]
mod tests;
