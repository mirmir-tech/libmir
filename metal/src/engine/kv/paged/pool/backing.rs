//! Where an arena's pages live, and how an arena is created over them.

use super::{Arena, ArenaKey, ArenaPages, sparse::SparsePages};
use crate::engine::{Array, Error, Result, Stream};

/// The pages a new arena holds: `initial` where it grows, `maximum` (the
/// configured cache) where it reserves the whole cache as address space.
#[derive(Clone, Copy, Debug)]
pub(in crate::engine::kv::paged) struct ArenaSize {
    pub(in crate::engine::kv::paged) initial: usize,
    pub(in crate::engine::kv::paged) maximum: usize,
}

/// Where an arena's pages live.
#[derive(Debug)]
pub(in crate::engine::kv::paged) enum Backing {
    /// Arrays holding pages up to the highest block bound, grown by copying
    /// (`growth`) where the device cannot map sparse buffers.
    Grown,
    /// Arrays over sparse buffers reserving the whole cache, each block
    /// taking memory once written (`sparse`).
    Sparse(SparsePages),
}

impl Arena {
    /// Makes `blocks` hold memory: grows a grown arena to the highest of
    /// them, or maps a sparse arena's blocks that have none. Returns whether
    /// a grown arena grew, leaving its old arrays to free.
    pub(in crate::engine::kv::paged) fn provide(
        &mut self,
        blocks: &[u32],
        maximum: usize,
        stream: &Stream,
    ) -> Result<bool> {
        match &mut self.backing {
            Backing::Grown => {
                let required = blocks.iter().max().map_or(0, |&block| block as usize + 1);
                self.grow(required, maximum, stream)
            },
            Backing::Sparse(sparse) => {
                let _mapped = sparse.commit(&mut self.pages, blocks, stream)?;
                Ok(false)
            },
        }
    }
}

pub(super) fn create(key: ArenaKey, size: ArenaSize, stream: &Stream) -> Result<Arena> {
    let ArenaSize { initial: capacity, maximum } = size;
    if maximum > 0 && SparsePages::supported() {
        let (pages, sparse) = SparsePages::create(key, maximum)?;
        return Ok(Arena {
            pages,
            capacity: maximum,
            page_size: key.page_size,
            kv_heads: key.kv_heads,
            head_dim: key.head_dim,
            backing: Backing::Sparse(sparse),
            #[cfg(test)]
            unbound_refs: vec![0; maximum],
        });
    }
    if capacity == 0 {
        return Err(Error::KvPageCapacity {
            layer: key.layer,
            required: 1,
            maximum: 0,
        });
    }
    let shape = mirtal::Shape::new([key.kv_heads, capacity, key.page_size, key.stored_dim])?;
    let graph = stream.native().graph();
    let keys = Array::from_native(graph.full(&shape, 0.0, key.dtype)?)?;
    let values = Array::from_native(graph.full(&shape, 0.0, key.dtype)?)?;
    let pages = if key.format.quantized() {
        let scale_shape = mirtal::Shape::new([key.kv_heads, capacity, key.page_size])?;
        ArenaPages::Quantized {
            keys,
            values,
            key_scales: Array::from_native(graph.full(
                &scale_shape,
                1.0,
                mirtal::DType::Float32,
            )?)?,
            value_scales: Array::from_native(graph.full(
                &scale_shape,
                1.0,
                mirtal::DType::Float32,
            )?)?,
        }
    } else {
        ArenaPages::Native { keys, values }
    };
    Ok(Arena {
        pages,
        capacity,
        page_size: key.page_size,
        kv_heads: key.kv_heads,
        head_dim: key.head_dim,
        backing: Backing::Grown,
        #[cfg(test)]
        unbound_refs: vec![0; capacity],
    })
}
