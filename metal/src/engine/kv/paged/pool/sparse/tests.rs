use std::{ops::Range, slice};

use runtime::kv::{BlockId, FreedBlock};

use super::{super::ArenaKey, SparsePages, runs};
use crate::engine::{KvPageFormat, Result, Stream};

#[test]
fn coalesces_sorted_blocks_into_runs() {
    assert_eq!(runs([2, 3, 4, 9, 11, 12]), vec![2..5, 9..10, 11..13]);
}

/// One block of one head takes 4 KiB (16 tokens of 128 BF16 channels), so a
/// tile holds `tile / 4096` blocks of a head, and freed blocks return memory
/// only once a whole tile is free.
#[test]
fn releases_only_tiles_whose_blocks_are_all_free() -> Result<()> {
    if !SparsePages::supported() {
        return Ok(());
    }
    let stream = Stream::new_gpu()?;
    let tile = mirtal::memory::SparseBuffer::new(1)?.tile_bytes();
    let per_tile = u32::try_from(tile / 4096)?;
    let blocks = |range: Range<u32>| range.collect::<Vec<_>>();
    let freed = |range: Range<u32>, generation: u64| {
        range.map(|id| FreedBlock { id: BlockId(id), generation }).collect::<Vec<_>>()
    };
    let key = ArenaKey::new(0, 16, KvPageFormat::Native, 2, 128, mirtal::DType::Bfloat16)?;
    let (mut pages, mut sparse) = SparsePages::create(key, usize::try_from(4 * per_tile)?)?;
    let initial = blocks(0..2 * per_tile);
    let gens = vec![1; initial.len()];
    assert!(sparse.commit(&mut pages, &initial, &gens, &stream)?);
    assert_eq!(sparse.committed_blocks(), usize::try_from(2 * per_tile)?);

    // The first blocks of the second tile share it with the live rest.
    sparse.note_freed(&freed(per_tile..per_tile + 4, 1))?;
    assert!(!sparse.has_releasable_tiles());
    assert_eq!(sparse.release_freed()?, 0);

    // The first tile of each head, in the key and value buffers.
    sparse.note_freed(&freed(0..per_tile, 1))?;
    assert!(sparse.has_releasable_tiles());
    assert_eq!(sparse.release_freed()?, 4 * tile);
    assert!(!sparse.has_releasable_tiles());
    assert_eq!(sparse.committed_blocks(), usize::try_from(per_tile - 4)?);

    // A freed block taken again before the release keeps its memory.
    sparse.note_freed(&freed(per_tile + 4..2 * per_tile, 1))?;
    assert!(!sparse.commit(&mut pages, &[per_tile + 8], &[2], &stream)?);
    assert_eq!(sparse.release_freed()?, 0);
    Ok(())
}

/// Regression for the delayed-free race: free -> take -> re-allocate -> commit
/// (new generation) -> stale `note_freed` (old generation) must NOT unmap the
/// re-allocated block.
#[test]
fn stale_freed_generation_never_unmaps_reallocated_block() -> Result<()> {
    if !SparsePages::supported() {
        return Ok(());
    }
    let stream = Stream::new_gpu()?;
    let tile = mirtal::memory::SparseBuffer::new(1)?.tile_bytes();
    let per_tile = u32::try_from(tile / 4096)?;
    let key = ArenaKey::new(0, 16, KvPageFormat::Native, 2, 128, mirtal::DType::Bfloat16)?;
    let (mut pages, mut sparse) = SparsePages::create(key, usize::try_from(2 * per_tile)?)?;

    // Session 1 commits tile 0 at generation 1.
    let tile_zero = (0..per_tile).collect::<Vec<_>>();
    assert!(sparse.commit(&mut pages, &tile_zero, &vec![1; tile_zero.len()], &stream)?);

    // Session 1 frees tile 0 (gen 1), then Session 2 re-allocates and commits
    // block 0 at generation 2 before Session 1's delayed `note_freed` arrives.
    assert!(!sparse.commit(&mut pages, &[0], &[2], &stream)?);

    // Delayed free for generation 1 arrives for the whole tile.
    let stale = tile_zero
        .iter()
        .map(|&id| FreedBlock { id: BlockId(id), generation: 1 })
        .collect::<Vec<_>>();
    sparse.note_freed(&stale)?;

    // Block 0 (gen 2) is still live, so the tile cannot be unmapped and block
    // 0 stays committed.
    assert_eq!(sparse.release_freed()?, 0);
    assert!(sparse.committed[0]);
    assert_eq!(sparse.committed_blocks(), 1);
    Ok(())
}

/// Partial-plane commit failure rolls back tiles newly mapped on earlier planes
/// without unmapping tiles belonging to already-committed blocks.
#[test]
fn rollback_planes_unmaps_only_newly_committed_tiles() -> Result<()> {
    if !SparsePages::supported() {
        return Ok(());
    }
    let stream = Stream::new_gpu()?;
    let tile = mirtal::memory::SparseBuffer::new(1)?.tile_bytes();
    let per_tile = u32::try_from(tile / 4096)?;
    let key = ArenaKey::new(0, 16, KvPageFormat::Native, 2, 128, mirtal::DType::Bfloat16)?;
    let (mut pages, mut sparse) = SparsePages::create(key, usize::try_from(2 * per_tile)?)?;

    // Commit block 0 on tile 0.
    assert!(sparse.commit(&mut pages, &[0], &[1], &stream)?);
    let baseline: usize = sparse.planes.iter().map(|plane| plane.buffer.mapped_bytes()).sum();

    // Commit tile 1 directly via `commit_planes`, then simulate a later failure
    // by rolling back. Mapped bytes must return exactly to the baseline.
    let start = usize::try_from(per_tile)?;
    let run = start..start + 1;
    let committed = sparse.commit_planes(slice::from_ref(&run))?;
    let after_map: usize = sparse.planes.iter().map(|plane| plane.buffer.mapped_bytes()).sum();
    assert!(after_map > baseline);

    sparse.rollback_planes(&committed);
    let after_rollback: usize = sparse.planes.iter().map(|plane| plane.buffer.mapped_bytes()).sum();
    assert_eq!(after_rollback, baseline);
    Ok(())
}
