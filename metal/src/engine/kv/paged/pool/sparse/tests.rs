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
    let blocks = |range: std::ops::Range<u32>| range.collect::<Vec<_>>();
    let key = ArenaKey::new(0, 16, KvPageFormat::Native, 2, 128, mirtal::DType::Bfloat16)?;
    let (mut pages, mut sparse) = SparsePages::create(key, usize::try_from(4 * per_tile)?)?;
    assert!(sparse.commit(&mut pages, &blocks(0..2 * per_tile), &stream)?);
    assert_eq!(sparse.committed_blocks(), usize::try_from(2 * per_tile)?);

    // The first blocks of the second tile share it with the live rest.
    sparse.note_freed(&blocks(per_tile..per_tile + 4))?;
    assert_eq!(sparse.release_freed()?, 0);

    // The first tile of each head, in the key and value buffers.
    sparse.note_freed(&blocks(0..per_tile))?;
    assert_eq!(sparse.release_freed()?, 4 * tile);
    assert_eq!(sparse.committed_blocks(), usize::try_from(per_tile - 4)?);

    // A freed block taken again before the release keeps its memory.
    sparse.note_freed(&blocks(per_tile + 4..2 * per_tile))?;
    assert!(!sparse.commit(&mut pages, &[per_tile + 8], &stream)?);
    assert_eq!(sparse.release_freed()?, 0);
    Ok(())
}
