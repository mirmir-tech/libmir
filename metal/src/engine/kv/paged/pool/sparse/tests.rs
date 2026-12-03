use super::{super::ArenaKey, SparsePages, runs};
use crate::engine::{KvPageFormat, Result, Stream};

#[test]
fn coalesces_sorted_blocks_into_runs() {
    assert_eq!(runs([2, 3, 4, 9, 11, 12]), vec![2..5, 9..10, 11..13]);
}

/// A 64 KiB tile holds 16 blocks of one head (16 tokens of 128 BF16
/// channels), so freed blocks return memory only once a whole tile is free.
#[test]
fn releases_only_tiles_whose_blocks_are_all_free() -> Result<()> {
    if !SparsePages::supported() {
        return Ok(());
    }
    let stream = Stream::new_gpu()?;
    let key = ArenaKey::new(0, 16, KvPageFormat::Native, 2, 128, mirtal::DType::Bfloat16)?;
    let (mut pages, mut sparse) = SparsePages::create(key, 64)?;
    let written = (0..32).collect::<Vec<u32>>();
    assert!(sparse.commit(&mut pages, &written, &stream)?);
    assert_eq!(sparse.committed_blocks(), 32);

    // Blocks 16..20 share their tiles with live blocks 20..32.
    sparse.note_freed(&[16, 17, 18, 19])?;
    assert_eq!(sparse.release_freed()?, 0);
    assert_eq!(sparse.committed_blocks(), 28);

    // Blocks 0..16 fill one tile per head in the key and value buffers.
    sparse.note_freed(&(0..16).collect::<Vec<u32>>())?;
    assert_eq!(sparse.release_freed()?, 4 << 16);
    assert_eq!(sparse.committed_blocks(), 12);

    // A freed block taken again before the release keeps its memory.
    sparse.note_freed(&(20..32).collect::<Vec<u32>>())?;
    assert!(!sparse.commit(&mut pages, &[24], &stream)?);
    assert_eq!(sparse.release_freed()?, 0);
    Ok(())
}
