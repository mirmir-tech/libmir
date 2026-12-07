use runtime::kv::{BlockId, BlockMove};

use super::{
    fixture::{Family, load_family},
    *,
};

fn table(ids: &[u32]) -> BlockTable {
    let mut table = BlockTable::with_block_size(16);
    for &id in ids {
        table.push(BlockId(id));
    }
    table
}

fn logits(
    model: &mut LoadedModel,
    prompt: &[u32],
    ids: &[u32],
    cached_tokens: usize,
) -> Result<(Vec<f32>, usize)> {
    let session = Uuid::new_v4();
    let prefill = model.prefill_with_budget(
        session,
        prompt,
        &[],
        &SamplingLogits::Full,
        &table(ids),
        cached_tokens,
        &mut |_| {},
    )?;
    let NativeOutput::Logits(logits) = prefill.output else {
        return Err(Error::InvalidPrefillBatch("expected logits".into()));
    };
    let values = logits.to_vec_f32(model.stream())?;
    model.release_session(session)?;
    Ok((values, prefill.prefix_cache_tokens))
}

fn close(actual: &[f32], expected: &[f32]) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(a, b)| (a - b).abs() <= b.abs().mul_add(1e-4, 1e-4))
}

/// A short prompt sharing a long prompt's first block takes the blocks right
/// after it once the long prompt's continuation moves out of its way: the long
/// prompt then resumes from the moved blocks with the logits it had.
#[test]
fn moved_blocks_keep_a_long_prompts_continuation() -> Result<()> {
    let (mut model, directory) = load_family(Family::Clamped, 0)?;
    model.info.prefill_step = 16;
    let long = (0..49).map(|index| index % 64).collect::<Vec<u32>>();
    let mut short = long[..40].to_vec();
    short[16..].iter_mut().for_each(|token| *token = (*token + 7) % 64);
    let (expected, _) = logits(&mut model, &long, &[10, 11, 12, 13], 0)?;
    logits(&mut model, &long, &[0, 1, 2, 3], 0)?;
    let moves = [(1, 4), (2, 5), (3, 6)].map(|(from, to)| BlockMove {
        from: BlockId(from),
        to: BlockId(to),
        to_generation: 1,
    });
    model.move_blocks(&moves, &[])?;
    logits(&mut model, &short, &[0, 1, 2], 16)?;
    let (resumed, prefix) = logits(&mut model, &long, &[0, 4, 5, 6], 48)?;
    assert_eq!(prefix, 48);
    assert!(close(&resumed, &expected));
    let (overwritten, _) = logits(&mut model, &long, &[0, 1, 2, 3], 48)?;
    assert!(!close(&overwritten, &expected));
    drop(model);
    std::fs::remove_dir_all(directory)?;
    Ok(())
}
