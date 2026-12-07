//! On-demand residency: cached prefixes bounded by live requests, and
//! tables kept one run.

use super::{model, *};

/// Storage grown on demand takes a new block only once cached prefixes hold
/// no more blocks than live requests; preallocated storage keeps every
/// cached prefix.
#[test]
fn on_demand_residency_reuses_cached_blocks_before_new_ones() -> Result<()> {
    let config = CacheConfig {
        block_size: 1,
        block_count: 8,
        dtype: KvCacheDType::Auto,
    };
    let gemma = model("gemma");
    for (residency, expected) in
        [(KvResidency::OnDemand, BlockId(0)), (KvResidency::Preallocated, BlockId(2))]
    {
        let mut cache = KvCache::with_residency(config, residency);
        let first = cache.allocate_blocks(2)?;
        for (token, block) in (0_u32..).zip(first.blocks()) {
            let _hash = cache.commit_prefix_block(&gemma, None, *block, &[token])?;
        }
        let _released = cache.release_table(&first)?;
        let next = cache.allocate()?;
        assert_eq!(next, expected, "{residency:?}");
        assert_eq!(
            cache.stats().cached_prefixes,
            if expected == BlockId(0) {
                1
            } else {
                2
            }
        );
        // A live request needing more than the cached prefixes give back
        // grows the storage.
        let wide = cache.allocate_blocks(3)?;
        assert_eq!(wide.blocks().len(), 3);
    }
    Ok(())
}

/// Storage grown on demand keeps a table's blocks consecutive: it grows
/// right after the table's last block, else takes a long enough free run.
#[test]
fn on_demand_tables_stay_consecutive() -> Result<()> {
    let config = CacheConfig {
        block_size: 1,
        block_count: 16,
        dtype: KvCacheDType::Auto,
    };
    let mut cache = KvCache::with_residency(config, KvResidency::OnDemand);
    let first = cache.allocate_blocks(3)?;
    let second = cache.allocate_blocks(2)?;
    assert_eq!(second.blocks(), [BlockId(3), BlockId(4)]);
    let _released = cache.release_table(&first)?;
    assert_eq!(cache.allocate_after(Some(BlockId(4)))?, BlockId(5));
    let _hole = cache.allocate_after(Some(BlockId(9)))?;
    let run = cache.allocate_blocks_after(2, Some(BlockId(9)))?;
    assert_eq!(run.blocks(), [BlockId(0), BlockId(1)]);
    let wide = cache.allocate_blocks(3)?;
    assert_eq!(wide.blocks(), [BlockId(6), BlockId(7), BlockId(8)]);
    Ok(())
}

/// A short prompt diverging from a long cached one after their shared prefix
/// leaves the long prompt's cached continuation for its next request: the
/// short one's blocks go elsewhere, even as a second run.
#[test]
fn a_short_prompt_leaves_a_long_prompts_continuation_cached() -> Result<()> {
    let config = CacheConfig {
        block_size: 1,
        block_count: 32,
        dtype: KvCacheDType::Auto,
    };
    let mut cache = KvCache::with_residency(config, KvResidency::OnDemand);
    let gemma = model("gemma");
    let long = cache.allocate_blocks(6)?;
    let mut parent = None;
    for (token, block) in (0_u32..).zip(long.blocks()) {
        parent = Some(cache.commit_prefix_block(&gemma, parent, *block, &[token])?);
    }
    let _released = cache.release_table(&long)?;
    for block in &long.blocks()[..2] {
        cache.retain(*block)?;
    }
    let short = cache.allocate_blocks_after(2, Some(BlockId(1)))?;
    assert!(short.blocks().iter().all(|block| block.0 >= 6), "{:?}", short.blocks());
    let probe = cache.probe_prefix(&gemma, &[0, 1, 2, 3, 4, 5]);
    assert_eq!(probe.cached_tokens, 6);
    Ok(())
}

/// A cache whose free blocks below the resident ones are scattered evicts
/// the oldest idle prefix, taken in a run, for a table that needs a run.
#[test]
fn a_full_on_demand_cache_frees_a_run_for_a_table() -> Result<()> {
    let config = CacheConfig {
        block_size: 1,
        block_count: 16,
        dtype: KvCacheDType::Auto,
    };
    let mut cache = KvCache::with_residency(config, KvResidency::OnDemand);
    let gemma = model("gemma");
    let old = cache.allocate_blocks(4)?;
    let mut parent = None;
    for (token, block) in (0_u32..).zip(old.blocks()) {
        parent = Some(cache.commit_prefix_block(&gemma, parent, *block, &[token])?);
    }
    let _released = cache.release_table(&old)?;
    let live = cache.allocate_blocks(4)?;
    assert_eq!(live.blocks(), [BlockId(4), BlockId(5), BlockId(6), BlockId(7)]);
    let run = cache.allocate_blocks(3)?;
    assert_eq!(run.blocks(), [BlockId(0), BlockId(1), BlockId(2)]);
    Ok(())
}

/// Past half the cache, storage grows for live requests only: a request
/// takes the blocks of idle cached prefixes before a new one.
#[test]
fn past_half_the_cache_idle_prefixes_give_their_blocks_back() -> Result<()> {
    let config = CacheConfig {
        block_size: 1,
        block_count: 8,
        dtype: KvCacheDType::Auto,
    };
    let mut cache = KvCache::with_residency(config, KvResidency::OnDemand);
    let gemma = model("gemma");
    let first = cache.allocate_blocks(4)?;
    let mut parent = None;
    for (token, block) in (0_u32..).zip(first.blocks()) {
        parent = Some(cache.commit_prefix_block(&gemma, parent, *block, &[token])?);
    }
    let _released = cache.release_table(&first)?;
    // Four idle blocks, more than the live request needs: within half the
    // cache it would keep them, past it it reuses them.
    let next = cache.allocate_blocks(1)?;
    assert!(next.blocks()[0].0 < 4, "{:?}", next.blocks());
    Ok(())
}

/// A short prompt resuming a long cached one's prefix moves the long one's
/// cached continuation instead of dropping it: its table continues in one
/// run, the long prompt stays cached in full at the moved blocks, and the
/// moves name what the backend copies.
#[test]
fn a_short_prompt_moves_a_long_prompts_continuation_out_of_its_way() -> Result<()> {
    let config = CacheConfig {
        block_size: 1,
        block_count: 32,
        dtype: KvCacheDType::Auto,
    };
    let mut cache = KvCache::with_residency(config, KvResidency::OnDemand);
    let gemma = model("gemma");
    let long = cache.allocate_blocks(6)?;
    let mut parent = None;
    for (token, block) in (0_u32..).zip(long.blocks()) {
        parent = Some(cache.commit_prefix_block(&gemma, parent, *block, &[token])?);
    }
    let _released = cache.release_table(&long)?;
    for block in &long.blocks()[..2] {
        cache.retain(*block)?;
    }
    let (short, moves) = cache.allocate_blocks_relocating(2, Some(BlockId(1)))?;
    assert_eq!(short.blocks(), [BlockId(2), BlockId(3)]);
    assert_eq!(
        moves,
        [
            BlockMove {
                from: BlockId(2),
                to: BlockId(6),
                to_generation: 1
            },
            BlockMove {
                from: BlockId(3),
                to: BlockId(7),
                to_generation: 1
            },
        ]
    );
    let probe = cache.probe_prefix(&gemma, &[0, 1, 2, 3, 4, 5]);
    assert_eq!(probe.cached_tokens, 6);
    assert_eq!(probe.cached_blocks[2..4], [BlockId(6), BlockId(7)]);
    Ok(())
}

/// A long new run leaves room after the run before it for that table to
/// continue in one run; a short one takes the blocks right after it.
#[test]
fn a_long_run_leaves_room_for_the_one_before_it() -> Result<()> {
    let config = CacheConfig {
        block_size: 4096,
        block_count: 64,
        dtype: KvCacheDType::Auto,
    };
    let mut cache = KvCache::with_residency(config, KvResidency::OnDemand);
    let first = cache.allocate_blocks(16)?;
    let second = cache.allocate_blocks(16)?;
    assert_eq!(second.blocks().first(), Some(&BlockId(18)));
    let continued = cache.allocate_blocks_after(2, first.blocks().last().copied())?;
    assert_eq!(continued.blocks(), [BlockId(16), BlockId(17)]);
    let short = cache.allocate_blocks(2)?;
    assert_eq!(short.blocks(), [BlockId(34), BlockId(35)]);
    Ok(())
}

/// Mapped storage leaves room after every run, short ones included, as free
/// blocks between runs take no memory.
#[test]
fn mapped_storage_leaves_room_after_short_runs() -> Result<()> {
    let config = CacheConfig {
        block_size: 16,
        block_count: 64,
        dtype: KvCacheDType::Auto,
    };
    let mut cache = KvCache::with_residency(config, KvResidency::Mapped);
    let first = cache.allocate_blocks(8)?;
    let second = cache.allocate_blocks(8)?;
    assert_eq!(second.blocks().first(), Some(&BlockId(9)));
    let continued = cache.allocate_blocks_after(1, first.blocks().last().copied())?;
    assert_eq!(continued.blocks(), [BlockId(8)]);
    Ok(())
}
