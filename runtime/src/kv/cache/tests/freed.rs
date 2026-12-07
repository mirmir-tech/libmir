use super::*;

/// Models sharing one logical `Mapped` cache each receive freed-block
/// notifications stamped with the freed generation, and re-allocating a block
/// bumps its generation so delayed frees cannot alias the new allocation.
#[test]
fn shared_mapped_cache_delivers_freed_blocks_to_every_registered_model() -> Result<()> {
    let config = CacheConfig {
        block_size: 16,
        block_count: 16,
        dtype: KvCacheDType::Auto,
    };
    let mut cache = KvCache::with_residency(config, KvResidency::Mapped);
    let first_model = model("first");
    let second_model = model("second");
    cache.register_freed_consumer(first_model.clone());
    cache.register_freed_consumer(second_model.clone());

    let block = cache.allocate()?;
    assert_eq!(cache.block_generation(block)?, 1);
    assert!(cache.release(block)?);

    let first_freed = cache.take_freed(&first_model);
    assert_eq!(first_freed, [FreedBlock { id: block, generation: 1 }]);

    // Re-allocating bumps generation and skips the allocator's own stale queue
    // while leaving the peer model's queue intact so its arena still reclaims.
    let reused = cache.allocate()?;
    assert_eq!(reused, block);
    assert_eq!(cache.block_generation(reused)?, 2);
    cache.mark_reused_by(&first_model, reused);

    let second_freed = cache.take_freed(&second_model);
    assert_eq!(second_freed, [FreedBlock { id: block, generation: 1 }]);
    assert!(cache.take_freed(&second_model).is_empty());

    cache.unregister_freed_consumer(&second_model);
    assert!(cache.release(reused)?);
    assert_eq!(cache.take_freed(&first_model), [FreedBlock { id: block, generation: 2 }]);
    Ok(())
}
