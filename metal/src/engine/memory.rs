use super::Result;

#[derive(Debug, Clone, Copy)]
pub struct MemoryStats {
    pub active: usize,
    pub cached: usize,
    pub peak: usize,
    pub limit: usize,
    pub recommended: Option<usize>,
}

pub fn configure_recommended_wired_limit() -> Result<bool> {
    Ok(mirtal::memory::configure_recommended_wired_limit()?)
}

/// Share of the working set MLX's allocator cache may keep where K/V lives in
/// sparse heaps: those heaps take memory outside MLX, and MLX's default cache
/// limit lets freed workspace grow beside them until the system compresses
/// and swaps the heaps (Qwen3-4B, 8k tokens, ten requests).
const SPARSE_CACHE_DIVISOR: usize = 16;

/// Bounds MLX's allocator cache where K/V arenas map sparse heaps.
pub fn bound_allocator_cache() -> Result<()> {
    if mirtal::memory::SparseBuffer::supported() {
        let recommended = mirtal::memory::stats()?.recommended;
        let _previous = mirtal::memory::set_cache_limit(recommended / SPARSE_CACHE_DIVISOR)?;
    }
    Ok(())
}

pub fn memory_stats() -> Result<MemoryStats> {
    let stats = mirtal::memory::stats()?;
    Ok(MemoryStats {
        active: stats.active,
        cached: stats.cached,
        peak: stats.peak,
        limit: stats.limit,
        recommended: (stats.recommended > 0).then_some(stats.recommended),
    })
}
