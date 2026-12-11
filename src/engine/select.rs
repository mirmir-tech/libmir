use super::Engine;
#[cfg(any(feature = "cuda", feature = "metal"))]
use super::EngineInner;
use crate::{Result, RuntimeConfig};

#[cfg(all(feature = "cuda", not(feature = "metal")))]
pub(super) fn engine(config: &RuntimeConfig) -> Result<Engine> {
    Ok(Engine {
        inner: EngineInner::Cuda(cuda::CudaEngine::new_with_scheduler(
            cuda_config(config),
            config.kv_cache,
            config.scheduler.clone(),
        )?),
    })
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
#[allow(
    clippy::unnecessary_wraps,
    reason = "all feature combinations expose one fallible engine constructor"
)]
pub(super) fn engine(config: &RuntimeConfig) -> Result<Engine> {
    let mut metal = config.metal.clone();
    metal.kv_cache = config.kv_cache;
    metal.set_max_batch_requests(config.scheduler.max_batch_requests);
    metal.set_speculation(config.scheduler.speculation);
    Ok(Engine {
        inner: EngineInner::Metal(metal::MetalBackend::try_new(metal)?),
    })
}

#[cfg(all(feature = "cuda", feature = "metal", target_os = "macos"))]
#[allow(
    clippy::unnecessary_wraps,
    reason = "all feature combinations expose one fallible engine constructor"
)]
pub(super) fn engine(config: &RuntimeConfig) -> Result<Engine> {
    let mut metal = config.metal.clone();
    metal.kv_cache = config.kv_cache;
    metal.set_max_batch_requests(config.scheduler.max_batch_requests);
    metal.set_speculation(config.scheduler.speculation);
    Ok(Engine {
        inner: EngineInner::Metal(metal::MetalBackend::try_new(metal)?),
    })
}

#[cfg(all(feature = "cuda", feature = "metal", not(target_os = "macos")))]
pub(super) fn engine(config: &RuntimeConfig) -> Result<Engine> {
    Ok(Engine {
        inner: EngineInner::Cuda(cuda::CudaEngine::new_with_scheduler(
            cuda_config(config),
            config.kv_cache,
            config.scheduler.clone(),
        )?),
    })
}

/// The CUDA configuration with the backend-neutral output-head choice
/// applied; an 8-bit head runs as block-scaled E4M3 with BF16 activations.
#[cfg(all(feature = "cuda", not(all(feature = "metal", target_os = "macos"))))]
fn cuda_config(config: &RuntimeConfig) -> cuda::CudaConfig {
    let mut cuda = config.cuda.clone();
    if config.output_head == crate::OutputHeadPrecision::EightBit {
        cuda.planning.output_head = cuda::CudaOutputHeadPolicy::Fp8BlockVectorized;
    }
    cuda
}

#[cfg(not(any(feature = "cuda", feature = "metal")))]
pub(super) fn engine(_config: &RuntimeConfig) -> Result<Engine> {
    Err(runtime::RuntimeError::BackendUnavailable(
        "libmir was built without an accelerator feature".into(),
    )
    .into())
}
