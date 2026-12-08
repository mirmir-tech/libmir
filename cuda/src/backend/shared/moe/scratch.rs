use mircuda::{DeviceBuffer, bf16};

use super::{AffineSharedExpertMoeConfig, checked};
use crate::{CudaBackend, Result, kernels::scale_elements};

#[derive(Debug)]
pub(super) struct NvFp4InputScratch {
    pub(super) packed: DeviceBuffer<u8>,
    pub(super) scales: DeviceBuffer<u8>,
}

/// The shape that sizes [`AffineSharedMoeScratch`]. Layers run one after
/// another on the runtime stream, so every mixture-of-experts layer of one
/// shape shares one set: Kimi Linear's 26 layers held 2.9 GB per 2,112-token
/// prefill batch.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(in crate::backend) struct AffineSharedMoeScratchKey {
    tokens: usize,
    hidden_size: usize,
    routed_intermediate_size: usize,
    shared_intermediate_size: usize,
    top_k: usize,
}

impl AffineSharedMoeScratchKey {
    pub(super) const fn new(config: AffineSharedExpertMoeConfig, tokens: usize) -> Self {
        Self {
            tokens,
            hidden_size: config.hidden_size,
            routed_intermediate_size: config.routed_intermediate_size,
            shared_intermediate_size: config.shared_intermediate_size,
            top_k: config.top_k,
        }
    }
}

#[derive(Debug)]
pub(in crate::backend) struct AffineSharedMoeScratch {
    pub(super) routed_intermediate: DeviceBuffer<bf16>,
    pub(super) routed_output: DeviceBuffer<bf16>,
    pub(super) shared_gate: DeviceBuffer<bf16>,
    pub(super) shared_up: DeviceBuffer<bf16>,
    pub(super) shared_gate_up: DeviceBuffer<bf16>,
    pub(super) shared_intermediate: DeviceBuffer<bf16>,
    pub(super) shared_output: DeviceBuffer<bf16>,
    pub(super) shared_output_gate: DeviceBuffer<bf16>,
    pub(super) gated_shared_output: DeviceBuffer<bf16>,
    pub(super) nvfp4_input: Option<NvFp4InputScratch>,
}

impl AffineSharedMoeScratch {
    pub(super) fn new(backend: &CudaBackend, key: AffineSharedMoeScratchKey) -> Result<Self> {
        let tokens = key.tokens;
        let routed = checked(checked(tokens, key.top_k)?, key.routed_intermediate_size)?;
        let hidden = checked(tokens, key.hidden_size)?;
        let shared = checked(tokens, key.shared_intermediate_size)?;
        let allocate = |elements| backend.inner.pool.allocate(&backend.inner.stream, elements);
        let nvfp4_input = if key.hidden_size.is_multiple_of(64) {
            Some(NvFp4InputScratch {
                packed: backend.inner.pool.allocate(&backend.inner.stream, hidden / 2)?,
                scales: backend
                    .inner
                    .pool
                    .allocate(&backend.inner.stream, scale_elements(tokens, key.hidden_size)?)?,
            })
        } else {
            None
        };
        Ok(Self {
            routed_intermediate: allocate(routed)?,
            routed_output: allocate(hidden)?,
            shared_gate: allocate(shared)?,
            shared_up: allocate(shared)?,
            shared_gate_up: allocate(checked(shared, 2)?)?,
            shared_intermediate: allocate(shared)?,
            shared_output: allocate(hidden)?,
            shared_output_gate: allocate(tokens)?,
            gated_shared_output: allocate(hidden)?,
            nvfp4_input,
        })
    }
}
