//! Buffers of one selected-expert shape, shared by every layer that runs it:
//! layers execute one after another on the runtime stream, so a 2,048-token
//! prefill of a 26-layer, 256-expert model needs one set, not twenty-six.

use mircuda::DeviceBuffer;

use super::tensor_core::{TensorCoreScratch, product};
use crate::{
    CudaBackend, Result,
    kernels::{SelectedDenseDispatch, SelectedDenseMoe},
};

/// The shape that sizes a [`SelectedDenseScratch`]: everything its buffers
/// and grouped GEMM plans are allocated for.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(in crate::backend) struct SelectedDenseScratchKey {
    pub(super) tokens: usize,
    pub(super) selected: usize,
    pub(super) input: usize,
    pub(super) output: usize,
    pub(super) experts: usize,
    /// Expert-major tensor-core execution and its dispatch buffers.
    pub(super) expert_major: bool,
}

#[derive(Debug)]
pub(super) struct ExpertMajorState {
    pub(super) dispatch: ExpertMajorScratch,
    pub(super) tensor_core: TensorCoreScratch,
}

#[derive(Debug)]
pub(in crate::backend) struct SelectedDenseScratch {
    pub(super) down_partial: DeviceBuffer<f32>,
    pub(super) expert_major: Option<ExpertMajorState>,
}

impl SelectedDenseScratch {
    pub(super) fn new(
        backend: &CudaBackend,
        key: SelectedDenseScratchKey,
        operation: &SelectedDenseMoe,
    ) -> Result<Self> {
        let assignments = product(key.tokens, key.selected)?;
        // Only the one-token reduction keeps FP32 partials: expert-major
        // execution sums its compact rows per token directly.
        let partial_elements = if key.tokens == 1 {
            product(assignments, key.input)?
        } else {
            1
        };
        Ok(Self {
            down_partial: backend.inner.pool.allocate(&backend.inner.stream, partial_elements)?,
            expert_major: key
                .expert_major
                .then(|| -> Result<ExpertMajorState> {
                    Ok(ExpertMajorState {
                        dispatch: ExpertMajorScratch::new(backend, key.experts, assignments)?,
                        tensor_core: TensorCoreScratch::new(backend, operation)?,
                    })
                })
                .transpose()?,
        })
    }
}

#[derive(Debug)]
pub(super) struct ExpertMajorScratch {
    counts: DeviceBuffer<u32>,
    offsets: DeviceBuffer<u32>,
    cursors: DeviceBuffer<u32>,
    assignments: DeviceBuffer<u32>,
    experts: DeviceBuffer<u32>,
    rows: DeviceBuffer<u32>,
}

impl ExpertMajorScratch {
    fn new(backend: &CudaBackend, experts: usize, assignments: usize) -> Result<Self> {
        let allocate = |elements| backend.inner.pool.allocate(&backend.inner.stream, elements);
        Ok(Self {
            counts: allocate(experts)?,
            offsets: allocate(experts)?,
            cursors: allocate(experts)?,
            assignments: allocate(assignments)?,
            experts: allocate(assignments)?,
            rows: allocate(assignments)?,
        })
    }

    pub(super) fn borrow(&mut self) -> SelectedDenseDispatch<'_> {
        SelectedDenseDispatch {
            counts: &mut self.counts,
            offsets: &mut self.offsets,
            cursors: &mut self.cursors,
            assignments: &mut self.assignments,
            experts: &mut self.experts,
            rows: &mut self.rows,
        }
    }
}
