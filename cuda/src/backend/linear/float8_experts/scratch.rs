//! Buffers of one FP8 expert shape, shared by every layer that runs it:
//! layers execute one after another on the runtime stream.

use mircuda::{DeviceBuffer, DeviceElement, VariableGroupedFp8Plan, VariableGroupedFp8Spec, bf16};

use crate::{
    CudaBackend, Error, Result,
    kernels::{FLOAT8_ACTIVATION_GROUP, Float8Rows, SelectedDenseDispatch},
};

/// Everything a [`Float8ExpertScratch`] is sized for.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(in crate::backend) struct Float8ExpertScratchKey {
    pub(super) tokens: usize,
    pub(super) selected: usize,
    pub(super) hidden: usize,
    pub(super) intermediate: usize,
    pub(super) experts: usize,
    /// Expert-major grouped products instead of per-assignment gathers.
    pub(super) grouped: bool,
}

impl Float8ExpertScratchKey {
    pub(super) fn routes(self) -> Result<usize> {
        product(self.tokens, self.selected)
    }
}

#[derive(Debug)]
pub(in crate::backend) struct Float8ExpertScratch {
    /// `[routes, 2 x intermediate]` gate and up outputs.
    pub(super) fused: DeviceBuffer<bf16>,
    /// `[routes, hidden]` down outputs, per assignment or compact.
    pub(super) projected: DeviceBuffer<bf16>,
    pub(super) mode: ScratchMode,
}

#[derive(Debug)]
pub(super) enum ScratchMode {
    /// `[routes, intermediate]` activated rows of the gathered down product.
    Gathered {
        activated: DeviceBuffer<bf16>,
    },
    Grouped(Box<GroupedScratch>),
}

#[derive(Debug)]
pub(super) struct GroupedScratch {
    counts: DeviceBuffer<u32>,
    offsets: DeviceBuffer<u32>,
    cursors: DeviceBuffer<u32>,
    assignments: DeviceBuffer<u32>,
    experts: DeviceBuffer<u32>,
    rows: DeviceBuffer<u32>,
    hidden: (DeviceBuffer<u8>, DeviceBuffer<f32>),
    intermediate: (DeviceBuffer<u8>, DeviceBuffer<f32>),
    pub(super) gate_up: VariableGroupedFp8Plan,
    pub(super) down: VariableGroupedFp8Plan,
}

impl Float8ExpertScratch {
    pub(super) fn new(backend: &CudaBackend, key: Float8ExpertScratchKey) -> Result<Self> {
        let routes = key.routes()?;
        let allocate = |features| allocate::<bf16>(backend, product(routes, features)?);
        let mode = if key.grouped {
            ScratchMode::Grouped(Box::new(GroupedScratch::new(backend, key)?))
        } else {
            ScratchMode::Gathered { activated: allocate(key.intermediate)? }
        };
        Ok(Self {
            fused: allocate(product(key.intermediate, 2)?)?,
            projected: allocate(key.hidden)?,
            mode,
        })
    }
}

impl GroupedScratch {
    fn new(backend: &CudaBackend, key: Float8ExpertScratchKey) -> Result<Self> {
        let routes = key.routes()?;
        let quantized = |features: usize| -> Result<(DeviceBuffer<u8>, DeviceBuffer<f32>)> {
            Ok((
                allocate(backend, product(routes, features)?)?,
                allocate(backend, product(routes, features / FLOAT8_ACTIVATION_GROUP)?)?,
            ))
        };
        let plan = |n, k| -> Result<VariableGroupedFp8Plan> {
            let spec = VariableGroupedFp8Spec::new(key.experts, key.tokens, n, k, routes)?;
            Ok(VariableGroupedFp8Plan::new(
                &backend.inner.context,
                &backend.inner.stream,
                spec,
            )?)
        };
        Ok(Self {
            counts: allocate(backend, key.experts)?,
            offsets: allocate(backend, key.experts)?,
            cursors: allocate(backend, key.experts)?,
            assignments: allocate(backend, routes)?,
            experts: allocate(backend, routes)?,
            rows: allocate(backend, routes)?,
            hidden: quantized(key.hidden)?,
            intermediate: quantized(key.intermediate)?,
            gate_up: plan(product(key.intermediate, 2)?, key.hidden)?,
            down: plan(key.hidden, key.intermediate)?,
        })
    }

    /// The dispatch buffers, the plans, and quantized hidden and
    /// intermediate rows, borrowed apart.
    pub(super) fn split(
        &mut self,
    ) -> (
        SelectedDenseDispatch<'_>,
        (&mut VariableGroupedFp8Plan, &mut VariableGroupedFp8Plan),
        Float8Rows<'_>,
        Float8Rows<'_>,
    ) {
        (
            SelectedDenseDispatch {
                counts: &mut self.counts,
                offsets: &mut self.offsets,
                cursors: &mut self.cursors,
                assignments: &mut self.assignments,
                experts: &mut self.experts,
                rows: &mut self.rows,
            },
            (&mut self.gate_up, &mut self.down),
            Float8Rows {
                values: &mut self.hidden.0,
                scales: &mut self.hidden.1,
            },
            Float8Rows {
                values: &mut self.intermediate.0,
                scales: &mut self.intermediate.1,
            },
        )
    }
}

fn allocate<T: DeviceElement>(backend: &CudaBackend, elements: usize) -> Result<DeviceBuffer<T>> {
    Ok(backend.inner.pool.allocate(&backend.inner.stream, elements)?)
}

fn product(left: usize, right: usize) -> Result<usize> {
    left.checked_mul(right)
        .ok_or(Error::InvalidDecoderKernel("FP8 expert scratch size overflow"))
}
