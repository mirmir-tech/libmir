use mircuda::{DeviceBuffer, bf16};

use super::{KimiDeltaLayerConfig, execution::QKV_PROJECTIONS};
use crate::{
    CudaBackend, Error, Result,
    kernels::{KimiDeltaChunkedScratch, KimiDeltaSpec},
};

/// Shape of one Kimi Delta Attention scratch set; layers with equal shapes
/// share it.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(in crate::backend) struct KimiDeltaScratchKey {
    tokens: usize,
    width: usize,
    heads: usize,
    rank: usize,
    /// Whether the projections write `[q | k | v]` rows directly; separate
    /// projections need their own outputs.
    stacked: bool,
    /// The geometry of the chunked prefill's intermediates, where it runs.
    chunked: Option<KimiDeltaSpec>,
}

impl KimiDeltaScratchKey {
    pub(super) fn new(
        config: KimiDeltaLayerConfig,
        tokens: usize,
        stacked: bool,
        chunked: bool,
    ) -> Result<Self> {
        Ok(Self {
            tokens,
            width: config.width()?,
            heads: config.heads,
            rank: config.gate_rank,
            stacked,
            chunked: chunked.then(|| config.kernels()),
        })
    }
}

#[derive(Debug)]
pub(in crate::backend) struct KimiDeltaScratch {
    /// The separate projections' query, key and value outputs.
    pub(super) separate: Option<[DeviceBuffer<bf16>; 3]>,
    /// `[tokens, q | k | v]`, the convolution's input.
    pub(super) mixed: DeviceBuffer<bf16>,
    /// `[tokens, q | k | v]` after the convolution, where it is not split
    /// and normalized in one kernel.
    pub(super) convolved: DeviceBuffer<bf16>,
    pub(super) query: DeviceBuffer<bf16>,
    pub(super) key: DeviceBuffer<bf16>,
    pub(super) value: DeviceBuffer<bf16>,
    /// The low-rank decay and gate projections' inner rows.
    pub(super) rank: DeviceBuffer<bf16>,
    pub(super) decay_projection: DeviceBuffer<bf16>,
    pub(super) beta: DeviceBuffer<bf16>,
    pub(super) gate: DeviceBuffer<bf16>,
    pub(super) decay: DeviceBuffer<f32>,
    pub(super) update: DeviceBuffer<f32>,
    pub(super) recurrent: DeviceBuffer<bf16>,
    pub(super) gated: DeviceBuffer<bf16>,
    pub(super) chunked: Option<KimiDeltaChunkedScratch>,
}

impl KimiDeltaScratch {
    pub(super) fn new(backend: &CudaBackend, key: KimiDeltaScratchKey) -> Result<Self> {
        let size = |width: usize| {
            key.tokens
                .checked_mul(width)
                .ok_or(Error::InvalidDecoderKernel("Kimi Delta scratch overflow"))
        };
        let (stream, pool) = (&backend.inner.stream, &backend.inner.pool);
        let bf16 =
            |width| -> Result<DeviceBuffer<bf16>> { Ok(pool.allocate(stream, size(width)?)?) };
        let f32 = |width| -> Result<DeviceBuffer<f32>> { Ok(pool.allocate(stream, size(width)?)?) };
        // Rows past a ragged batch's tokens reach the output projection.
        let zeroed = |width| -> Result<DeviceBuffer<bf16>> {
            Ok(pool.allocate_zeroed(stream, size(width)?)?)
        };
        let width = key.width;
        let qkv_width = width
            .checked_mul(QKV_PROJECTIONS)
            .ok_or(Error::InvalidDecoderKernel("Kimi Delta scratch overflow"))?;
        Ok(Self {
            separate: if key.stacked {
                None
            } else {
                Some([bf16(width)?, bf16(width)?, bf16(width)?])
            },
            mixed: bf16(qkv_width)?,
            convolved: zeroed(qkv_width)?,
            query: bf16(width)?,
            key: bf16(width)?,
            value: bf16(width)?,
            rank: bf16(key.rank)?,
            decay_projection: bf16(width)?,
            beta: bf16(key.heads)?,
            gate: bf16(width)?,
            decay: f32(width)?,
            update: f32(key.heads)?,
            recurrent: zeroed(width)?,
            gated: bf16(width)?,
            chunked: key
                .chunked
                .map(|spec| {
                    KimiDeltaChunkedScratch::new(
                        &backend.inner.context,
                        pool,
                        stream,
                        spec,
                        key.tokens,
                    )
                })
                .transpose()?,
        })
    }
}
