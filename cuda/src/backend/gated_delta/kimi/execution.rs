use mircuda::{DeviceBuffer, bf16};

use super::{
    KimiDeltaLayerConfig, KimiDeltaLayerWeights,
    project::GateComputation,
    scratch::{KimiDeltaScratch, KimiDeltaScratchKey},
    weights::KimiDeltaProjections,
};
use crate::{
    CudaBackend, DenseRole, Error, Result,
    backend::{
        gated_delta::{CudaGatedDeltaBatchState, CudaGatedDeltaState},
        linear::{CheckpointProjection, CheckpointProjectionWeight},
        scratch_pool::SharedScratch,
    },
    kernels::{GatedDeltaTransformSpec, GatedDeltaTransforms, KimiDeltaChunked, KimiDeltaKernels},
};

/// Tokens from which a row runs the chunked prefill instead of the serial
/// recurrence.
pub(super) const CHUNKED_MIN_TOKENS: usize = 64;
/// Head width whose convolution fuses split + L2 normalization.
pub(super) const FUSED_CONV_HEAD_DIM: usize = 128;
/// Query, key, and value projections stacked into one `[q | k | v]` row.
pub(super) const QKV_PROJECTIONS: usize = 3;

/// The query, key and value projections of one execution.
#[derive(Debug)]
pub(super) enum Projections {
    /// One GEMM writing `[q | k | v]` rows.
    Stacked(Box<CheckpointProjection>),
    Separate(Box<[CheckpointProjection; 3]>),
}

#[derive(Debug)]
pub struct CudaKimiDeltaExecution {
    pub(super) backend: CudaBackend,
    pub(super) config: KimiDeltaLayerConfig,
    pub(super) tokens: usize,
    pub(super) projections: Projections,
    pub(super) decay_down: CheckpointProjection,
    pub(super) decay_up: CheckpointProjection,
    pub(super) beta: CheckpointProjection,
    pub(super) gate_down: CheckpointProjection,
    pub(super) gate_up: CheckpointProjection,
    pub(super) output: CheckpointProjection,
    pub(super) kernels: KimiDeltaKernels,
    /// The chunked prefill, for executions of at least [`CHUNKED_MIN_TOKENS`].
    pub(super) chunked: Option<KimiDeltaChunked>,
    /// Splits and normalizes convolved rows where the convolution does not.
    pub(super) transforms: GatedDeltaTransforms,
    pub(super) weights: KimiDeltaLayerWeights,
    pub(super) scratch: SharedScratch<KimiDeltaScratch>,
    pub(super) batch_state: Option<SharedScratch<CudaGatedDeltaBatchState>>,
    /// Rows the shared packed states are allocated for on first use.
    pub(super) batch_capacity: usize,
}

impl CudaKimiDeltaExecution {
    pub(super) fn new(
        backend: &CudaBackend,
        config: KimiDeltaLayerConfig,
        weights: &KimiDeltaLayerWeights,
        tokens: usize,
    ) -> Result<Self> {
        let projection = |input, output, weight: &CheckpointProjectionWeight| {
            CheckpointProjection::new(
                backend,
                tokens,
                input,
                output,
                DenseRole::AttentionQkv,
                weight,
            )
        };
        let (hidden, width, rank) = (config.hidden_size, config.width()?, config.gate_rank);
        let projections = match &weights.projections {
            KimiDeltaProjections::Stacked(weight) => {
                let stacked_width = width
                    .checked_mul(QKV_PROJECTIONS)
                    .ok_or(Error::InvalidDecoderKernel("Kimi Delta projection width overflow"))?;
                Projections::Stacked(Box::new(projection(hidden, stacked_width, weight)?))
            },
            KimiDeltaProjections::Separate(separate) => {
                let [query, key, value] = &**separate;
                Projections::Separate(Box::new([
                    projection(hidden, width, query)?,
                    projection(hidden, width, key)?,
                    projection(hidden, width, value)?,
                ]))
            },
        };
        let stacked = matches!(projections, Projections::Stacked(_));
        let chunked = (tokens >= CHUNKED_MIN_TOKENS
            && KimiDeltaChunked::supports(
                backend.inner.device.compute_capability,
                config.kernels(),
            ))
        .then(|| KimiDeltaChunked::compile(&backend.inner.compiler, config.kernels()))
        .transpose()?;
        let key = KimiDeltaScratchKey::new(config, tokens, stacked, chunked.is_some())?;
        Ok(Self {
            backend: backend.clone(),
            config,
            tokens,
            projections,
            decay_down: projection(hidden, rank, &weights.decay_down)?,
            decay_up: projection(rank, width, &weights.decay_up)?,
            beta: projection(hidden, config.heads, &weights.beta)?,
            gate_down: projection(hidden, rank, &weights.gate_down)?,
            gate_up: projection(rank, width, &weights.gate_up)?,
            output: CheckpointProjection::new(
                backend,
                tokens,
                width,
                hidden,
                DenseRole::AttentionOutput,
                &weights.output,
            )?,
            kernels: KimiDeltaKernels::compile(&backend.inner.compiler, config.kernels())?,
            chunked,
            transforms: GatedDeltaTransforms::compile(
                &backend.inner.compiler,
                GatedDeltaTransformSpec {
                    tokens,
                    key_heads: config.heads,
                    value_heads: config.heads,
                    key_dim: config.head_dim,
                    value_dim: config.head_dim,
                    epsilon: config.rms_norm_epsilon,
                    norm_weight_shift: 0.0,
                },
            )?,
            weights: weights.clone(),
            scratch: backend
                .inner
                .kimi_delta_scratch
                .acquire(key, || KimiDeltaScratch::new(backend, key))?,
            batch_state: None,
            batch_capacity: 1,
        })
    }

    /// Rows the packed batch states should hold when first allocated.
    pub(crate) fn set_batch_capacity(&mut self, rows: usize) {
        self.batch_capacity = rows.max(1);
    }

    // The scratch guard is used by the last statement; the lint cannot see it.
    #[allow(clippy::significant_drop_tightening)]
    pub fn execute(
        &mut self,
        input: &DeviceBuffer<bf16>,
        state: &mut CudaGatedDeltaState,
        output: &mut DeviceBuffer<bf16>,
    ) -> Result<()> {
        if state.armed_checkpoint().is_some() {
            // The ragged path splits the row at the checkpoint position.
            return self.execute_ragged(input, &mut [state], &[self.tokens], output);
        }
        self.validate(input, state, output)?;
        let shared = self.scratch.clone_handle();
        let mut guard = shared.lock()?;
        let scratch = &mut *guard;
        let gates = if self.chunked.is_some() && self.tokens >= CHUNKED_MIN_TOKENS {
            GateComputation::UpdateOnly
        } else {
            GateComputation::DecayAndUpdate
        };
        self.project(scratch, input, gates)?;
        self.convolve(scratch, state, 0, self.tokens)?;
        if self.config.head_dim != FUSED_CONV_HEAD_DIM {
            self.split_normalize(scratch)?;
        }
        self.recur(scratch, state, 0, self.tokens, gates)?;
        self.finish(scratch, output)
    }

    pub(super) fn validate(
        &self,
        input: &DeviceBuffer<bf16>,
        state: &CudaGatedDeltaState,
        output: &DeviceBuffer<bf16>,
    ) -> Result<()> {
        if state.config() != self.config.state() {
            return Err(Error::InvalidDecoderKernel("Kimi Delta state config mismatch"));
        }
        let elements = self
            .tokens
            .checked_mul(self.config.hidden_size)
            .ok_or(Error::InvalidDecoderKernel("Kimi Delta input overflow"))?;
        for (name, actual) in [("input", input.len()), ("output", output.len())] {
            if actual != elements {
                return Err(Error::InvalidTensorSize {
                    name: format!("Kimi Delta {name}"),
                    expected: elements,
                    actual,
                });
            }
        }
        Ok(())
    }
}
