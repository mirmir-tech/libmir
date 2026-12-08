use std::f32::consts::LOG2_E;

use mircuda::{DeviceBuffer, Stream, bf16};

use super::{CHUNK, H_SHARED, KimiDeltaChunked, KimiDeltaChunkedScratch, UW_SHARED};
use crate::{
    Error, Result,
    kernels::geometry::{narrow, product, require},
};

const NO_SCRATCH: u64 = 0;
/// `exp` of the natural-log decay as the kernels' `exp2`.
const RCP_LN2: f32 = LOG2_E;
/// Queries arrive scaled.
const SCALE: f32 = 1.0;
/// `softplus(x) = log(1 + exp(x))`, linear above the threshold.
const SOFTPLUS_BETA: f32 = 1.0;
const SOFTPLUS_THRESHOLD: f32 = 20.0;
const GATE_LOWER_BOUND: f32 = 0.0;
/// Key channels of one gate program.
const GATE_CHANNELS: usize = 32;
/// Value columns of one state program and of one output program.
const H_COLUMNS: usize = 64;
const O_COLUMNS: usize = 128;
/// Square sub-blocks of a chunk in the key-key products.
const SUB_BLOCK_SIZE: usize = 16;
const SUB_BLOCKS: usize = CHUNK / SUB_BLOCK_SIZE;
const INITIALIZE_THREADS: usize = 256;
const WARPS_2: u32 = 2;
const WARPS_4: u32 = 4;
const WARPS_8: u32 = 8;
const GATE_SHARED: u32 = 24_576;
const O_SHARED: u32 = 24_576;
const KKT_INTER_SHARED: u32 = 33_280;
const KKT_INTRA_SHARED: u32 = 64;
const SOLVE_SHARED: u32 = 10_240;

/// One sequence's per-token inputs, `[tokens, heads, dim]`, and the layer's
/// decay constants.
#[derive(Clone, Copy, Debug)]
pub struct KimiDeltaChunkedInputs<'a> {
    /// Normalized queries scaled by `key_dim^-1/2`, and normalized keys.
    pub query: &'a DeviceBuffer<bf16>,
    pub key: &'a DeviceBuffer<bf16>,
    pub value: &'a DeviceBuffer<bf16>,
    /// `f_b(f_a(x))` before `dt_bias`, `[tokens, heads · key_dim]`.
    pub decay_projection: &'a DeviceBuffer<bf16>,
    /// `β` of every head, `[tokens, heads]`.
    pub update: &'a DeviceBuffer<f32>,
    pub a_log: &'a DeviceBuffer<f32>,
    pub dt_bias: &'a DeviceBuffer<f32>,
}

impl KimiDeltaChunked {
    /// Advances one sequence's state `[heads, value_dim, key_dim]` by
    /// `tokens` tokens, writing every token's output.
    pub fn execute(
        &self,
        stream: &Stream,
        inputs: KimiDeltaChunkedInputs<'_>,
        state: &mut DeviceBuffer<f32>,
        output: &mut DeviceBuffer<bf16>,
        scratch: &mut KimiDeltaChunkedScratch,
        tokens: usize,
    ) -> Result<()> {
        self.validate_buffers(inputs, state, output, scratch, tokens)?;
        let (chunks, heads) = (tokens.div_ceil(CHUNK), self.spec.heads);
        self.matrices(stream, inputs, scratch, tokens)?;
        let lengths = scratch.lengths(tokens)?;
        let indices = &scratch.chunk_indices;
        let count = narrow(tokens)?;
        self.uw.launch(
            stream,
            Self::config((chunks, heads, 1), WARPS_4, UW_SHARED)?,
            (
                inputs.key,
                &mut scratch.decayed_key,
                inputs.value,
                inputs.update,
                &mut scratch.w,
                &mut scratch.u,
                &scratch.inverse,
                &scratch.cumulative,
                &lengths,
                indices,
                count,
                NO_SCRATCH,
                NO_SCRATCH,
            ),
        )?;
        let initial_state = state.clone();
        self.h.launch(
            stream,
            Self::config((self.spec.value_dim / H_COLUMNS, heads, 1), WARPS_4, H_SHARED)?,
            (
                &scratch.decayed_key,
                &scratch.u,
                &scratch.w,
                &mut scratch.value,
                &scratch.cumulative,
                &mut scratch.chunks,
                &initial_state,
                state,
                &lengths,
                &scratch.chunk_offsets,
                count,
                NO_SCRATCH,
                NO_SCRATCH,
            ),
        )?;
        Ok(self.o.launch(
            stream,
            Self::config((self.spec.value_dim / O_COLUMNS, chunks, heads), WARPS_4, O_SHARED)?,
            (
                inputs.query,
                &scratch.value,
                &scratch.cumulative,
                &scratch.chunks,
                output,
                &scratch.query_key,
                &lengths,
                indices,
                SCALE,
                count,
                NO_SCRATCH,
                NO_SCRATCH,
            ),
        )?)
    }

    /// The chunk-local cumulative decay, the key-key and query-key products
    /// under it, and the key-key inverse.
    fn matrices(
        &self,
        stream: &Stream,
        inputs: KimiDeltaChunkedInputs<'_>,
        scratch: &mut KimiDeltaChunkedScratch,
        tokens: usize,
    ) -> Result<()> {
        let (chunks, heads) = (tokens.div_ceil(CHUNK), self.spec.heads);
        let lengths = scratch.lengths(tokens)?;
        let indices = &scratch.chunk_indices;
        let count = narrow(tokens)?;
        let entries = product(product(tokens, heads)?, CHUNK)?;
        self.initialize.launch(
            stream,
            Self::config((entries.div_ceil(INITIALIZE_THREADS), 1, 1), WARPS_8, 0)?,
            (
                &mut scratch.key_key,
                &mut scratch.query_key,
                &mut scratch.inverse,
                narrow(entries)?,
            ),
        )?;
        self.gate.launch(
            stream,
            Self::config((self.spec.key_dim / GATE_CHANNELS, chunks, heads), WARPS_4, GATE_SHARED)?,
            (
                inputs.decay_projection,
                inputs.a_log,
                &mut scratch.cumulative,
                inputs.dt_bias,
                &lengths,
                indices,
                RCP_LN2,
                GATE_LOWER_BOUND,
                SOFTPLUS_BETA,
                SOFTPLUS_THRESHOLD,
                count,
                NO_SCRATCH,
                NO_SCRATCH,
            ),
        )?;
        // The blocks below the diagonal, then the diagonal ones.
        macro_rules! products {
            ($kernel:expr, $grid:expr, $warps:expr, $shared:expr) => {
                $kernel.launch(
                    stream,
                    Self::config($grid, $warps, $shared)?,
                    (
                        inputs.query,
                        inputs.key,
                        &scratch.cumulative,
                        inputs.update,
                        &mut scratch.key_key,
                        &mut scratch.query_key,
                        SCALE,
                        &lengths,
                        indices,
                        count,
                        NO_SCRATCH,
                        NO_SCRATCH,
                    ),
                )?
            };
        }
        products!(
            self.kkt_inter,
            (chunks, SUB_BLOCKS * SUB_BLOCKS, heads),
            WARPS_2,
            KKT_INTER_SHARED
        );
        products!(self.kkt_intra, (chunks, SUB_BLOCKS, heads), WARPS_8, KKT_INTRA_SHARED);
        self.solve.launch(
            stream,
            Self::config((chunks, heads, 1), WARPS_2, SOLVE_SHARED)?,
            (
                &scratch.key_key,
                &mut scratch.inverse,
                &lengths,
                indices,
                count,
                NO_SCRATCH,
                NO_SCRATCH,
            ),
        )?;
        Ok(())
    }

    fn validate_buffers(
        &self,
        inputs: KimiDeltaChunkedInputs<'_>,
        state: &DeviceBuffer<f32>,
        output: &DeviceBuffer<bf16>,
        scratch: &KimiDeltaChunkedScratch,
        tokens: usize,
    ) -> Result<()> {
        if tokens == 0 || tokens > scratch.capacity {
            return Err(Error::InvalidDecoderKernel("chunked Kimi Delta tokens out of range"));
        }
        let spec = self.spec;
        let keys = product(tokens, spec.channels()?)?;
        let values = product(product(tokens, spec.heads)?, spec.value_dim)?;
        require("chunked Kimi Delta query", keys, inputs.query.len())?;
        require("chunked Kimi Delta key", keys, inputs.key.len())?;
        require("chunked Kimi Delta value", values, inputs.value.len())?;
        require("chunked Kimi Delta decay projection", keys, inputs.decay_projection.len())?;
        require("chunked Kimi Delta update", product(tokens, spec.heads)?, inputs.update.len())?;
        require("chunked Kimi Delta A log", spec.heads, inputs.a_log.len())?;
        require("chunked Kimi Delta time bias", spec.channels()?, inputs.dt_bias.len())?;
        require("chunked Kimi Delta state", spec.state_elements()?, state.len())?;
        require("chunked Kimi Delta output", values, output.len())
    }
}
