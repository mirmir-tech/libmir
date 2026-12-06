//! Chunked Kimi Delta Attention prefill: the WY form of the delta rule over
//! 64-token chunks, from vLLM's FLA kernels exported ahead of time as SM121
//! PTX for 32 heads of 128 dimensions (`benchmarks/tools/kda/export.py` in
//! Workmir). Within a chunk the tokens' updates become one triangular solve
//! and matrix products; only chunk boundaries run serially.

use mircuda::{
    CompileOptions, Compiler, LaunchConfig, TypedKernel, cuda_kernel_file, cuda_ptx_file,
};

use super::KimiDeltaSpec;
use crate::{Error, Result};

mod launch;
mod scratch;
mod symbols;

pub use launch::KimiDeltaChunkedInputs;
pub use scratch::KimiDeltaChunkedScratch;
use symbols::{Gate, H, Initialize, KktInter, KktIntra, O, Solve, Uw};

/// Tokens of one chunk.
pub(super) const CHUNK: usize = 64;
const CAPABILITY: (i32, i32) = (12, 1);
const SUPPORTED_HEADS: usize = 32;
const SUPPORTED_HEAD_DIM: usize = 128;
const WARP_SIZE: u32 = 32;
/// Dynamic shared memory of the kernels above the default 48 KiB.
const UW_SHARED: u32 = 86_016;
const H_SHARED: u32 = 98_304;

#[derive(Clone, Debug)]
pub struct KimiDeltaChunked {
    initialize: TypedKernel<Initialize>,
    gate: TypedKernel<Gate>,
    kkt_inter: TypedKernel<KktInter>,
    kkt_intra: TypedKernel<KktIntra>,
    solve: TypedKernel<Solve>,
    uw: TypedKernel<Uw>,
    h: TypedKernel<H>,
    o: TypedKernel<O>,
    spec: KimiDeltaSpec,
}

impl KimiDeltaChunked {
    /// Whether the exported kernels serve `spec` on a device of
    /// `compute_capability`: their head count and dimensions are compiled in.
    #[must_use]
    pub const fn supports(compute_capability: (i32, i32), spec: KimiDeltaSpec) -> bool {
        compute_capability.0 == CAPABILITY.0
            && compute_capability.1 == CAPABILITY.1
            && spec.heads == SUPPORTED_HEADS
            && spec.key_dim == SUPPORTED_HEAD_DIM
            && spec.value_dim == SUPPORTED_HEAD_DIM
    }

    pub fn compile(compiler: &Compiler, spec: KimiDeltaSpec) -> Result<Self> {
        Self::validate(spec)?;
        macro_rules! load {
            ($path:literal) => {
                compiler.load_ptx(cuda_ptx_file!(CAPABILITY, $path))?.kernel()?
            };
        }
        let uw: TypedKernel<Uw> = load!("../../../../kernels/kimi_delta/chunked/sm121/uw.ptx");
        uw.set_max_dynamic_shared_memory_bytes(UW_SHARED)?;
        let h: TypedKernel<H> = load!("../../../../kernels/kimi_delta/chunked/sm121/h.ptx");
        h.set_max_dynamic_shared_memory_bytes(H_SHARED)?;
        Ok(Self {
            initialize: compiler
                .compile(
                    cuda_kernel_file!("../../../../kernels/kimi_delta/chunked/initialize.cu"),
                    &CompileOptions::default(),
                )?
                .kernel()?,
            gate: load!("../../../../kernels/kimi_delta/chunked/sm121/gate.ptx"),
            kkt_inter: load!("../../../../kernels/kimi_delta/chunked/sm121/kkt_inter.ptx"),
            kkt_intra: load!("../../../../kernels/kimi_delta/chunked/sm121/kkt_intra.ptx"),
            solve: load!("../../../../kernels/kimi_delta/chunked/sm121/solve64.ptx"),
            uw,
            h,
            o: load!("../../../../kernels/kimi_delta/chunked/sm121/o.ptx"),
            spec,
        })
    }

    #[must_use]
    pub const fn spec(&self) -> KimiDeltaSpec {
        self.spec
    }

    pub(super) fn validate(spec: KimiDeltaSpec) -> Result<()> {
        if !Self::supports(CAPABILITY, spec) {
            return Err(Error::InvalidDecoderKernel("unsupported chunked Kimi Delta geometry"));
        }
        Ok(())
    }

    fn config(grid: (usize, usize, usize), warps: u32, shared: u32) -> Result<LaunchConfig> {
        Ok(LaunchConfig {
            grid: (u32::try_from(grid.0)?, u32::try_from(grid.1)?, u32::try_from(grid.2)?),
            block: (warps * WARP_SIZE, 1, 1),
            shared_memory_bytes: shared,
        })
    }
}
