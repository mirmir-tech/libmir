//! Gathered projections from a bank of block-scaled E4M3 experts, as FP8
//! releases of routed models store them: each expert matrix carries one F32
//! multiplier per `row_block x column_block` tile.

use mircuda::{
    CompileOptions, Compiler, DeviceBuffer, LaunchConfig, Stream, TypedKernel, bf16, cuda_export,
    cuda_kernel_file,
};

use super::geometry::{narrow, product, require};
use crate::{Error, Result};

mod quantize;
#[cfg(all(test, target_os = "linux"))]
mod tests;

pub use quantize::{FLOAT8_ACTIVATION_GROUP, Float8ExpertActivations, Float8Rows};

cuda_export!(GatheredKernel = "libmir_cuda_float8_experts_gathered_bf16"(
    input: &DeviceBuffer<bf16>, weight: &DeviceBuffer<u8>, scales: &DeviceBuffer<f32>,
    selected: &DeviceBuffer<u32>, output: &mut DeviceBuffer<bf16>, assignments: u32,
    experts: u32, rows: u32, columns: u32, selections_per_input: u32, scale_rows: u32,
    scale_columns: u32, row_block: u32, column_block: u32,
));

const WARPS: usize = 8;
const ROWS_PER_WARP: usize = 4;
/// Bytes every lane reads at once; tiles and rows must align to it.
const VECTOR: usize = 16;
/// Static shared memory that stages one F32 input row.
const MAX_STAGED_BYTES: usize = 48 * 1024;

/// Tile of one F32 scale in every expert matrix.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Float8ScaleBlock {
    pub rows: usize,
    pub columns: usize,
}

/// Geometry of one gathered projection from an expert bank.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Float8ExpertSpec {
    pub input_rows: usize,
    pub selections_per_input: usize,
    pub experts: usize,
    pub input_features: usize,
    pub output_features: usize,
    pub block: Float8ScaleBlock,
}

impl Float8ExpertSpec {
    pub fn validate(self) -> Result<Self> {
        let Self {
            input_features: columns,
            output_features: rows,
            block,
            ..
        } = self;
        if self.input_rows == 0
            || self.selections_per_input == 0
            || self.experts == 0
            || rows == 0
            || !columns.is_multiple_of(VECTOR)
            || columns == 0
            || block.rows == 0
            || block.columns == 0
            || !block.columns.is_multiple_of(VECTOR)
            || columns * size_of::<f32>() > MAX_STAGED_BYTES
        {
            return Err(Error::InvalidDecoderKernel("invalid FP8 expert bank geometry"));
        }
        let _ = self.weight_elements()?;
        let _ = self.scale_elements()?;
        let _ = self.output_elements()?;
        Ok(self)
    }

    fn assignments(self) -> Result<usize> {
        product(self.input_rows, self.selections_per_input)
    }

    fn scale_rows(self) -> usize {
        self.output_features.div_ceil(self.block.rows)
    }

    fn scale_columns(self) -> usize {
        self.input_features.div_ceil(self.block.columns)
    }

    /// E4M3 bytes of the whole bank.
    pub fn weight_elements(self) -> Result<usize> {
        product(self.experts, product(self.output_features, self.input_features)?)
    }

    /// F32 scales of the whole bank.
    pub fn scale_elements(self) -> Result<usize> {
        product(self.experts, product(self.scale_rows(), self.scale_columns())?)
    }

    pub fn output_elements(self) -> Result<usize> {
        product(self.assignments()?, self.output_features)
    }
}

/// Device operands of one gathered launch.
pub struct Float8ExpertOperands<'a> {
    /// `[input_rows, input_features]` BF16 rows.
    pub input: &'a DeviceBuffer<bf16>,
    /// `[experts, output, input]` E4M3 bytes.
    pub weight: &'a DeviceBuffer<u8>,
    /// `[experts, scale_rows, scale_columns]` F32 multipliers.
    pub scales: &'a DeviceBuffer<f32>,
    /// Expert of every assignment; out-of-range entries yield zero rows.
    pub selected: &'a DeviceBuffer<u32>,
    /// `[assignments, output]` BF16 rows.
    pub output: &'a mut DeviceBuffer<bf16>,
}

#[derive(Clone, Debug)]
pub struct Float8GatheredExperts {
    kernel: TypedKernel<GatheredKernel>,
    spec: Float8ExpertSpec,
}

impl Float8GatheredExperts {
    pub fn compile(compiler: &Compiler, spec: Float8ExpertSpec) -> Result<Self> {
        let module = compiler.compile(
            cuda_kernel_file!("../../../kernels/float8_experts_bf16.cu"),
            &CompileOptions {
                fast_math: false,
                ..CompileOptions::default()
            },
        )?;
        Ok(Self {
            kernel: module.kernel()?,
            spec: spec.validate()?,
        })
    }

    #[must_use]
    pub const fn spec(&self) -> Float8ExpertSpec {
        self.spec
    }

    /// Enqueues the projection without allocation or host synchronization.
    pub fn execute(&self, stream: &Stream, operands: &mut Float8ExpertOperands<'_>) -> Result<()> {
        let spec = self.spec;
        let assignments = spec.assignments()?;
        require(
            "FP8 expert input",
            product(spec.input_rows, spec.input_features)?,
            operands.input.len(),
        )?;
        require("FP8 expert weight", spec.weight_elements()?, operands.weight.len())?;
        require("FP8 expert scales", spec.scale_elements()?, operands.scales.len())?;
        require("FP8 expert selection", assignments, operands.selected.len())?;
        require("FP8 expert output", spec.output_elements()?, operands.output.len())?;
        let rows_per_block = WARPS * ROWS_PER_WARP;
        Ok(self.kernel.launch(
            stream,
            LaunchConfig {
                grid: (
                    narrow(spec.output_features.div_ceil(rows_per_block))?,
                    narrow(assignments)?,
                    1,
                ),
                block: (narrow(WARPS * 32)?, 1, 1),
                shared_memory_bytes: narrow(spec.input_features * size_of::<f32>())?,
            },
            (
                operands.input,
                operands.weight,
                operands.scales,
                operands.selected,
                &mut *operands.output,
                narrow(assignments)?,
                narrow(spec.experts)?,
                narrow(spec.output_features)?,
                narrow(spec.input_features)?,
                narrow(spec.selections_per_input)?,
                narrow(spec.scale_rows())?,
                narrow(spec.scale_columns())?,
                narrow(spec.block.rows)?,
                narrow(spec.block.columns)?,
            ),
        )?)
    }
}
