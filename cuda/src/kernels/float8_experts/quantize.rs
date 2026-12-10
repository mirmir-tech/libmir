//! Activations around block-scaled E4M3 expert products: compact rows
//! quantized per 128 columns for the grouped product, and the gated
//! activation of `[gate | up]` rows, quantized or in BF16.

use mircuda::{
    CompileOptions, Compiler, DeviceBuffer, LaunchConfig, Stream, TypedKernel, bf16, cuda_export,
    cuda_kernel_file,
};

use super::super::{
    GatedActivation,
    geometry::{narrow, product, require},
};
use crate::{Error, Result};

cuda_export!(CompactKernel = "libmir_cuda_float8_experts_quantize_compact"(
    input: &DeviceBuffer<bf16>, assignments: &DeviceBuffer<u32>,
    output: &mut DeviceBuffer<u8>, scales: &mut DeviceBuffer<f32>, features: u32,
    tokens: u32, selected_count: u32, routes: u32,
));
cuda_export!(ActivateQuantizeKernel = "libmir_cuda_float8_experts_activate_quantize"(
    fused: &DeviceBuffer<bf16>, output: &mut DeviceBuffer<u8>,
    scales: &mut DeviceBuffer<f32>, features: u32, routes: u32, activation: u32,
));
cuda_export!(RowsKernel = "libmir_cuda_float8_quantize_rows"(
    input: &DeviceBuffer<bf16>, output: &mut DeviceBuffer<u8>,
    scales: &mut DeviceBuffer<f32>, features: u32, rows: u32,
));
cuda_export!(ScalesKernel = "libmir_cuda_float8_scales_bf16_to_f32"(
    input: &DeviceBuffer<bf16>, output: &mut DeviceBuffer<f32>, count: u32,
));
cuda_export!(ActivateKernel = "libmir_cuda_float8_experts_activate_bf16"(
    fused: &DeviceBuffer<bf16>, output: &mut DeviceBuffer<bf16>, features: u32,
    routes: u32, activation: u32,
));

/// Columns sharing one activation scale.
pub const FLOAT8_ACTIVATION_GROUP: usize = 128;
const THREADS: usize = 256;

/// E4M3 rows with one F32 multiplier per [`FLOAT8_ACTIVATION_GROUP`]
/// columns: `[rows, features]` and `[rows, features / 128]`.
pub struct Float8Rows<'a> {
    pub values: &'a mut DeviceBuffer<u8>,
    pub scales: &'a mut DeviceBuffer<f32>,
}

#[derive(Clone, Debug)]
pub struct Float8ExpertActivations {
    compact: TypedKernel<CompactKernel>,
    activate_quantize: TypedKernel<ActivateQuantizeKernel>,
    activate: TypedKernel<ActivateKernel>,
    rows: TypedKernel<RowsKernel>,
    scales: TypedKernel<ScalesKernel>,
}

impl Float8ExpertActivations {
    pub fn compile(compiler: &Compiler) -> Result<Self> {
        let module = compiler.compile(
            cuda_kernel_file!("../../../kernels/float8_experts_quantize.cu"),
            &CompileOptions {
                fast_math: false,
                ..CompileOptions::default()
            },
        )?;
        Ok(Self {
            compact: module.kernel()?,
            activate_quantize: module.kernel()?,
            activate: module.kernel()?,
            rows: module.kernel()?,
            scales: module.kernel()?,
        })
    }

    /// Quantizes the token of every compact row (`assignments[row] /
    /// selected_count`); rows without a token become zeros.
    #[allow(clippy::too_many_arguments)]
    pub fn quantize_compact(
        &self,
        stream: &Stream,
        input: &DeviceBuffer<bf16>,
        assignments: &DeviceBuffer<u32>,
        output: &mut Float8Rows<'_>,
        (tokens, selected_count, features): (usize, usize, usize),
    ) -> Result<()> {
        let routes = product(tokens, selected_count)?;
        require("FP8 compact input", product(tokens, features)?, input.len())?;
        require("FP8 compact assignments", routes, assignments.len())?;
        rows(output, routes, features)?;
        Ok(self.compact.launch(
            stream,
            grouped(routes, features)?,
            (
                input,
                assignments,
                &mut *output.values,
                &mut *output.scales,
                narrow(features)?,
                narrow(tokens)?,
                narrow(selected_count)?,
                narrow(routes)?,
            ),
        )?)
    }

    /// Quantizes `[rows, features]` in order.
    pub fn quantize_rows(
        &self,
        stream: &Stream,
        input: &DeviceBuffer<bf16>,
        output: &mut Float8Rows<'_>,
        (rows, features): (usize, usize),
    ) -> Result<()> {
        require("FP8 row input", product(rows, features)?, input.len())?;
        self::rows(output, rows, features)?;
        Ok(self.rows.launch(
            stream,
            grouped(rows, features)?,
            (
                input,
                &mut *output.values,
                &mut *output.scales,
                narrow(features)?,
                narrow(rows)?,
            ),
        )?)
    }

    /// Widens `count` BF16 scales to F32.
    pub fn widen_scales(
        &self,
        stream: &Stream,
        input: &DeviceBuffer<bf16>,
        output: &mut DeviceBuffer<f32>,
        count: usize,
    ) -> Result<()> {
        require("FP8 BF16 scales", count, input.len())?;
        require("FP8 F32 scales", count, output.len())?;
        Ok(self.scales.launch(
            stream,
            LaunchConfig {
                grid: (narrow(count.div_ceil(THREADS))?, 1, 1),
                block: (narrow(THREADS)?, 1, 1),
                shared_memory_bytes: 0,
            },
            (input, output, narrow(count)?),
        )?)
    }

    /// Gated activation of `[routes, 2 * features]` rows, quantized.
    pub fn activate_quantized(
        &self,
        stream: &Stream,
        fused: &DeviceBuffer<bf16>,
        output: &mut Float8Rows<'_>,
        (routes, features): (usize, usize),
        activation: GatedActivation,
    ) -> Result<()> {
        require("FP8 fused gate and up", product(routes, features * 2)?, fused.len())?;
        rows(output, routes, features)?;
        Ok(self.activate_quantize.launch(
            stream,
            grouped(routes, features)?,
            (
                fused,
                &mut *output.values,
                &mut *output.scales,
                narrow(features)?,
                narrow(routes)?,
                activation.code(),
            ),
        )?)
    }

    /// Gated activation of `[routes, 2 * features]` rows in BF16.
    pub fn activate(
        &self,
        stream: &Stream,
        fused: &DeviceBuffer<bf16>,
        output: &mut DeviceBuffer<bf16>,
        (routes, features): (usize, usize),
        activation: GatedActivation,
    ) -> Result<()> {
        let elements = product(routes, features)?;
        require("FP8 fused gate and up", product(elements, 2)?, fused.len())?;
        require("FP8 activated rows", elements, output.len())?;
        Ok(self.activate.launch(
            stream,
            LaunchConfig {
                grid: (narrow(elements.div_ceil(THREADS))?, 1, 1),
                block: (narrow(THREADS)?, 1, 1),
                shared_memory_bytes: 0,
            },
            (fused, output, narrow(features)?, narrow(routes)?, activation.code()),
        )?)
    }
}

fn rows(output: &Float8Rows<'_>, routes: usize, features: usize) -> Result<()> {
    if features == 0 || !features.is_multiple_of(FLOAT8_ACTIVATION_GROUP) {
        return Err(Error::InvalidDecoderKernel("FP8 activations need whole 128-column groups"));
    }
    require("FP8 quantized rows", product(routes, features)?, output.values.len())?;
    require(
        "FP8 activation scales",
        product(routes, features / FLOAT8_ACTIVATION_GROUP)?,
        output.scales.len(),
    )
}

/// One warp per 128-column group of every row.
fn grouped(routes: usize, features: usize) -> Result<LaunchConfig> {
    let warps = product(routes, features / FLOAT8_ACTIVATION_GROUP)?;
    let warps_per_block = THREADS / 32;
    Ok(LaunchConfig {
        grid: (narrow(warps.div_ceil(warps_per_block))?, 1, 1),
        block: (narrow(THREADS)?, 1, 1),
        shared_memory_bytes: 0,
    })
}
