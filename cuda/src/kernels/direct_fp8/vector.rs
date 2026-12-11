//! Few-token products with block-scaled E4M3 weights: one warp streams one
//! output row in 16-byte runs, so decode reads every weight byte once at
//! close to the memory bandwidth whatever the projection's shape.

use mircuda::{
    CompileOptions, Compiler, DeviceBuffer, LaunchConfig, Stream, TypedKernel, bf16, cuda_export,
    cuda_kernel_file,
};

use super::{DirectFp8Activation, DirectFp8Format, DirectFp8Scale, DirectFp8Spec};
use crate::{
    Result,
    kernels::geometry::{narrow, require},
};

cuda_export!(F32ScaleKernel = "libmir_cuda_direct_fp8_block_vector_f32_scale"(
    input: &DeviceBuffer<bf16>, weight: &DeviceBuffer<u8>, scales: &DeviceBuffer<f32>,
    bias: &DeviceBuffer<bf16>, output: &mut DeviceBuffer<bf16>, tokens: u32, rows: u32,
    columns: u32, scale_columns: u32, scale_row_size: u32, scale_group_size: u32, has_bias: u32,
));
cuda_export!(Bf16ScaleKernel = "libmir_cuda_direct_fp8_block_vector_bf16_scale"(
    input: &DeviceBuffer<bf16>, weight: &DeviceBuffer<u8>, scales: &DeviceBuffer<bf16>,
    bias: &DeviceBuffer<bf16>, output: &mut DeviceBuffer<bf16>, tokens: u32, rows: u32,
    columns: u32, scale_columns: u32, scale_row_size: u32, scale_group_size: u32, has_bias: u32,
));

/// Most tokens one launch multiplies; each holds one accumulator per lane.
const MAX_TOKENS: usize = 8;
/// Weight bytes one lane loads at once.
const RUN_BYTES: usize = 16;
/// Output rows of one thread block, one per warp.
const ROWS_PER_BLOCK: usize = 8;
const THREADS: u32 = 256;

/// Block scales of one launch, as the checkpoint stores them.
#[derive(Clone, Copy, Debug)]
pub enum DirectFp8BlockScales<'a> {
    F32(&'a DeviceBuffer<f32>),
    Bf16(&'a DeviceBuffer<bf16>),
}

#[derive(Clone, Debug)]
/// Compiled few-token block-scaled E4M3 projection with BF16 activations.
pub struct DirectFp8BlockVector {
    f32_scale: TypedKernel<F32ScaleKernel>,
    bf16_scale: TypedKernel<Bf16ScaleKernel>,
    spec: DirectFp8Spec,
}

impl DirectFp8BlockVector {
    /// Whether `spec` is a BF16-activation E4M3 product over whole 16-byte
    /// runs of block-scaled rows, with at most
    /// eight tokens.
    pub fn admitted(spec: DirectFp8Spec) -> bool {
        let runs = matches!(
            spec.scale,
            DirectFp8Scale::BlockGrid { input_block_size, .. }
                if input_block_size.is_multiple_of(RUN_BYTES)
        );
        runs && spec.format == DirectFp8Format::E4M3
            && spec.activation == DirectFp8Activation::Bf16
            && !spec.inverse_scale
            && (1..=MAX_TOKENS).contains(&spec.tokens)
            && spec.input_features.is_multiple_of(RUN_BYTES)
    }

    pub fn compile(compiler: &Compiler, spec: DirectFp8Spec) -> Result<Self> {
        if !Self::admitted(spec) {
            return Err(crate::Error::InvalidDecoderKernel(
                "block vector FP8 needs a few-token E4M3 block grid in 16-byte runs",
            ));
        }
        let module = compiler.compile(
            cuda_kernel_file!("../../../kernels/direct_fp8_block_vector.cu"),
            &CompileOptions {
                fast_math: false,
                ..CompileOptions::default()
            },
        )?;
        Ok(Self {
            f32_scale: module.kernel()?,
            bf16_scale: module.kernel()?,
            spec,
        })
    }

    pub fn execute(
        &self,
        stream: &Stream,
        input: &DeviceBuffer<bf16>,
        weight: &DeviceBuffer<u8>,
        scales: DirectFp8BlockScales<'_>,
        bias: Option<&DeviceBuffer<bf16>>,
        output: &mut DeviceBuffer<bf16>,
    ) -> Result<()> {
        let spec = self.spec;
        require("block vector FP8 input", spec.input_elements()?, input.len())?;
        require("block vector FP8 weight", spec.weight_elements()?, weight.len())?;
        let scale_count = match scales {
            DirectFp8BlockScales::F32(values) => values.len(),
            DirectFp8BlockScales::Bf16(values) => values.len(),
        };
        require("block vector FP8 scales", spec.scale_elements()?, scale_count)?;
        if let Some(bias) = bias {
            require("block vector FP8 bias", spec.output_features, bias.len())?;
        }
        require("block vector FP8 output", spec.output_elements()?, output.len())?;
        let (_, scale_columns, scale_row_size, scale_group_size) = spec.scale_geometry()?;
        let launch = LaunchConfig {
            grid: (narrow(spec.output_features.div_ceil(ROWS_PER_BLOCK))?, 1, 1),
            block: (THREADS, 1, 1),
            shared_memory_bytes: 0,
        };
        let (tokens, rows, columns) = (
            narrow(spec.tokens)?,
            narrow(spec.output_features)?,
            narrow(spec.input_features)?,
        );
        let tiles = (narrow(scale_columns)?, narrow(scale_row_size)?, narrow(scale_group_size)?);
        let has_bias = u32::from(bias.is_some());
        let bias = bias.unwrap_or(input);
        match scales {
            DirectFp8BlockScales::F32(scales) => self.f32_scale.launch(
                stream,
                launch,
                (
                    input, weight, scales, bias, output, tokens, rows, columns, tiles.0, tiles.1,
                    tiles.2, has_bias,
                ),
            )?,
            DirectFp8BlockScales::Bf16(scales) => self.bf16_scale.launch(
                stream,
                launch,
                (
                    input, weight, scales, bias, output, tokens, rows, columns, tiles.0, tiles.1,
                    tiles.2, has_bias,
                ),
            )?,
        }
        Ok(())
    }
}
