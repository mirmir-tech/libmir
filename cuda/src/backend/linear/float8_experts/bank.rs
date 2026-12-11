//! Contiguous device banks of block-scaled E4M3 experts, stacked from the
//! per-expert tensors FP8 releases store (`mlp.experts.N.*_proj`). Gate and
//! up share one bank, `[gate | up]` per expert; whole scale tiles keep each
//! part's scale rows apart.

use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
};

use mircuda::DeviceBuffer;
use models::weights::{
    Float8Format, Float8ParameterDType, Float8ScaleGranularity, Float8ScaleMode, TensorBinding,
    TensorCatalog, TensorInfo, TensorStorage,
};

use crate::{
    CudaBackend, Error, Result,
    kernels::{Float8ExpertSpec, Float8ScaleBlock},
};

/// One projection of every expert: `[experts, output, input]` E4M3 bytes
/// and `[experts, output groups, input groups]` F32 multipliers.
#[derive(Clone, Debug)]
pub(super) struct Float8ExpertBank {
    pub(super) weight: DeviceBuffer<u8>,
    pub(super) scales: DeviceBuffer<f32>,
    pub(super) experts: usize,
    pub(super) output_features: usize,
    pub(super) input_features: usize,
    pub(super) block: Float8ScaleBlock,
}

/// The checkpoint tensors of one expert projection.
struct Source<'a> {
    weight: &'a TensorInfo,
    scale: &'a TensorInfo,
    dtype: Float8ParameterDType,
    block: Float8ScaleBlock,
}

impl Float8ExpertBank {
    /// Stacks every expert's `parts` (gate then up, or down alone) into one
    /// `[experts, parts x output, input]` bank with matching scale rows.
    pub(super) fn load(
        backend: &CudaBackend,
        catalog: &TensorCatalog,
        parts: &[Vec<&TensorBinding>],
        output_features: usize,
        input_features: usize,
    ) -> Result<Self> {
        let experts = parts.first().map_or(0, Vec::len);
        if experts == 0 || parts.iter().any(|part| part.len() != experts) {
            return Err(unsupported("parts with different expert counts"));
        }
        let sources = (0..experts)
            .flat_map(|expert| parts.iter().map(move |part| part[expert]))
            .map(|binding| Source::of(catalog, binding, output_features, input_features))
            .collect::<Result<Vec<_>>>()?;
        let block = sources[0].block;
        if sources.iter().any(|source| source.block != block) {
            return Err(unsupported("experts with different scale tiles"));
        }
        let spec = Float8ExpertSpec {
            input_rows: 1,
            selections_per_input: 1,
            experts,
            input_features,
            output_features: output_features * parts.len(),
            block,
        }
        .validate()?;
        let matrix = output_features * input_features;
        let mut weight = vec![0_u8; spec.weight_elements()?];
        for (source, target) in sources.iter().zip(weight.chunks_exact_mut(matrix)) {
            read(source.weight, target)?;
        }
        let per_source = spec.scale_elements()? / sources.len();
        let mut scales = Vec::with_capacity(spec.scale_elements()?);
        for source in &sources {
            let mut bytes = vec![0_u8; source.scale.payload_bytes()?];
            read(source.scale, &mut bytes)?;
            let values = decode(&bytes, source.dtype);
            if values.len() != per_source {
                return Err(unsupported("a scale grid that does not match its tiles"));
            }
            scales.extend(values);
        }
        Ok(Self {
            weight: upload(backend, &weight)?,
            scales: upload(backend, &scales)?,
            experts,
            output_features: spec.output_features,
            input_features,
            block,
        })
    }
}

impl<'a> Source<'a> {
    fn of(
        catalog: &'a TensorCatalog,
        binding: &TensorBinding,
        output_features: usize,
        input_features: usize,
    ) -> Result<Self> {
        let TensorStorage::Float8 {
            format,
            scale: Some(scale),
            input_scale: None,
            bias: None,
        } = &binding.storage
        else {
            return Err(unsupported(&format!("{} without one weight-only scale", binding.source)));
        };
        let Float8ScaleGranularity::BlockGrid { output_groups, input_groups, .. } =
            format.scale_granularity
        else {
            return Err(unsupported(&format!("{} without a block-grid scale", binding.source)));
        };
        let dtype = format.scale_dtype.ok_or_else(|| unsupported("a scale without a dtype"))?;
        if format.format != Float8Format::E4M3 || format.scale_mode != Float8ScaleMode::Multiplier {
            return Err(unsupported(&format!("{} that is not scaled E4M3", binding.source)));
        }
        if !output_features.is_multiple_of(output_groups)
            || !input_features.is_multiple_of(input_groups)
        {
            return Err(unsupported(&format!("{} with uneven scale tiles", binding.source)));
        }
        let get = |name: &str| catalog.get(name).ok_or_else(|| Error::MissingTensor(name.into()));
        let weight = get(&binding.source)?;
        if weight.shape != [output_features, input_features] {
            return Err(unsupported(&format!("{} with an unexpected shape", binding.source)));
        }
        Ok(Self {
            weight,
            scale: get(scale)?,
            dtype,
            block: Float8ScaleBlock {
                rows: output_features / output_groups,
                columns: input_features / input_groups,
            },
        })
    }
}

fn decode(bytes: &[u8], dtype: Float8ParameterDType) -> Vec<f32> {
    match dtype {
        Float8ParameterDType::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|value| f32::from_le_bytes(*value))
            .collect(),
        Float8ParameterDType::BF16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|value| f32::from_bits(u32::from(u16::from_le_bytes(*value)) << 16))
            .collect(),
    }
}

fn read(info: &TensorInfo, target: &mut [u8]) -> Result<()> {
    if info.payload_bytes()? != target.len() {
        return Err(unsupported(&format!("{} with an unexpected payload", info.name)));
    }
    let mut file = File::open(&info.file)?;
    file.seek(SeekFrom::Start(info.payload_start()?))?;
    file.read_exact(target)?;
    Ok(())
}

fn upload<T: mircuda::DeviceElement + Copy>(
    backend: &CudaBackend,
    values: &[T],
) -> Result<DeviceBuffer<T>> {
    let mut staging = backend.inner.context.allocate_pinned::<T>(values.len())?;
    staging.copy_from_slice(values)?;
    let mut device = backend.inner.pool.allocate::<T>(&backend.inner.stream, values.len())?;
    backend.inner.stream.copy_to_device(&mut staging, &mut device)?;
    backend.inner.stream.synchronize()?;
    Ok(device)
}

fn unsupported(what: &str) -> Error {
    Error::UnsupportedDecoderLayer(format!("CUDA FP8 experts do not support {what}"))
}
