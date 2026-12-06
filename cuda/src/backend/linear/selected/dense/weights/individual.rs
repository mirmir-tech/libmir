use std::{
    collections::{HashMap, hash_map::Entry},
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::PathBuf,
};

use mircuda::{DeviceBuffer, PinnedBuffer, bf16};
use models::weights::{
    BindingTransform, DenseDType, ExpertProjectionRole, RoutedExpertBindings, TensorBinding,
    TensorCatalog, TensorDType, TensorStorage,
};

use super::{DenseExpertWeights, DenseGateUpWeights, DenseProjectionWeight, validate};
use crate::{
    CudaBackend, CudaTensor, CudaTensorSet, Error, Result, kernels::DenseExpertInterleave,
    tensor::release_file_cache,
};

const BF16_DTYPE: &str = "BF16";
const STAGING_SLOTS: usize = 2;

/// Where per-expert tensors come from: the uploaded set, or, for those the
/// upload left on disk, the checkpoint itself.
type ExpertSource<'a> = (&'a CudaTensorSet, Option<&'a TensorCatalog>);

impl DenseExpertWeights {
    /// [`Self::load`], with per-expert BF16 tensors the upload left on disk
    /// read from `catalog` straight into their banks, so the per-expert
    /// tensors and the banks are never resident together.
    pub(in crate::backend) fn load_streamed(
        backend: &CudaBackend,
        (tensors, catalog): (&CudaTensorSet, &TensorCatalog),
        bindings: RoutedExpertBindings<'_>,
        experts: usize,
        hidden: usize,
        intermediate: usize,
    ) -> Result<Self> {
        let RoutedExpertBindings::Individual { .. } = bindings else {
            return Self::load(backend, tensors, bindings, experts, hidden, intermediate);
        };
        let source = (tensors, Some(catalog));
        let (gate_up, down) = stack(backend, source, bindings, experts, hidden, intermediate)?;
        Ok(Self {
            gate_up,
            down,
            experts,
            hidden,
            intermediate,
        })
    }
}

/// Checkpoints with one tensor per expert and projection (Hugging Face
/// Qwen3-MoE, Kimi Linear) stack into `[experts, out, in]` banks at load;
/// gate and up interleave into one fused bank for the tensor-core expert
/// GEMM.
pub(super) fn stack(
    backend: &CudaBackend,
    source: ExpertSource<'_>,
    bindings: RoutedExpertBindings<'_>,
    experts: usize,
    hidden: usize,
    intermediate: usize,
) -> Result<(DenseGateUpWeights, DenseProjectionWeight)> {
    let bank = |projection, shape| bank(backend, source, bindings, projection, experts, shape);
    let gate = bank(ExpertProjectionRole::Gate, [intermediate, hidden])?;
    let up = bank(ExpertProjectionRole::Up, [intermediate, hidden])?;
    let mut fused = backend.inner.pool.allocate(&backend.inner.stream, gate.len() * 2)?;
    DenseExpertInterleave::compile(&backend.inner.compiler)?.execute(
        &backend.inner.stream,
        &gate,
        &up,
        &mut fused,
        experts * intermediate,
        hidden,
    )?;
    // The separate banks return to the pool before the next one is read.
    drop((gate, up));
    let down = bank(ExpertProjectionRole::Down, [hidden, intermediate])?;
    let plain = |name: &str, shape, weight| DenseProjectionWeight {
        weight: CudaTensor::from_bf16(name.into(), shape, weight),
        bias: None,
        transposed: false,
    };
    Ok((
        DenseGateUpWeights::Fused {
            projection: plain(
                "experts.gate_up#stacked",
                vec![experts, 2 * intermediate, hidden],
                fused,
            ),
            interleaved: true,
        },
        plain("experts.down#stacked", vec![experts, hidden, intermediate], down),
    ))
}

fn bank(
    backend: &CudaBackend,
    (tensors, catalog): ExpertSource<'_>,
    bindings: RoutedExpertBindings<'_>,
    projection: ExpertProjectionRole,
    experts: usize,
    [output, input]: [usize; 2],
) -> Result<DeviceBuffer<bf16>> {
    let parts = bindings.individual(projection);
    if parts.len() != experts {
        return Err(Error::UnsupportedDecoderLayer(format!(
            "checkpoint binds {} of {experts} {projection:?} experts",
            parts.len()
        )));
    }
    let matrix = output
        .checked_mul(input)
        .ok_or_else(|| Error::UnsupportedDecoderLayer("expert matrix size overflow".into()))?;
    let total = experts
        .checked_mul(matrix)
        .ok_or_else(|| Error::UnsupportedDecoderLayer("expert bank size overflow".into()))?;
    let stream = &backend.inner.stream;
    let mut bank = backend.inner.pool.allocate(stream, total)?;
    // Two stagings alternate, so reading one expert overlaps copying the last.
    let mut stagings: [Option<PinnedBuffer<bf16>>; STAGING_SLOTS] = [None, None];
    let mut shards: HashMap<PathBuf, File> = HashMap::new();
    for (expert, binding) in parts.into_iter().enumerate() {
        if !is_direct_dense(binding) {
            return Err(Error::UnsupportedDecoderLayer(format!(
                "stacked CUDA experts need dense untransposed tensors without bias: {}",
                binding.source
            )));
        }
        let target = expert * matrix;
        if let Some(tensor) = tensors.get(&binding.source) {
            validate(tensor, &[output, input])?;
            let source = tensor.as_bf16().ok_or_else(|| Error::DTypeMismatch {
                name: binding.source.clone(),
                expected: BF16_DTYPE,
            })?;
            stream.copy_device_range(source, 0..matrix, &mut bank, target)?;
            continue;
        }
        let catalog = catalog.ok_or_else(|| Error::MissingTensor(binding.source.clone()))?;
        let staging = match &mut stagings[expert % STAGING_SLOTS] {
            Some(staging) => staging,
            empty => empty.insert(backend.inner.context.allocate_pinned::<bf16>(matrix)?),
        };
        read_expert(catalog, &mut shards, binding, [output, input], staging)?;
        stream.copy_to_device(staging, &mut bank.slice(target..target + matrix)?)?;
    }
    Ok(bank)
}

impl DenseExpertWeights {
    /// Whether an individual dense expert tensor can be streamed directly from
    /// the checkpoint into its stacked bank (BF16, untransposed, without bias).
    pub(crate) fn can_stream_individual(binding: &TensorBinding, catalog: &TensorCatalog) -> bool {
        is_direct_dense(binding)
            && catalog
                .get(&binding.source)
                .is_some_and(|info| info.dtype == TensorDType::Dense(DenseDType::Bf16))
    }
}

fn is_direct_dense(binding: &TensorBinding) -> bool {
    matches!(binding.storage, TensorStorage::Dense { bias: None, .. })
        && !binding.transforms.contains(&BindingTransform::Transpose)
}

/// Reads one BF16 `[output, input]` expert matrix from its checkpoint file
/// into `staging`, waiting for the staging's previous copy first.
fn read_expert(
    catalog: &TensorCatalog,
    shards: &mut HashMap<PathBuf, File>,
    binding: &TensorBinding,
    shape: [usize; 2],
    staging: &mut PinnedBuffer<bf16>,
) -> Result<()> {
    let info = catalog
        .get(&binding.source)
        .ok_or_else(|| Error::MissingTensor(binding.source.clone()))?;
    if info.dtype != TensorDType::Dense(DenseDType::Bf16) {
        return Err(Error::DTypeMismatch {
            name: binding.source.clone(),
            expected: BF16_DTYPE,
        });
    }
    if info.shape != shape {
        return Err(Error::InvalidQuantizedTensor {
            name: binding.source.clone(),
            expected: shape.to_vec(),
            actual: info.shape.clone(),
        });
    }
    let (offset, length) = (info.payload_start()?, info.payload_bytes()?);
    let file = match shards.entry(info.file.clone()) {
        Entry::Occupied(entry) => entry.into_mut(),
        Entry::Vacant(entry) => entry.insert(File::open(&info.file)?),
    };
    file.seek(SeekFrom::Start(offset))?;
    staging.with_bytes_mut(|bytes| {
        if bytes.len() == length {
            file.read_exact(bytes)?;
            Ok(())
        } else {
            Err(Error::InvalidTensorSize {
                name: binding.source.clone(),
                expected: bytes.len(),
                actual: length,
            })
        }
    })??;
    release_file_cache(file, offset, length);
    Ok(())
}
