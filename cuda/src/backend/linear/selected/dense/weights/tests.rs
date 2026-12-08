//! Per-expert checkpoint tensors stack into the same banks whether they were
//! uploaded first or read from the checkpoint straight into the banks.

use std::{fs, path::PathBuf};

use mircuda::bf16;
use models::{
    layout::WeightContainer,
    weights::{
        DenseDType, ExpertProjectionRole, LayerSlot, LayerTensorRole, LogicalTensorRole,
        RoutedExpertBindings, TensorBinding, TensorCatalog, TensorInfo, TensorStorage,
    },
};

use super::DenseExpertWeights;
use crate::{CudaBackend, CudaConfig, CudaTensor, Result};

const EXPERTS: usize = 3;
const HIDDEN: usize = 8;
const INTERMEDIATE: usize = 4;

/// A checkpoint file of every expert's gate, up and down matrices, valued
/// by projection, expert and element, removed on drop.
struct Checkpoint {
    path: PathBuf,
    infos: Vec<TensorInfo>,
    bindings: Vec<TensorBinding>,
}

impl Checkpoint {
    fn new() -> Result<Self> {
        let path = std::env::temp_dir()
            .join(format!("libmir-cuda-streamed-experts-{}.bin", std::process::id()));
        let (mut bytes, mut infos, mut bindings) = (Vec::new(), Vec::new(), Vec::new());
        let projections = [
            (ExpertProjectionRole::Gate, [INTERMEDIATE, HIDDEN]),
            (ExpertProjectionRole::Up, [INTERMEDIATE, HIDDEN]),
            (ExpertProjectionRole::Down, [HIDDEN, INTERMEDIATE]),
        ];
        for (kind, (projection, shape)) in projections.into_iter().enumerate() {
            for expert in 0..EXPERTS {
                let start = u64::try_from(bytes.len())?;
                for element in 0..shape[0] * shape[1] {
                    let value = f32::from(u16::try_from((kind * EXPERTS + expert) * 64 + element)?);
                    bytes.extend_from_slice(&bf16::from_f32(value).to_bits().to_le_bytes());
                }
                let name = format!("experts.{expert}.{projection:?}");
                infos.push(TensorInfo {
                    name: name.clone(),
                    file: path.clone(),
                    container: WeightContainer::SafeTensors,
                    dtype: DenseDType::Bf16.into(),
                    shape: shape.to_vec(),
                    data_start: 0,
                    data_offsets: [start, u64::try_from(bytes.len())?],
                });
                bindings.push(TensorBinding {
                    role: LogicalTensorRole::Layer {
                        index: 0,
                        tensor: LayerTensorRole::ExpertProjection {
                            expert: Some(expert),
                            projection,
                        },
                    },
                    source: name,
                    shape: shape.to_vec(),
                    logical_shape: None,
                    transforms: Vec::new(),
                    storage: TensorStorage::Dense { dtype: DenseDType::Bf16, bias: None },
                });
            }
        }
        fs::write(&path, bytes)?;
        Ok(Self { path, infos, bindings })
    }

    fn experts(&self) -> RoutedExpertBindings<'_> {
        RoutedExpertBindings::Individual {
            tensors: &self.bindings,
            layer: LayerSlot::Decoder(0),
        }
    }
}

impl Drop for Checkpoint {
    fn drop(&mut self) {
        let _removed = fs::remove_file(&self.path);
    }
}

fn read(backend: &CudaBackend, tensor: &CudaTensor) -> Result<Vec<f32>> {
    let device = tensor.as_bf16().ok_or(crate::Error::InvalidExecutionPlan("BF16 bank"))?;
    let mut host = backend.inner.context.allocate_pinned::<bf16>(device.len())?;
    backend.inner.stream.copy_to_host(device, &mut host)?;
    backend.inner.stream.synchronize()?;
    Ok(host.to_vec()?.into_iter().map(bf16::to_f32).collect())
}

/// Banks as `(fused gate | up, down)` host values.
fn banks(backend: &CudaBackend, weights: &DenseExpertWeights) -> Result<[Vec<f32>; 2]> {
    let (gate_up, _) = weights.gate_up();
    Ok([read(backend, &gate_up.weight)?, read(backend, &weights.down.weight)?])
}

#[test]
fn streamed_experts_stack_like_uploaded_ones() -> Result<()> {
    let backend = CudaBackend::new(CudaConfig::default())?;
    let checkpoint = Checkpoint::new()?;
    let mut upload = backend.begin_tensor_upload();
    for info in &checkpoint.infos {
        upload.enqueue(info)?;
    }
    let uploaded = upload.finish()?;
    let geometry = (EXPERTS, HIDDEN, INTERMEDIATE);
    let expected = DenseExpertWeights::load(
        &backend,
        &uploaded,
        checkpoint.experts(),
        geometry.0,
        geometry.1,
        geometry.2,
    )?;
    // Nothing uploaded: every expert comes from the checkpoint file.
    let empty = backend.begin_tensor_upload().finish()?;
    // The catalog looks tensors up by name in sorted order.
    let mut tensors = checkpoint.infos.clone();
    tensors.sort_by(|left, right| left.name.cmp(&right.name));
    let catalog = TensorCatalog { tensors };
    let streamed = DenseExpertWeights::load_streamed(
        &backend,
        (&empty, &catalog),
        checkpoint.experts(),
        geometry.0,
        geometry.1,
        geometry.2,
    )?;
    let [gate_up, down] = banks(&backend, &streamed)?;
    assert_eq!([gate_up.clone(), down.clone()], banks(&backend, &expected)?);
    // Expert `e`'s down matrix fills bank slot `e`, in checkpoint order.
    let matrix = HIDDEN * INTERMEDIATE;
    for expert in 0..EXPERTS {
        let first = f32::from(u16::try_from((2 * EXPERTS + expert) * 64)?);
        assert_eq!(down[expert * matrix].to_bits(), first.to_bits());
    }
    assert_eq!(gate_up.len(), 2 * EXPERTS * INTERMEDIATE * HIDDEN);
    // Without a catalog, a tensor missing from the upload stays an error.
    assert!(
        DenseExpertWeights::load(
            &backend,
            &empty,
            checkpoint.experts(),
            EXPERTS,
            HIDDEN,
            INTERMEDIATE
        )
        .is_err()
    );
    Ok(())
}
