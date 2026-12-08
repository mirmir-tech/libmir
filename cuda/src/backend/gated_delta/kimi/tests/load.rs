//! The layer loaded from checkpoint tensors through its bindings: the three
//! convolution layouts, the stacked `[q | k | v]` projection, a BF16
//! `[1, 1, heads, 1]` `A_log` and an F32 `dt_bias`.

use std::{fs, path::PathBuf};

use mircuda::bf16;
use models::{
    layout::WeightContainer,
    weights::{
        DenseDType, KimiDeltaBindings, LogicalTensorRole, TensorBinding, TensorDType, TensorInfo,
        TensorStorage,
    },
};

use super::{
    super::{CudaKimiDeltaLayer, KimiDeltaLayerWeights, weights::KimiDeltaProjections},
    Fixture, assert_close, values,
};
use crate::Result;

/// A raw tensor file the upload reads by offsets, removed on drop.
struct TensorFile {
    path: PathBuf,
    bytes: Vec<u8>,
    infos: Vec<TensorInfo>,
    bindings: Vec<TensorBinding>,
}

impl TensorFile {
    fn add(
        &mut self,
        name: &str,
        shape: Vec<usize>,
        values: &[f32],
        dtype: DenseDType,
    ) -> Result<()> {
        let start = u64::try_from(self.bytes.len())?;
        for value in values {
            match dtype {
                DenseDType::F32 => self.bytes.extend_from_slice(&value.to_le_bytes()),
                _ => self.bytes.extend_from_slice(&bf16::from_f32(*value).to_bits().to_le_bytes()),
            }
        }
        let name = format!("kda.{name}");
        self.infos.push(TensorInfo {
            name: name.clone(),
            file: self.path.clone(),
            container: WeightContainer::SafeTensors,
            dtype: TensorDType::parse(if dtype == DenseDType::F32 {
                "F32"
            } else {
                "BF16"
            }),
            shape: shape.clone(),
            data_start: 0,
            data_offsets: [start, u64::try_from(self.bytes.len())?],
        });
        self.bindings.push(TensorBinding {
            role: LogicalTensorRole::Output,
            source: name,
            shape,
            logical_shape: None,
            transforms: Vec::new(),
            storage: TensorStorage::Dense { dtype, bias: None },
        });
        Ok(())
    }
}

impl Drop for TensorFile {
    fn drop(&mut self) {
        let _removed = fs::remove_file(&self.path);
    }
}

#[test]
fn layer_loaded_through_its_bindings_matches_the_host_reference() -> Result<()> {
    let fixture = Fixture::new(128, false)?;
    let config = fixture.config;
    let (hidden, width, rank, kernel) = (64, 2 * 128, config.gate_rank, 4);
    let host = &fixture.host;
    let mut file = TensorFile {
        path: std::env::temp_dir().join(format!("libmir-cuda-kda-{}.bin", std::process::id())),
        bytes: Vec::new(),
        infos: Vec::new(),
        bindings: Vec::new(),
    };
    let taps = width * kernel;
    let convolution = |part: usize| &host.convolution[part * taps..][..taps];
    for (name, shape, values, dtype) in [
        ("q", vec![width, hidden], host.query.as_slice(), DenseDType::Bf16),
        ("k", vec![width, hidden], &host.key, DenseDType::Bf16),
        ("v", vec![width, hidden], &host.value, DenseDType::Bf16),
        ("o", vec![hidden, width], &host.output, DenseDType::Bf16),
        ("q_conv", vec![width, 1, kernel], convolution(0), DenseDType::Bf16),
        ("k_conv", vec![width, kernel, 1], convolution(1), DenseDType::Bf16),
        ("v_conv", vec![width, kernel], convolution(2), DenseDType::Bf16),
        ("a_log", vec![1, 1, 2, 1], &host.a_log, DenseDType::Bf16),
        ("dt_bias", vec![width], &host.dt_bias, DenseDType::F32),
        ("f_a", vec![rank, hidden], &host.decay_down, DenseDType::Bf16),
        ("f_b", vec![width, rank], &host.decay_up, DenseDType::Bf16),
        ("b", vec![2, hidden], &host.beta, DenseDType::Bf16),
        ("g_a", vec![rank, hidden], &host.gate_down, DenseDType::Bf16),
        ("g_b", vec![width, rank], &host.gate_up, DenseDType::Bf16),
        ("norm", vec![128], &host.norm, DenseDType::Bf16),
    ] {
        file.add(name, shape, values, dtype)?;
    }
    fs::write(&file.path, &file.bytes)?;
    let mut upload = fixture.backend.begin_tensor_upload();
    for info in &file.infos {
        upload.enqueue(info)?;
    }
    let tensors = upload.finish()?;
    let b = &file.bindings;
    let bindings = KimiDeltaBindings {
        query: &b[0],
        key: &b[1],
        value: &b[2],
        output: &b[3],
        query_convolution: &b[4],
        key_convolution: &b[5],
        value_convolution: &b[6],
        decay_log: &b[7],
        time_bias: &b[8],
        decay_down: &b[9],
        decay_up: &b[10],
        beta: &b[11],
        gate_down: &b[12],
        gate_up: &b[13],
        norm: &b[14],
    };
    let weights = KimiDeltaLayerWeights::load(&fixture.backend, &tensors, bindings, config)?;
    assert!(matches!(weights.projections, KimiDeltaProjections::Stacked(_)));
    let layer = CudaKimiDeltaLayer {
        backend: fixture.backend.clone(),
        config,
        weights,
    };
    let loaded = Fixture { layer, ..fixture };
    let inputs = values(5 * hidden, 50, 1.0);
    let mut state = loaded.layer.prepare_state()?;
    assert_close(&loaded.run(&mut state, &inputs)?, &loaded.expected(&inputs));
    Ok(())
}
