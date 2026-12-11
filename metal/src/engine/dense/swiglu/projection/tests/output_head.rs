use std::{fs, sync::Arc};

use models::weights::DenseDType;

use super::*;
use crate::{MetalConfig, MetalOutputHead};

const OUTPUT: usize = 2;
const INPUT: usize = 64;

/// An 8-bit head policy quantizes a BF16 head to 8-bit affine with the
/// same product; the checkpoint policy and an F32 head keep it dense.
#[test]
fn quantizes_a_16_bit_output_head_only_when_asked() -> Result<()> {
    let root = fixture()?;
    let tensors = ModelTensors::load(&root, &Stream::new_cpu()?)?;
    let input = Array::from_f32(&[1.0; INPUT], &[1, i32::try_from(INPUT)?])?;
    let expected = [(0..INPUT).map(row(0)).sum::<f32>(), (0..INPUT).map(row(1)).sum()];

    let checkpoint = Stream::new_gpu()?;
    let dense =
        BoundLinear::load_output_head(&tensors, &head("bf16", DenseDType::Bf16), &checkpoint)?;
    assert!(dense.as_affine().is_none());

    let mut config = MetalConfig::default();
    config.output_head = MetalOutputHead::Affine8;
    let stream = Stream::new_gpu_with_config(Arc::new(config))?;
    let full = BoundLinear::load_output_head(&tensors, &head("f32", DenseDType::F32), &stream)?;
    assert!(full.as_affine().is_none());
    let quantized =
        BoundLinear::load_output_head(&tensors, &head("bf16_8bit", DenseDType::Bf16), &stream)?;
    assert!(quantized.as_affine().is_some_and(|linear| linear.bits() == 8));
    let input = input.astype(crate::engine::Dtype::Bfloat16, &stream)?;
    let output = quantized.forward(&input, &stream)?.to_vec_f32(&stream)?;
    for (actual, expected) in output.iter().zip(expected) {
        assert!((actual - expected).abs() <= expected.abs() * 0.01, "{output:?}");
    }
    drop(tensors);
    fs::remove_dir_all(root)?;
    Ok(())
}

/// Row `r`'s weights: small steps from `r + 1` down to zero.
fn row(r: usize) -> impl Fn(usize) -> f32 {
    move |column| {
        f32::from(u16::try_from(r + 1).unwrap_or_default())
            - f32::from(u16::try_from(column).unwrap_or_default()) / 64.0
    }
}

fn head(source: &str, dtype: DenseDType) -> TensorBinding {
    TensorBinding {
        role: LogicalTensorRole::Output,
        source: source.into(),
        shape: vec![OUTPUT, INPUT],
        logical_shape: Some(vec![OUTPUT, INPUT]),
        transforms: Vec::new(),
        storage: TensorStorage::Dense { dtype, bias: None },
    }
}

fn fixture() -> Result<std::path::PathBuf> {
    let root = std::env::temp_dir().join(format!("libmir-metal-head-{}", std::process::id()));
    fs::create_dir_all(&root)?;
    fs::write(root.join("config.json"), "{}")?;
    let values = (0..OUTPUT).flat_map(|r| (0..INPUT).map(row(r))).collect::<Vec<_>>();
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for name in ["bf16", "bf16_8bit", "f32"] {
        let start = payload.len();
        let dtype = if name == "f32" {
            payload.extend(values.iter().flat_map(|value| value.to_le_bytes()));
            "F32"
        } else {
            // BF16 is the upper half of an F32's bits.
            payload.extend(values.iter().flat_map(|value| value.to_le_bytes()[2..].to_vec()));
            "BF16"
        };
        header.insert(
            name.into(),
            serde_json::json!({"dtype": dtype, "shape": [OUTPUT, INPUT], "data_offsets": [start, payload.len()]}),
        );
    }
    let mut header = serde_json::to_vec(&header)?;
    while !header.len().is_multiple_of(8) {
        header.push(b' ');
    }
    let mut data = u64::try_from(header.len())?.to_le_bytes().to_vec();
    data.extend(header);
    data.extend(payload);
    fs::write(root.join("model.safetensors"), data)?;
    Ok(root)
}
