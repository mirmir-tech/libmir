use std::fs;

use models::weights::{
    ExpertProjectionRole, Float8ActivationScale, Float8Format, Float8ParameterDType,
    Float8Quantization, Float8ScaleGranularity, Float8ScaleMode, LayerTensorRole,
    LogicalTensorRole, TensorBinding, TensorStorage,
};

use super::*;

/// Experts' `[3, 128]` geometry: two output blocks (the last one partial) by
/// two input blocks.
const OUTPUT: usize = 3;
const INPUT: usize = 128;
const BLOCK: [usize; 2] = [2, 64];
/// E4M3 bytes per expert for even and odd input columns: `1, -0.5` and `2, -1`.
const WEIGHTS: [[u8; 2]; 2] = [[0x38, 0xb0], [0x40, 0xb8]];
/// BF16 scale grids per expert: `[[1, 2], [3, 4]]` and `[[4, 1], [1, 2]]`.
const SCALES: [[u16; 4]; 2] = [[0x3f80, 0x4000, 0x4040, 0x4080], [0x4080, 0x3f80, 0x3f80, 0x4000]];

/// Per-expert E4M3 matrices with block-grid multiplier scales stack into one
/// 8-bit affine bank whose gather gives each token its own expert's product.
#[test]
fn stacks_block_scaled_fp8_experts_into_an_affine_bank() -> Result<()> {
    let root = fixture("bank")?;
    let tensors = ModelTensors::load(&root, &Stream::new_cpu()?)?;
    let stream = Stream::new_gpu()?;
    let bindings = [0, 1].map(|index| expert(index, Float8ActivationScale::DynamicToken));
    let refs = bindings.iter().collect::<Vec<_>>();
    let bank = BoundLinear::load_individual_bank(&tensors, &refs, &stream)?;
    assert!(bank.as_affine().is_some_and(|linear| linear.bits() == 8));
    // Each token reads 1 over the first input block and 2 over the second.
    let row = (0..INPUT).map(|column| {
        if column < BLOCK[1] {
            1.0
        } else {
            2.0
        }
    });
    let input = row.clone().chain(row).collect::<Vec<_>>();
    let input = Array::from_f32(&input, &[2, 1, i32::try_from(INPUT)?])?
        .astype(crate::engine::Dtype::Bfloat16, &stream)?;
    let indices = Array::from_u32(&[1, 0], &[2])?;
    let output = bank.gather(&input, &indices, false, &stream)?.to_vec_f32(&stream)?;
    // Expert 1, then expert 0: each input block contributes 32 × (even + odd)
    // × input × the block's scale.
    let expected = [192.0, 192.0, 160.0, 80.0, 80.0, 176.0_f32];
    assert_close(&output, &expected);
    let fixed = [0, 1].map(|index| expert(index, Float8ActivationScale::StaticTensor));
    let refs = fixed.iter().collect::<Vec<_>>();
    assert!(BoundLinear::load_individual_bank(&tensors, &refs, &stream).is_err());
    drop(tensors);
    fs::remove_dir_all(root)?;
    Ok(())
}

/// A block-scaled E4M3 projection with dynamic activations runs as 8-bit
/// affine, not through the direct kernel that reads it once per token.
#[test]
fn runs_a_block_scaled_fp8_projection_as_affine() -> Result<()> {
    let root = fixture("linear")?;
    let tensors = ModelTensors::load(&root, &Stream::new_cpu()?)?;
    let stream = Stream::new_gpu()?;
    let linear =
        BoundLinear::load(&tensors, &expert(0, Float8ActivationScale::DynamicToken), &stream)?;
    assert!(linear.as_affine().is_some_and(|linear| linear.bits() == 8));
    let output = linear.forward(&tokens(2, &stream)?, &stream)?.to_vec_f32(&stream)?;
    assert_close(&output, &[80.0, 80.0, 176.0, 80.0, 80.0, 176.0]);
    drop(tensors);
    fs::remove_dir_all(root)?;
    Ok(())
}

/// `count` tokens of 1 over the first input block and 2 over the second.
fn tokens(count: usize, stream: &Stream) -> Result<Array> {
    let row = (0..INPUT).map(|column| {
        if column < BLOCK[1] {
            1.0
        } else {
            2.0
        }
    });
    let input = std::iter::repeat_n(row, count).flatten().collect::<Vec<_>>();
    Array::from_f32(&input, &[i32::try_from(count)?, 1, i32::try_from(INPUT)?])?
        .astype(crate::engine::Dtype::Bfloat16, stream)
}

fn assert_close(output: &[f32], expected: &[f32]) {
    assert_eq!(output.len(), expected.len());
    for (actual, expected) in output.iter().zip(expected) {
        assert!((actual - expected).abs() <= expected * 0.01, "{output:?} != {expected:?}");
    }
}

fn expert(expert: usize, activation_scale: Float8ActivationScale) -> TensorBinding {
    TensorBinding {
        role: LogicalTensorRole::Layer {
            index: 0,
            tensor: LayerTensorRole::ExpertProjection {
                expert: Some(expert),
                projection: ExpertProjectionRole::Up,
            },
        },
        source: format!("weight{expert}"),
        shape: vec![OUTPUT, INPUT],
        logical_shape: Some(vec![OUTPUT, INPUT]),
        transforms: Vec::new(),
        storage: TensorStorage::Float8 {
            format: Float8Quantization {
                format: Float8Format::E4M3,
                scale_mode: Float8ScaleMode::Multiplier,
                scale_granularity: Float8ScaleGranularity::BlockGrid {
                    output_groups: OUTPUT.div_ceil(BLOCK[0]),
                    input_groups: INPUT.div_ceil(BLOCK[1]),
                    output_block_size: Some(BLOCK[0]),
                    input_block_size: Some(BLOCK[1]),
                },
                scale_dtype: Some(Float8ParameterDType::BF16),
                activation_scale,
                input_scale_dtype: None,
            },
            scale: Some(format!("weight{expert}_scale_inv")),
            input_scale: None,
            bias: None,
        },
    }
}

fn fixture(name: &str) -> Result<std::path::PathBuf> {
    let root =
        std::env::temp_dir().join(format!("libmir-metal-fp8-bank-{name}-{}", std::process::id()));
    fs::create_dir_all(&root)?;
    fs::write(root.join("config.json"), "{}")?;
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (expert, (weights, scales)) in WEIGHTS.iter().zip(SCALES).enumerate() {
        let start = payload.len();
        payload.extend((0..OUTPUT * INPUT).map(|index| weights[index % 2]));
        header.insert(
            format!("weight{expert}"),
            serde_json::json!({"dtype": "F8_E4M3", "shape": [OUTPUT, INPUT], "data_offsets": [start, payload.len()]}),
        );
        let start = payload.len();
        payload.extend(scales.iter().flat_map(|scale| scale.to_le_bytes()));
        header.insert(
            format!("weight{expert}_scale_inv"),
            serde_json::json!({"dtype": "BF16", "shape": [2, 2], "data_offsets": [start, payload.len()]}),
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
