//! Kimi Linear (Kimi Delta Attention between unrotated latent attention) on a
//! real checkpoint: `MODEL`, e.g. a snapshot of `arch-btw/mock-kimi-linear`.

use models::{
    execution::DecoderExecutionContract,
    layout::{DecoderConfig, ModelLayout},
    weights::TensorCatalog,
};

use super::super::HybridLinearMoeModel;
use crate::engine::{Array, ModelTensors, Result, Stream, lowering};

const PROMPT: [u32; 8] = [1, 15, 92, 7, 300, 42, 9, 1000];

/// Prefill of a prompt and token-by-token decode of it reach the same last
/// logits, and the logits are finite; prints the top tokens for comparison
/// with MLX-LM.
#[test]
#[ignore = "loads a Kimi Linear checkpoint; set MODEL"]
fn kimi_linear_prefill_matches_decode() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let root = std::path::PathBuf::from(std::env::var("MODEL")?);
    let layout = ModelLayout::inspect(&root)?;
    let decoder = DecoderConfig::from_layout(&layout)?;
    let catalog = TensorCatalog::from_layout(&layout)?;
    let contract = DecoderExecutionContract::discover(&layout, &decoder, &catalog)?;
    let lowering = lowering::plan(&decoder, &contract.semantic)?;
    let tensors = ModelTensors::load(&root, &Stream::new_cpu()?)?;
    let stream = Stream::new_gpu()?;
    let model = HybridLinearMoeModel::load(
        &tensors,
        &decoder,
        &contract.semantic.decoder,
        &contract.bindings,
        lowering.layers(),
        16,
        &stream,
    )?;
    let prompt = Array::from_u32(&PROMPT, &[1, i32::try_from(PROMPT.len())?])?;
    let mut prefill_cache = model.new_cache(&stream)?;
    let hidden = model.forward_prefill(&prompt, &mut prefill_cache, 0, &stream)?;
    let prefill = last_row(&model.project_prefill_output(&hidden, &stream)?, &stream)?;
    let mut decode_cache = model.new_cache(&stream)?;
    let mut decode = Vec::new();
    for (position, token) in PROMPT.iter().enumerate() {
        let token = Array::from_u32(&[*token], &[1, 1])?;
        let position = i32::try_from(position)?;
        decode = last_row(
            &model.forward_decode(&token, &mut decode_cache, position, &stream)?,
            &stream,
        )?;
    }
    let mut ranked = prefill.iter().copied().enumerate().collect::<Vec<_>>();
    ranked.sort_by(|left, right| right.1.total_cmp(&left.1));
    std::io::Write::write_fmt(
        &mut std::io::stderr(),
        format_args!("kimi.top5: {:?}\n", &ranked[..5]),
    )?;
    assert!(prefill.iter().all(|value| value.is_finite()));
    // Prefill and decode round differently in bfloat16: MLX-LM 0.32.2's own
    // differ by up to 0.47 (0.07 on average) on the 4-bit checkpoint.
    let count = f64::from(u32::try_from(prefill.len())?.max(1));
    let mean =
        prefill.iter().zip(&decode).map(|(a, b)| f64::from((a - b).abs())).sum::<f64>() / count;
    assert!(mean <= 0.1, "mean prefill/decode difference {mean}");
    let best = decode
        .iter()
        .copied()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(&right.1));
    assert!(best.is_some_and(|(token, _)| ranked[..5].iter().any(|(top, _)| *top == token)));
    Ok(())
}

fn last_row(logits: &Array, stream: &Stream) -> Result<Vec<f32>> {
    let values = logits.to_vec_f32(stream)?;
    let shape = logits.shape()?;
    let vocabulary = usize::try_from(*shape.last().unwrap_or(&0))?;
    Ok(values[values.len() - vocabulary..].to_vec())
}
