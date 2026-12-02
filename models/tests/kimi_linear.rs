//! Kimi Linear against a real checkpoint (`MODEL`, e.g. a snapshot of
//! `arch-btw/mock-kimi-linear` or
//! `mlx-community/Kimi-Linear-48B-A3B-Instruct-4bit`).

use libmir_models::{
    execution::DecoderExecutionContract,
    layout::{DecoderConfig, ModelLayout},
    semantic::{LinearAttentionKindSpec, MixerSpec, PositionEncodingSpec},
    weights::TensorCatalog,
};

#[test]
#[ignore = "reads a Kimi Linear checkpoint; set MODEL"]
fn discovers_kimi_linear_delta_and_latent_layers() -> Result<(), Box<dyn std::error::Error>> {
    let root = std::path::PathBuf::from(std::env::var("MODEL")?);
    let layout = ModelLayout::inspect(&root)?;
    let decoder = DecoderConfig::from_layout(&layout)?;
    let catalog = TensorCatalog::from_layout(&layout)?;
    let contract = DecoderExecutionContract::discover(&layout, &decoder, &catalog)?;
    let layers = &contract.semantic.decoder.layers;
    assert!(layers.iter().all(|layer| match &layer.mixer {
        MixerSpec::LinearAttention(linear) => {
            matches!(linear.kind, LinearAttentionKindSpec::KimiDelta { .. })
        },
        MixerSpec::LatentAttention(latent) => latent.position == PositionEncodingSpec::None,
        _ => false,
    }));
    let roles = contract
        .bindings
        .tensors
        .iter()
        .filter(|binding| binding.source.contains("layers.0."))
        .map(|binding| format!("{:?} <- {}", binding.role, binding.source))
        .collect::<Vec<_>>();
    for role in &roles {
        println!("{role}");
    }
    assert!(!roles.is_empty(), "layer 0 bound no tensors");
    Ok(())
}
