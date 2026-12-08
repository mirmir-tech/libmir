use std::slice;

use models::semantic::{
    ActivationSpec, DecoderLayerSpec, FeedForwardSpec, LatentAttentionSpec, MixerSpec,
    NormPlacement, NormalizationKind, NormalizationSpec, PositionEncodingSpec,
};

use super::{budget::latent_expansion_workspace_bytes, *};

#[test]
fn bounds_automatic_prefix_cache_to_two_fifths_of_usable_memory() {
    let memory = MemoryStats {
        active: 10,
        cached: 20,
        peak: 30,
        limit: 1_000,
        recommended: Some(800),
    };
    assert_eq!(prefix_cache_budget(memory, None), 320);
    assert_eq!(prefix_cache_budget(memory, Some(75)), 75);
}

#[test]
fn latent_expansion_budget_tracks_expanded_transients_and_skips_absorbed_followups() -> Result<()> {
    let norm = NormalizationSpec {
        kind: NormalizationKind::Rms,
        epsilon: 1e-6,
        weight_offset: 0.0,
    };
    let layer = DecoderLayerSpec {
        index: 0,
        input_norm: norm,
        post_attention_norm: norm,
        norm_placement: NormPlacement::Pre,
        mixer: MixerSpec::LatentAttention(LatentAttentionSpec {
            query_heads: 32,
            query_rank: None,
            key_value_rank: 512,
            latent_normalization: norm,
            nope_head_dim: 128,
            rope_head_dim: 64,
            value_head_dim: 128,
            rotary_pairing: None,
            scale: 1.0,
            position: PositionEncodingSpec::None,
            query_temperature: None,
        }),
        feed_forward: FeedForwardSpec::Dense {
            intermediate_size: 128,
            activation: ActivationSpec::SwiGlu,
        },
    };
    // 32 heads * 32_768 context * (2 * (128 + 64) + 128) * 2 B = 1 GiB per row.
    let expanded = latent_expansion_workspace_bytes(slice::from_ref(&layer), 1, 512, 32_768)?;
    assert_eq!(expanded, 1 << 30);

    // A short follow-up stays absorbed and allocates no expanded K/V workspace.
    let absorbed = latent_expansion_workspace_bytes(slice::from_ref(&layer), 1, 20, 32_768)?;
    assert_eq!(absorbed, 0);
    Ok(())
}
