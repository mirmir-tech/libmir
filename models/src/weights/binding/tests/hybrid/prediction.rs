//! Qwen3.5's `mtp` module: one decoder layer whose routed experts are
//! stacked in MLX and NVFP4 releases and stored one by one in FP8 releases.

use super::*;

fn decoder() -> Result<DecoderConfig> {
    let mut config = json!({
        "hidden_size": HIDDEN,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "vocab_size": 64,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 16,
        "shared_expert_intermediate_size": 16,
        "attn_output_gate": true,
        "layer_types": ["linear_attention", "full_attention"],
        "linear_conv_kernel_dim": 4,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 4
    });
    config["mtp_num_hidden_layers"] = json!(1);
    DecoderConfig::from_value(&config)
}

/// The decoder catalog plus a module whose experts `experts` adds.
fn catalog_with(experts: impl Fn(&mut Vec<TensorInfo>, &str)) -> TensorCatalog {
    let mut tensors = catalog().tensors;
    dense(&mut tensors, "mtp.fc.weight", &[HIDDEN, 2 * HIDDEN]);
    for name in ["norm", "pre_fc_norm_embedding", "pre_fc_norm_hidden"] {
        dense(&mut tensors, &format!("mtp.{name}.weight"), &[HIDDEN]);
    }
    let prefix = "mtp.layers.0";
    dense(&mut tensors, &format!("{prefix}.input_layernorm.weight"), &[HIDDEN]);
    dense(&mut tensors, &format!("{prefix}.post_attention_layernorm.weight"), &[HIDDEN]);
    for (name, shape) in [
        ("q_proj", [64, HIDDEN]),
        ("k_proj", [16, HIDDEN]),
        ("v_proj", [16, HIDDEN]),
        ("o_proj", [HIDDEN, HIDDEN]),
    ] {
        dense(&mut tensors, &format!("{prefix}.self_attn.{name}.weight"), &shape);
    }
    dense(&mut tensors, &format!("{prefix}.self_attn.q_norm.weight"), &[8]);
    dense(&mut tensors, &format!("{prefix}.self_attn.k_norm.weight"), &[8]);
    let mlp = format!("{prefix}.mlp");
    dense(&mut tensors, &format!("{mlp}.gate.weight"), &[8, HIDDEN]);
    dense(&mut tensors, &format!("{mlp}.shared_expert_gate.weight"), &[1, HIDDEN]);
    dense(&mut tensors, &format!("{mlp}.shared_expert.gate_proj.weight"), &[16, HIDDEN]);
    dense(&mut tensors, &format!("{mlp}.shared_expert.up_proj.weight"), &[16, HIDDEN]);
    dense(&mut tensors, &format!("{mlp}.shared_expert.down_proj.weight"), &[HIDDEN, 16]);
    experts(&mut tensors, &format!("{mlp}.experts"));
    tensors.sort_by(|left, right| left.name.cmp(&right.name));
    TensorCatalog { tensors }
}

fn stacked(tensors: &mut Vec<TensorInfo>, prefix: &str) {
    dense(tensors, &format!("{prefix}.gate_up_proj"), &[8, 32, HIDDEN]);
    dense(tensors, &format!("{prefix}.down_proj"), &[8, HIDDEN, 16]);
}

fn individual(tensors: &mut Vec<TensorInfo>, prefix: &str, count: usize) {
    for expert in 0..count {
        dense(tensors, &format!("{prefix}.{expert}.gate_proj.weight"), &[16, HIDDEN]);
        dense(tensors, &format!("{prefix}.{expert}.up_proj.weight"), &[16, HIDDEN]);
        dense(tensors, &format!("{prefix}.{expert}.down_proj.weight"), &[HIDDEN, 16]);
    }
}

/// The routed experts of the bound module, checked by `check`.
fn routed(catalog: &TensorCatalog, check: impl Fn(RoutedExpertBindings<'_>)) -> Result<()> {
    let decoder = decoder()?;
    let spec = SemanticModelSpec::discover(&decoder, catalog)?;
    assert_eq!(spec.decoder.prediction_layers.len(), 1);
    let plan = WeightBindingPlan::discover(&spec, catalog)?;
    let module = plan.mixed_prediction_layer(0)?;
    let MixedFeedForwardBindings::SharedRouted(feed_forward) = module.layer.feed_forward else {
        return Err(invalid("expected a shared-routed prediction module"));
    };
    check(feed_forward.routed);
    Ok(())
}

#[test]
fn binds_a_stacked_prediction_module() -> Result<()> {
    routed(&catalog_with(stacked), |routed| {
        assert!(matches!(routed, RoutedExpertBindings::InterleavedGateUp { .. }));
    })
}

#[test]
fn binds_a_prediction_module_with_individual_experts() -> Result<()> {
    let catalog = catalog_with(|tensors, prefix| individual(tensors, prefix, 8));
    routed(&catalog, |routed| {
        assert!(matches!(routed, RoutedExpertBindings::Individual { .. }));
        assert_eq!(routed.individual(ExpertProjectionRole::Down).len(), 8);
    })
}

#[test]
fn rejects_incomplete_or_ambiguous_prediction_experts() -> Result<()> {
    let decoder = decoder()?;
    let partial = catalog_with(|tensors, prefix| individual(tensors, prefix, 7));
    let both = catalog_with(|tensors, prefix| {
        stacked(tensors, prefix);
        individual(tensors, prefix, 8);
    });
    for catalog in [partial, both] {
        let spec = SemanticModelSpec::discover(&decoder, &catalog)?;
        let error = WeightBindingPlan::discover(&spec, &catalog)
            .err()
            .ok_or_else(|| invalid("accepted an incomplete prediction module"))?;
        assert!(error.to_string().contains("prediction module 0"), "{error}");
    }
    Ok(())
}
