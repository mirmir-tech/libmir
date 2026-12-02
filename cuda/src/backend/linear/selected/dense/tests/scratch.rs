//! Selected-expert plans of one shape share their buffers: layers run one
//! after another, so a model with many expert layers keeps one set per shape,
//! and no layer may see what another left in it.

use mircuda::bf16;

use super::{
    super::{DenseExpertWeights, SelectedDenseMoeBf16},
    HIDDEN, INTERMEDIATE, SELECTED, allocate, copy, read, weights,
};
use crate::{CudaBackend, CudaConfig, Result, kernels::DenseGatedActivation};

/// Tokens of a prefill chunk, on the expert-major tensor-core path.
const TOKENS: usize = 64;

fn plan(
    backend: &CudaBackend,
    weights: &DenseExpertWeights,
    tokens: usize,
) -> Result<SelectedDenseMoeBf16> {
    SelectedDenseMoeBf16::new(backend, tokens, SELECTED, weights, DenseGatedActivation::SILU)
}

/// One layer's output for `input`, every token routed to both experts.
fn run(
    backend: &CudaBackend,
    plan: &SelectedDenseMoeBf16,
    weights: &DenseExpertWeights,
    (input, count): (f32, usize),
) -> Result<Vec<bf16>> {
    let tokens = (0..count * HIDDEN)
        .map(|index| {
            let position = f32::from(u16::try_from(index % 17).unwrap_or(0));
            bf16::from_f32(input * (1.0 + position / 16.0))
        })
        .collect::<Vec<_>>();
    let input = copy(backend, &tokens)?;
    let selected = copy(backend, &[0_u32, 1].repeat(count))?;
    let routing = copy(backend, &[bf16::from_f32(0.25), bf16::from_f32(0.75)].repeat(count))?;
    let mut intermediate = allocate(backend, count * SELECTED * INTERMEDIATE)?;
    let mut output = allocate(backend, count * HIDDEN)?;
    plan.execute(&input, &selected, &routing, weights, &mut intermediate, &mut output)?;
    read(backend, &output)
}

#[test]
fn plans_of_one_shape_share_their_scratch() -> Result<()> {
    let backend = CudaBackend::new(CudaConfig::default())?;
    let (path, weights) = weights(&backend, 1.0)?;
    let make = |tokens| {
        SelectedDenseMoeBf16::new(&backend, tokens, SELECTED, &weights, DenseGatedActivation::SILU)
    };
    let (first, second, other) = (make(TOKENS)?, make(TOKENS)?, make(1)?);
    assert!(first.scratch.shares(&second.scratch));
    assert!(!first.scratch.shares(&other.scratch));
    std::fs::remove_file(path)?;
    Ok(())
}

/// Two layers with different weights alternate on one scratch, as a model's
/// expert layers do, and match each layer computed with a scratch of its own:
/// in prefill (expert-major) and in decode (one token, the down partials).
#[test]
fn layers_sharing_scratch_match_layers_alone() -> Result<()> {
    let backend = CudaBackend::new(CudaConfig::default())?;
    let (first_path, first) = weights(&backend, 1.0)?;
    let (second_path, second) = weights(&backend, -0.5)?;
    for tokens in [TOKENS, 1] {
        let (first_plan, second_plan) =
            (plan(&backend, &first, tokens)?, plan(&backend, &second, tokens)?);
        assert!(first_plan.scratch.shares(&second_plan.scratch));
        let shared = [
            run(&backend, &first_plan, &first, (1.0, tokens))?,
            run(&backend, &second_plan, &second, (-2.0, tokens))?,
            run(&backend, &first_plan, &first, (1.0, tokens))?,
        ];
        drop((first_plan, second_plan));
        let alone_second =
            run(&backend, &plan(&backend, &second, tokens)?, &second, (-2.0, tokens))?;
        let alone_first = run(&backend, &plan(&backend, &first, tokens)?, &first, (1.0, tokens))?;
        assert_ne!(alone_first, alone_second);
        assert_eq!(shared[0], alone_first);
        assert_eq!(shared[1], alone_second);
        assert_eq!(shared[2], alone_first);
    }
    std::fs::remove_file(first_path)?;
    std::fs::remove_file(second_path)?;
    Ok(())
}
