//! Several sequences in one launch: ragged prefill rows, then packed decode
//! rows over the shared batch states.

use super::{Fixture, assert_close, copy_bf16, read, values};
use crate::{Result, backend::gated_delta::CudaGatedDeltaState};

/// For heads split and normalized in the convolution (128) and after it
/// (32).
#[test]
fn ragged_prefill_and_packed_decode_match_the_host_reference() -> Result<()> {
    for head_dim in [128, 32] {
        rows(&Fixture::new(head_dim, head_dim == 32)?)?;
    }
    Ok(())
}

fn rows(fixture: &Fixture) -> Result<()> {
    let hidden = fixture.config.hidden_size;
    let first = values(5 * hidden, 30, 1.0);
    let second = values(3 * hidden, 31, 1.0);
    let (expected_first, expected_second) = (fixture.expected(&first), fixture.expected(&second));
    let backend = &fixture.backend;
    let allocate = |elements| backend.inner.pool.allocate(&backend.inner.stream, elements);
    let mut states = [fixture.layer.prepare_state()?, fixture.layer.prepare_state()?];

    // Prefill rows of four and two tokens; the launch holds eight.
    let mut prompt = first[..4 * hidden].to_vec();
    prompt.extend_from_slice(&second[..2 * hidden]);
    prompt.resize(8 * hidden, 0.0);
    let input = copy_bf16(backend, &prompt)?;
    let mut output = allocate(8 * hidden)?;
    let [one, two] = &mut states;
    fixture
        .layer
        .prepare(8)?
        .execute_ragged(&input, &mut [one, two], &[4, 2], &mut output)?;
    let outputs = read(backend, &output)?;
    assert_close(&outputs[..4 * hidden], &expected_first[..4 * hidden]);
    assert_close(&outputs[4 * hidden..6 * hidden], &expected_second[..2 * hidden]);

    // Both rows decode their next token together over packed states.
    let mut step = first[4 * hidden..5 * hidden].to_vec();
    step.extend_from_slice(&second[2 * hidden..3 * hidden]);
    let input = copy_bf16(backend, &step)?;
    let mut output = allocate(2 * hidden)?;
    let mut execution = fixture.layer.prepare(2)?;
    let [one, two] = &mut states;
    let mut rows = [one, two];
    execution.prepare_packed(&input, &rows, &output)?;
    execution.execute_prepared_packed(&input, &mut output)?;
    execution.commit_packed(&mut rows)?;
    let outputs = read(backend, &output)?;
    assert_close(&outputs[..hidden], &expected_first[4 * hidden..]);
    assert_close(&outputs[hidden..], &expected_second[2 * hidden..]);
    assert_eq!(states.each_ref().map(CudaGatedDeltaState::offset), [5, 3]);
    Ok(())
}
