//! Layers whose heads the chunked prefill serves (32 of 128): long rows run
//! chunked, short ones serially, and decode continues from either.

use super::{Fixture, assert_close, copy_bf16, read, values};
use crate::{Result, backend::gated_delta::CudaGatedDeltaState};

#[test]
fn chunked_and_serial_rows_match_the_host_reference() -> Result<()> {
    let fixture = Fixture::with_heads(32, 128, true)?;
    let hidden = fixture.config.hidden_size;
    let counts = [130, 20, 70];
    let prompts: Vec<Vec<f32>> = counts
        .iter()
        .zip(40..)
        .map(|(count, seed)| values((count + 1) * hidden, seed, 1.0))
        .collect();
    let expected: Vec<Vec<f32>> = prompts.iter().map(|prompt| fixture.expected(prompt)).collect();
    let backend = &fixture.backend;
    let allocate = |elements| backend.inner.pool.allocate(&backend.inner.stream, elements);
    let mut states = [
        fixture.layer.prepare_state()?,
        fixture.layer.prepare_state()?,
        fixture.layer.prepare_state()?,
    ];

    // Three prefill rows in one launch of 256 tokens.
    let mut packed = Vec::new();
    for (prompt, count) in prompts.iter().zip(counts) {
        packed.extend_from_slice(&prompt[..count * hidden]);
    }
    packed.resize(256 * hidden, 0.0);
    let input = copy_bf16(backend, &packed)?;
    let mut output = allocate(256 * hidden)?;
    let [one, two, three] = &mut states;
    fixture.layer.prepare(256)?.execute_ragged(
        &input,
        &mut [one, two, three],
        &counts,
        &mut output,
    )?;
    let outputs = read(backend, &output)?;
    let mut offset = 0;
    for (expected, count) in expected.iter().zip(counts) {
        assert_close(&outputs[offset * hidden..][..count * hidden], &expected[..count * hidden]);
        offset += count;
    }

    // Each row's next token, from the state either path left.
    for ((state, prompt), (expected, count)) in
        states.iter_mut().zip(&prompts).zip(expected.iter().zip(counts))
    {
        let input = copy_bf16(backend, &prompt[count * hidden..])?;
        let mut output = allocate(hidden)?;
        fixture.layer.prepare(1)?.execute(&input, state, &mut output)?;
        assert_close(&read(backend, &output)?, &expected[count * hidden..]);
    }
    assert_eq!(states.each_ref().map(CudaGatedDeltaState::offset), [131, 21, 71]);

    // One whole prompt in a launch of its own length.
    let mut state = fixture.layer.prepare_state()?;
    let prompt = &prompts[0][..130 * hidden];
    let mut output = allocate(prompt.len())?;
    fixture
        .layer
        .prepare(130)?
        .execute(&copy_bf16(backend, prompt)?, &mut state, &mut output)?;
    assert_close(&read(backend, &output)?, &expected[0][..130 * hidden]);
    Ok(())
}
