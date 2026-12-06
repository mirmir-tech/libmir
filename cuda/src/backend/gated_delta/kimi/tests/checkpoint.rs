//! A checkpoint armed inside a prefill pass: the pass takes the ragged path,
//! stages the convolution history and the state at the checkpoint, and its
//! outputs stay those of an unarmed pass.

use super::{Fixture, assert_close, values};
use crate::{Error, Result};

const TOKENS: usize = 6;
const BEFORE: usize = 4;

#[test]
fn staged_checkpoint_resumes_the_host_reference() -> Result<()> {
    for head_dim in [128, 32] {
        let fixture = Fixture::new(head_dim, head_dim == 128)?;
        let hidden = fixture.config.hidden_size;
        let inputs = values(TOKENS * hidden, 40, 1.0);
        let expected = fixture.expected(&inputs);
        let mut state = fixture.layer.prepare_state()?;
        state.arm_checkpoint(BEFORE);
        assert_close(&fixture.run(&mut state, &inputs)?, &expected);
        assert_eq!(state.offset(), TOKENS);
        let staged = state
            .take_staged_checkpoint()
            .ok_or(Error::InvalidExecutionPlan("the pass staged no checkpoint"))?;
        let mut restored = fixture.layer.prepare_state()?;
        restored.restore(&staged)?;
        assert_eq!(restored.offset(), BEFORE);
        let mut resumed = Vec::new();
        for token in BEFORE..TOKENS {
            resumed.extend(fixture.run(&mut restored, &inputs[token * hidden..][..hidden])?);
        }
        assert_close(&resumed, &expected[BEFORE * hidden..]);
    }
    Ok(())
}
