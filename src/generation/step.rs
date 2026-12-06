//! One decode step's completion: the drafts the backend verified and the
//! token chosen after them.

use std::time::Instant;

use runtime::{metrics::GenerationMetricsRecorder, sampling::Sampler};

use super::cycle::CycleRecovery;
use crate::{Result, Session, session::PendingSessionDecode};

/// The state a finished decode step updates.
pub(super) struct Step<'a> {
    pub(super) metrics: &'a mut GenerationMetricsRecorder,
    pub(super) cycle: &'a mut CycleRecovery,
    pub(super) sampler: &'a mut Sampler,
    /// The stop tokens the chosen token may not be.
    pub(super) suppressed: &'a [u32],
}

impl Step<'_> {
    /// Finishes a decode step: the verified drafts, then the chosen token,
    /// and the drafts reported for the next step.
    pub(super) fn receive(
        self,
        session: &mut Session,
        (started, pending): (Instant, PendingSessionDecode),
        history: Option<&[u32]>,
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        let output = session.finish_decode(pending)?;
        self.metrics.record_decode(started.elapsed(), output.accepted.len() + 1);
        let history = history.unwrap_or_default();
        let chosen = self
            .cycle
            .choose(self.metrics, &output, history, self.suppressed, self.sampler)?;
        let mut tokens = output.accepted;
        tokens.push(chosen);
        Ok((tokens, output.drafts))
    }
}
