use std::{collections::VecDeque, time::Instant};

use models::generation::GenerationToken;
use runtime::{metrics::GenerationMetricsRecorder, sampling::Sampler};

use crate::{CancellationToken, Model, ProgressEvent, Result};

mod constraints;
mod cycle;
mod input;
mod minimum;
mod output;
mod request;
mod sampling;
mod speculation;
mod step;
mod telemetry;
mod tools;

use cycle::CycleRecovery;
use input::PreparedGeneration;
use minimum::MinimumTokens;
pub use output::GenerationOutput;
use output::{append_delta, finalize_output, finish_metrics, should_stop};
pub use request::{GenerationRequest, ReasoningCyclePolicy, ResponseFormat, ToolConstraints};
use sampling::{choose_prefill, request_sampling, sampler_config};
use speculation::draft_bounds;
use step::Step;
use telemetry::record_publish;

impl Model {
    /// Generates and streams a complete normalized response.
    pub fn generate(
        &self,
        request: &GenerationRequest,
        progress: &mut dyn FnMut(ProgressEvent),
        token: &mut dyn FnMut(GenerationToken),
    ) -> Result<GenerationOutput> {
        self.generate_cancellable(request, progress, token, &CancellationToken::default())
    }

    /// Generates like [`Model::generate`], stopping when `cancellation` is
    /// signalled. Text prefill observes cache waits and scheduler boundaries;
    /// Metal also yields between evaluated prefill graphs before retiring rows.
    pub fn generate_cancellable(
        &self,
        request: &GenerationRequest,
        progress: &mut dyn FnMut(ProgressEvent),
        token: &mut dyn FnMut(GenerationToken),
        cancellation: &CancellationToken,
    ) -> Result<GenerationOutput> {
        self.generate_inner(request, None, progress, token, cancellation)
    }

    /// Generates from one encoded image using the vision architecture declared
    /// by the loaded checkpoint. Image prefill currently observes cancellation
    /// before and after the complete prefill, then between decode steps.
    pub fn generate_image_cancellable(
        &self,
        request: &GenerationRequest,
        encoded_image: &[u8],
        progress: &mut dyn FnMut(ProgressEvent),
        token: &mut dyn FnMut(GenerationToken),
        cancellation: &CancellationToken,
    ) -> Result<GenerationOutput> {
        self.generate_inner(request, Some(encoded_image), progress, token, cancellation)
    }

    // One loop drives prefill, decode, streaming and stops; splitting it
    // would thread a dozen locals through helpers.
    #[allow(clippy::too_many_lines)]
    fn generate_inner(
        &self,
        request: &GenerationRequest,
        encoded_image: Option<&[u8]>,
        progress: &mut dyn FnMut(ProgressEvent),
        token: &mut dyn FnMut(GenerationToken),
        cancellation: &CancellationToken,
    ) -> Result<GenerationOutput> {
        cancellation.check()?;
        request.validate()?;
        let mut metrics = GenerationMetricsRecorder::new();
        let descriptor = self.descriptor();
        let settings = descriptor.resolve_generation(request.sampling_options())?;
        let prepared =
            PreparedGeneration::new(self, request, settings, encoded_image, &mut metrics)?;
        let prompt_tokens = prepared.token_ids().len();
        let output_setup_started = Instant::now();
        let tokenizer = descriptor.tokenizer();
        let stop_token_ids = tokenizer.stop_token_ids();
        let (mut stream, vocab_size) = output::prepare(descriptor, &prepared, request)?;
        let output_setup = output_setup_started.elapsed();
        let sampler_started = Instant::now();
        let mut sampler = Sampler::new(sampler_config(settings, request.seed, vocab_size))?;
        let sampler_setup = sampler_started.elapsed();
        let session_started = Instant::now();
        let mut session = self.session();
        let mut constraints =
            constraints::OutputConstraint::prepare(self, request, &prepared, settings)?;
        let minimum = MinimumTokens::new(settings.min_tokens, &stop_token_ids, vocab_size);
        let sampling = request_sampling(self, settings, vocab_size, &mut sampler);
        let sampling = constraints::sampling(&mut constraints, sampling)?;
        let harmony_exit = reasoning_exit(request, descriptor, constraints.as_ref())?;
        // Recovery follows the request's own policy, not the minimum's mask.
        let mut cycle =
            CycleRecovery::new(settings, request.seed, vocab_size, &sampling, harmony_exit)?;
        let sampling = minimum.sampling(sampling, 0);
        metrics.record_setup_stages(output_setup, sampler_setup, session_started.elapsed());
        let prefill = prepared.prefill(
            &mut session,
            settings.max_tokens,
            sampling.clone(),
            cancellation,
            progress,
            &mut metrics,
        )?;
        let first_started = Instant::now();
        let mut published = false;
        let mut history = sampling.requires_history().then(|| prepared.token_ids().to_vec());
        let mut next = choose_prefill(
            &prefill,
            history.as_deref(),
            minimum.suppressed(0),
            &mut sampler,
            &mut metrics,
        )?;
        let mut token_ids = Vec::with_capacity(settings.max_tokens);
        // Verified speculative drafts and the prediction after them, in order;
        // the backend has processed all but the last.
        let mut ahead = VecDeque::new();
        // Drafts the backend reported for the next step, for the grammar to
        // mask.
        let mut drafts = Vec::new();
        let (mut text, mut reasoning, mut tool_calls) =
            (String::new(), String::new(), prepared.initial_tool_calls());
        let mut finish_reason = "max_tokens";
        while token_ids.len() < settings.max_tokens {
            cancellation.check()?;
            next = constraints::transition_stop(constraints.as_ref(), next, &stop_token_ids);
            let delta = stream.step(next, constraints.as_ref())?;
            let constrained_stop =
                constraints::advance_generation(&mut constraints, next, &mut cycle)?;
            token_ids.push(next);
            if let Some(history) = history.as_mut() {
                history.push(next);
            }
            if let Some(delta) = delta.as_ref() {
                append_delta(delta, &mut text, &mut reasoning, &mut tool_calls);
            }
            let stopped =
                constrained_stop || should_stop(settings, token_ids.len(), next, &stop_token_ids);
            if stopped {
                finish_reason = "stop";
            }
            let finished = stopped || token_ids.len() == settings.max_tokens;
            let pending = if finished || !ahead.is_empty() {
                None
            } else {
                cycle.observe(prepared.token_ids(), &token_ids);
                let started = Instant::now();
                let sampling = request_sampling(self, settings, vocab_size, &mut sampler);
                let sampling = cycle.sampling(sampling);
                let sampling = constraints::sampling(&mut constraints, sampling)?;
                let sampling = minimum.sampling(sampling, token_ids.len());
                // Draft masks follow the grammar alone, so nothing runs ahead
                // while the minimum holds the stop tokens back.
                let bounds = if minimum.suppressed(token_ids.len()).is_empty() {
                    draft_bounds(
                        constraints.as_mut(),
                        &cycle,
                        &sampling,
                        &stop_token_ids,
                        &drafts,
                        settings.max_tokens - token_ids.len(),
                    )?
                } else {
                    None
                };
                Some((started, session.start_decode(next, sampling, bounds)?))
            };
            if token_ids.len() == 1 {
                progress(ProgressEvent::decode_tokens(0, settings.max_tokens));
            }
            progress(ProgressEvent::decode_tokens(token_ids.len(), settings.max_tokens));
            if let Some(delta) = delta {
                token(delta);
                record_publish(&mut metrics, first_started, token_ids.len(), &mut published);
            }
            if finished {
                break;
            }
            if let Some(pending) = pending {
                let step = Step {
                    metrics: &mut metrics,
                    cycle: &mut cycle,
                    sampler: &mut sampler,
                    suppressed: minimum.suppressed(token_ids.len()),
                };
                let (tokens, next_drafts) =
                    step.receive(&mut session, pending, history.as_deref())?;
                ahead.extend(tokens);
                drafts = next_drafts;
            }
            let Some(token) = ahead.pop_front() else {
                break;
            };
            next = token;
        }
        stream.finish_into(&mut text, &mut reasoning, &mut tool_calls, token)?;
        let tool_calls =
            constraints::normalize(constraints.as_mut(), &tool_calls, &request.conversation)?;
        constraints::validate_content(constraints.as_mut(), &text)?;
        let metrics = finish_metrics(&mut metrics, token_ids.len(), &session);
        Ok(finalize_output(
            text, reasoning, tool_calls, token_ids, prompt_tokens, finish_reason, metrics,
        ))
    }
}

fn reasoning_exit(
    request: &GenerationRequest,
    descriptor: &crate::ModelDescriptor,
    constraint: Option<&constraints::OutputConstraint>,
) -> Result<Option<(usize, Vec<u32>)>> {
    if let Some(exit) = constraint.and_then(|c| c.reasoning_exit(request)) {
        return Ok(Some(exit));
    }
    let ReasoningCyclePolicy::ExitReasoning { min_tokens } = request.reasoning_cycle else {
        return Ok(None);
    };
    if descriptor.metadata().model_type.as_deref() != Some("gpt_oss") {
        return Ok(None);
    }
    Ok(descriptor
        .tokenizer()
        .harmony_reasoning_exit_tokens()?
        .map(|tokens| (min_tokens, tokens)))
}

#[cfg(test)]
mod tests;
