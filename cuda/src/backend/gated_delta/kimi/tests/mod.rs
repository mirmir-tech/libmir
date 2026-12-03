//! The Kimi Delta Attention layer against its FP32 host definition: whole
//! prefill, prefill then decode, ragged prefill rows and packed decode rows.

mod checkpoint;
mod chunked;
mod load;
mod reference;
mod rows;

use mircuda::{DeviceBuffer, DeviceElement, bf16};

use super::{
    CudaKimiDeltaLayer, KimiDeltaLayerConfig,
    weights::{KimiDeltaLayerWeights, KimiDeltaProjections},
};
use crate::{
    CudaBackend, CudaConfig, CudaTensor, Result,
    backend::{
        gated_delta::{CudaGatedDeltaState, layer::weights::next_layer_identity},
        linear::CheckpointProjectionWeight,
    },
};

/// Deterministic values in `[-scale, scale)`, rounded through BF16.
fn values(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = f32::from(u16::try_from(state >> 48).unwrap_or(0)) / 32_768.0 - 1.0;
            bf16::from_f32(unit * scale).to_f32()
        })
        .collect()
}

fn copy<T: DeviceElement + Copy>(backend: &CudaBackend, values: &[T]) -> Result<DeviceBuffer<T>> {
    let mut host = backend.inner.context.allocate_pinned(values.len())?;
    host.copy_from_slice(values)?;
    let mut device = backend.inner.pool.allocate(&backend.inner.stream, values.len())?;
    backend.inner.stream.copy_to_device(&mut host, &mut device)?;
    backend.inner.stream.synchronize()?;
    Ok(device)
}

fn copy_bf16(backend: &CudaBackend, values: &[f32]) -> Result<DeviceBuffer<bf16>> {
    copy(backend, &values.iter().copied().map(bf16::from_f32).collect::<Vec<_>>())
}

fn read(backend: &CudaBackend, device: &DeviceBuffer<bf16>) -> Result<Vec<f32>> {
    let mut host = backend.inner.context.allocate_pinned::<bf16>(device.len())?;
    backend.inner.stream.copy_to_host(device, &mut host)?;
    backend.inner.stream.synchronize()?;
    Ok(host.to_vec()?.into_iter().map(bf16::to_f32).collect())
}

struct Fixture {
    backend: CudaBackend,
    config: KimiDeltaLayerConfig,
    host: reference::Weights,
    layer: CudaKimiDeltaLayer,
}

impl Fixture {
    /// Two heads of `head_dim`; `stacked` projects queries, keys and values
    /// in one GEMM, otherwise separately.
    fn new(head_dim: usize, stacked: bool) -> Result<Self> {
        Self::with_heads(2, head_dim, stacked)
    }

    fn with_heads(heads: usize, head_dim: usize, stacked: bool) -> Result<Self> {
        let backend = CudaBackend::new(CudaConfig::default())?;
        let config = KimiDeltaLayerConfig {
            hidden_size: 64,
            heads,
            head_dim,
            convolution_kernel_size: 4,
            gate_rank: 16,
            // Unlike the queries' and keys' 1e-6, so a swap shows.
            rms_norm_epsilon: 1.0e-2,
        };
        let (hidden, width, rank) = (64, heads * head_dim, 16);
        let host = reference::Weights {
            query: values(width * hidden, 1, 0.25),
            key: values(width * hidden, 2, 0.25),
            value: values(width * hidden, 3, 0.25),
            output: values(hidden * width, 4, 0.2),
            decay_down: values(rank * hidden, 5, 0.25),
            decay_up: values(width * rank, 6, 0.5),
            beta: values(heads * hidden, 7, 0.25),
            gate_down: values(rank * hidden, 8, 0.25),
            gate_up: values(width * rank, 9, 0.5),
            convolution: values(3 * width * 4, 10, 0.6),
            norm: values(head_dim, 11, 0.5).iter().map(|v| 1.0 + v).collect(),
            a_log: values(heads, 12, 1.0),
            dt_bias: values(width, 13, 1.0),
        };
        let dense = |name: &str, rows: usize, columns: usize, values: &[f32]| -> Result<_> {
            Ok(CheckpointProjectionWeight::Dense(CudaTensor::from_bf16(
                name.into(),
                vec![rows, columns],
                copy_bf16(&backend, values)?,
            )))
        };
        let projections = if stacked {
            let rows = [host.query.as_slice(), &host.key, &host.value].concat();
            KimiDeltaProjections::Stacked(Box::new(dense("qkv", 3 * width, hidden, &rows)?))
        } else {
            KimiDeltaProjections::Separate(Box::new([
                dense("q", width, hidden, &host.query)?,
                dense("k", width, hidden, &host.key)?,
                dense("v", width, hidden, &host.value)?,
            ]))
        };
        let weights = KimiDeltaLayerWeights {
            projections,
            output: dense("o", hidden, width, &host.output)?,
            decay_down: dense("f_a", rank, hidden, &host.decay_down)?,
            decay_up: dense("f_b", width, rank, &host.decay_up)?,
            beta: dense("b", heads, hidden, &host.beta)?,
            gate_down: dense("g_a", rank, hidden, &host.gate_down)?,
            gate_up: dense("g_b", width, rank, &host.gate_up)?,
            convolution: copy_bf16(&backend, &host.convolution)?,
            norm: copy_bf16(&backend, &host.norm)?,
            a_log: copy(&backend, &host.a_log)?,
            dt_bias: copy(&backend, &host.dt_bias)?,
            identity: next_layer_identity(),
        };
        let layer = CudaKimiDeltaLayer {
            backend: backend.clone(),
            config,
            weights,
        };
        Ok(Self { backend, config, host, layer })
    }

    /// `[tokens, hidden]` outputs of one launch over `inputs`.
    fn run(&self, state: &mut CudaGatedDeltaState, inputs: &[f32]) -> Result<Vec<f32>> {
        let tokens = inputs.len() / self.config.hidden_size;
        let input = copy_bf16(&self.backend, inputs)?;
        let mut output =
            self.backend.inner.pool.allocate(&self.backend.inner.stream, inputs.len())?;
        self.layer.prepare(tokens)?.execute(&input, state, &mut output)?;
        read(&self.backend, &output)
    }

    fn expected(&self, inputs: &[f32]) -> Vec<f32> {
        reference::forward(self.config, &self.host, inputs)
    }
}

/// Within 3% of the expected amplitude, as BF16 stages round.
fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    let amplitude = expected.iter().fold(0.0_f32, |max, value| max.max(value.abs()));
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!((a - e).abs() <= amplitude.mul_add(0.03, 1.0e-3), "{index}: {a} != {e}");
    }
}

/// A prompt prefilled whole, and prefilled in part then decoded token by
/// token, match the host layer; 32-wide heads split and normalize after the
/// convolution, 128-wide ones in it.
#[test]
fn layer_matches_the_host_reference_in_prefill_and_decode() -> Result<()> {
    for (head_dim, stacked) in [(32, false), (128, true)] {
        let fixture = Fixture::new(head_dim, stacked)?;
        let hidden = fixture.config.hidden_size;
        let inputs = values(6 * hidden, 20, 1.0);
        let expected = fixture.expected(&inputs);
        let mut state = fixture.layer.prepare_state()?;
        assert_close(&fixture.run(&mut state, &inputs)?, &expected);
        assert_eq!(state.offset(), 6);
        let mut state = fixture.layer.prepare_state()?;
        let mut outputs = fixture.run(&mut state, &inputs[..4 * hidden])?;
        for token in 4..6 {
            outputs.extend(fixture.run(&mut state, &inputs[token * hidden..][..hidden])?);
        }
        assert_close(&outputs, &expected);
    }
    Ok(())
}
