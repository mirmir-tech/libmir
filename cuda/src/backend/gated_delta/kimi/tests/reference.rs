//! Kimi Delta Attention in FP32 on the host, as Kimi Linear's
//! `KimiDeltaAttention` defines it, from zero state over one sequence.

use super::super::KimiDeltaLayerConfig;

/// Row-major `[output, input]` weights and the layer's constants.
pub(super) struct Weights {
    pub query: Vec<f32>,
    pub key: Vec<f32>,
    pub value: Vec<f32>,
    pub output: Vec<f32>,
    pub decay_down: Vec<f32>,
    pub decay_up: Vec<f32>,
    pub beta: Vec<f32>,
    pub gate_down: Vec<f32>,
    pub gate_up: Vec<f32>,
    /// `[3 · width, kernel]`: query, key and value channels.
    pub convolution: Vec<f32>,
    pub norm: Vec<f32>,
    pub a_log: Vec<f32>,
    pub dt_bias: Vec<f32>,
}

fn project(weight: &[f32], input: &[f32]) -> Vec<f32> {
    weight
        .chunks(input.len())
        .map(|row| row.iter().zip(input).map(|(w, x)| w * x).sum())
        .collect()
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

fn count(value: usize) -> f32 {
    f32::from(u16::try_from(value).unwrap_or(u16::MAX))
}

/// `[width]` rows scaled to unit RMS (`epsilon` under the mean square) per
/// `dim` head, times `scale`.
fn unit(values: &[f32], dim: usize, scale: f32, epsilon: f32) -> Vec<f32> {
    values
        .chunks(dim)
        .flat_map(|head| {
            let mean = head.iter().map(|v| v * v).sum::<f32>() / count(dim);
            let inverse = (mean + epsilon).sqrt().recip();
            head.iter().map(move |v| v * inverse * scale)
        })
        .collect()
}

/// The layer's `[tokens, hidden]` outputs for `[tokens, hidden]` inputs.
pub(super) fn forward(config: KimiDeltaLayerConfig, weights: &Weights, inputs: &[f32]) -> Vec<f32> {
    let (heads, dim) = (config.heads, config.head_dim);
    let width = heads * dim;
    let kernel = config.convolution_kernel_size;
    let tokens: Vec<&[f32]> = inputs.chunks(config.hidden_size).collect();
    let mixed: Vec<Vec<f32>> = tokens
        .iter()
        .map(|x| [&weights.query, &weights.key, &weights.value].map(|w| project(w, x)).concat())
        .collect();
    let mut state = vec![0.0_f32; heads * dim * dim];
    let mut outputs = Vec::with_capacity(inputs.len());
    for (time, x) in tokens.iter().enumerate() {
        let convolved: Vec<f32> = (0..3 * width)
            .map(|channel| {
                let sum = (0..kernel)
                    .filter_map(|tap| {
                        (time + tap + 1).checked_sub(kernel).map(|source| {
                            weights.convolution[channel * kernel + tap] * mixed[source][channel]
                        })
                    })
                    .sum::<f32>();
                sum * sigmoid(sum)
            })
            .collect();
        let scale = count(dim).sqrt().recip();
        // Queries and keys normalize at 1e-6, the output at the model's epsilon.
        let query = unit(&convolved[..width], dim, scale * scale, 1.0e-6);
        let key = unit(&convolved[width..2 * width], dim, scale, 1.0e-6);
        let value = &convolved[2 * width..];
        let decay = project(&weights.decay_up, &project(&weights.decay_down, x));
        let beta = project(&weights.beta, x);
        let gate = project(&weights.gate_up, &project(&weights.gate_down, x));
        let mut recurrent = vec![0.0_f32; width];
        for head in 0..heads {
            let update = sigmoid(beta[head]);
            let channels = head * dim..(head + 1) * dim;
            let decays: Vec<f32> = channels
                .clone()
                .map(|c| {
                    let parameter = decay[c] + weights.dt_bias[c];
                    let softplus = parameter.max(0.0) + (-parameter.abs()).exp().ln_1p();
                    (-weights.a_log[head].exp() * softplus).exp()
                })
                .collect();
            let (keys, queries) = (&key[channels.clone()], &query[channels]);
            for column in 0..dim {
                let row = &mut state[(head * dim + column) * dim..][..dim];
                row.iter_mut().zip(&decays).for_each(|(s, d)| *s *= d);
                let projection = row.iter().zip(keys).map(|(s, k)| s * k).sum::<f32>();
                let delta = (value[head * dim + column] - projection) * update;
                row.iter_mut().zip(keys).for_each(|(s, k)| *s += k * delta);
                recurrent[head * dim + column] = row.iter().zip(queries).map(|(s, q)| s * q).sum();
            }
        }
        let gated = unit(&recurrent, dim, 1.0, config.rms_norm_epsilon)
            .chunks(dim)
            .flat_map(|head| head.iter().zip(&weights.norm).map(|(o, w)| o * w).collect::<Vec<_>>())
            .zip(&gate)
            .map(|(o, g)| o * sigmoid(*g))
            .collect::<Vec<_>>();
        outputs.extend(project(&weights.output, &gated));
    }
    outputs
}
