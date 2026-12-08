//! Kimi Delta Attention's bindings: its own tensors and the query, key,
//! value and output projections it shares with softmax attention.

use super::{attention, linear};
use crate::{
    error::Result,
    weights::binding::{
        AttentionProjectionRole, LinearAttentionTensorRole as Role, TensorBinding,
        WeightBindingPlan, slot::LayerSlot,
    },
};

#[derive(Debug, Clone, Copy)]
pub struct KimiDeltaBindings<'a> {
    pub query: &'a TensorBinding,
    pub key: &'a TensorBinding,
    pub value: &'a TensorBinding,
    pub output: &'a TensorBinding,
    pub query_convolution: &'a TensorBinding,
    pub key_convolution: &'a TensorBinding,
    pub value_convolution: &'a TensorBinding,
    /// `A_log`, one per head.
    pub decay_log: &'a TensorBinding,
    /// `dt_bias`, one per key channel.
    pub time_bias: &'a TensorBinding,
    /// `f_a`, `f_b`: the low-rank decay projection.
    pub decay_down: &'a TensorBinding,
    pub decay_up: &'a TensorBinding,
    pub beta: &'a TensorBinding,
    /// `g_a`, `g_b`: the low-rank output gate projection.
    pub gate_down: &'a TensorBinding,
    pub gate_up: &'a TensorBinding,
    pub norm: &'a TensorBinding,
}

impl<'a> KimiDeltaBindings<'a> {
    pub(super) fn bindings(self) -> [&'a TensorBinding; 15] {
        [
            self.query,
            self.key,
            self.value,
            self.output,
            self.query_convolution,
            self.key_convolution,
            self.value_convolution,
            self.decay_log,
            self.time_bias,
            self.decay_down,
            self.decay_up,
            self.beta,
            self.gate_down,
            self.gate_up,
            self.norm,
        ]
    }
}

pub(super) fn bindings(plan: &WeightBindingPlan, slot: LayerSlot) -> Result<KimiDeltaBindings<'_>> {
    let own = |tensor| linear(plan, slot, tensor);
    let shared = |projection| attention(plan, slot, projection);
    Ok(KimiDeltaBindings {
        query: shared(AttentionProjectionRole::Query)?,
        key: shared(AttentionProjectionRole::Key)?,
        value: shared(AttentionProjectionRole::Value)?,
        output: shared(AttentionProjectionRole::Output)?,
        query_convolution: own(Role::QueryConvolution)?,
        key_convolution: own(Role::KeyConvolution)?,
        value_convolution: own(Role::ValueConvolution)?,
        decay_log: own(Role::DecayLog)?,
        time_bias: own(Role::TimeBias)?,
        decay_down: own(Role::DecayDown)?,
        decay_up: own(Role::DecayUp)?,
        beta: own(Role::BetaProjection)?,
        gate_down: own(Role::GateDown)?,
        gate_up: own(Role::GateUp)?,
        norm: own(Role::Norm)?,
    })
}
