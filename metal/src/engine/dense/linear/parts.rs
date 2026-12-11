//! A dense projection's arrays, for consumers that build their own graph.

use super::DenseLinear;
use crate::engine::{Array, Error, Result, Stream};

impl DenseLinear {
    /// The `[output, input]` weight, for consumers that read it directly.
    pub(in crate::engine) fn weight(&self, stream: &Stream) -> Result<Array> {
        if self.bias.is_some() || self.clipping.is_some() {
            return Err(Error::InvalidModel(
                "a biased or clipped projection has no plain weight".into(),
            ));
        }
        self.transposed_weight.transpose(&[1, 0], stream)
    }

    /// The `[input, output]` weight and the bias a compiled graph multiplies
    /// by, or `None` for a clipped projection, whose clamps it would skip.
    pub(in crate::engine) fn graph_parts(&self) -> Option<(mirtal::Array, Option<mirtal::Array>)> {
        self.clipping.is_none().then(|| {
            (
                self.transposed_weight.native().clone(),
                self.bias.as_ref().map(|bias| bias.native().clone()),
            )
        })
    }
}
