//! Expert banks: per-expert projections stacked into one gathered matrix,
//! and MXFP4 banks stored stacked.

use architecture::metal::IndividualBank;
use models::weights::TensorBinding;

use super::{BoundLinear, MxFp4Linear, dense, float8, nvfp4, packed_integer};
use crate::engine::{Array, Error, ModelTensors, Result, Stream};

impl BoundLinear {
    /// An expert bank stacked from per-expert projections: dense, NVFP4,
    /// compressed-tensors packed integers, or FP8 quantized again to 8-bit
    /// affine.
    pub(in crate::engine) fn load_individual_bank(
        tensors: &ModelTensors,
        bindings: &[&TensorBinding],
        stream: &Stream,
    ) -> Result<Self> {
        // The bank admission checks for the layout is the one built here.
        match IndividualBank::of(bindings) {
            Some(IndividualBank::Dense) => {
                dense::individual_bank(tensors, bindings, stream).map(Self::Dense)
            },
            Some(IndividualBank::PackedInteger) => {
                packed_integer::individual_bank(tensors, bindings, stream).map(Self::Affine)
            },
            Some(IndividualBank::NvFp4) => {
                nvfp4::individual_bank(tensors, bindings, stream).map(Self::NvFp4)
            },
            Some(IndividualBank::Float8) => {
                float8::individual_bank(tensors, bindings, stream).map(Self::Affine)
            },
            None => Err(Error::InvalidQuantization(format!(
                "per-expert projections from {} stack into no Metal expert bank",
                bindings.first().map_or("an empty bank", |binding| binding.source.as_str())
            ))),
        }
    }

    /// A gathered MXFP4 expert bank; see [`MxFp4Linear::bank`].
    pub(in crate::engine) fn mxfp4_bank(
        blocks: &Array,
        scales: Array,
        bias: Array,
        stream: &Stream,
    ) -> Result<Self> {
        MxFp4Linear::bank(blocks, scales, bias, stream).map(Self::MxFp4)
    }
}
