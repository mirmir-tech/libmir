//! Routed gated MLP over block-scaled E4M3 expert banks, all on the device.
//! Few tokens gather each assignment's expert rows; prefill groups the
//! assignments by expert and runs grouped E4M3 products with blockwise
//! scales (1x128 activations, 128x128 weights).

use models::weights::{ExpertProjectionRole, RoutedExpertBindings, TensorCatalog, TensorStorage};

use self::bank::Float8ExpertBank;
use crate::{CudaBackend, Error, Result};

mod bank;
mod routed;
mod scratch;

pub use routed::Float8RoutedMoeBf16;
pub(in crate::backend) use scratch::{Float8ExpertScratch, Float8ExpertScratchKey};

/// The `[gate | up]` and down banks of a routed gated MLP.
#[derive(Clone, Debug)]
pub struct Float8ExpertWeights {
    gate_up: Float8ExpertBank,
    down: Float8ExpertBank,
}

impl Float8ExpertWeights {
    /// Stacks per-expert E4M3 projections; other layouts are not FP8 banks.
    pub fn load(
        backend: &CudaBackend,
        catalog: &TensorCatalog,
        bindings: RoutedExpertBindings<'_>,
        (experts, hidden, intermediate): (usize, usize, usize),
    ) -> Result<Self> {
        let RoutedExpertBindings::Individual { .. } = bindings else {
            return Err(Error::UnsupportedDecoderLayer(
                "CUDA FP8 experts require per-expert checkpoint tensors".into(),
            ));
        };
        let part = |projection| {
            let tensors = bindings.individual(projection);
            if tensors.len() == experts {
                Ok(tensors)
            } else {
                Err(Error::UnsupportedDecoderLayer(format!(
                    "CUDA FP8 experts bind {} of {experts} {projection:?} projections",
                    tensors.len()
                )))
            }
        };
        let gate_up = [part(ExpertProjectionRole::Gate)?, part(ExpertProjectionRole::Up)?];
        Ok(Self {
            gate_up: Float8ExpertBank::load(backend, catalog, &gate_up, intermediate, hidden)?,
            down: Float8ExpertBank::load(
                backend,
                catalog,
                &[part(ExpertProjectionRole::Down)?],
                hidden,
                intermediate,
            )?,
        })
    }

    /// Whether every projection of `bindings` is FP8 storage.
    #[must_use]
    pub fn binds(bindings: RoutedExpertBindings<'_>) -> bool {
        let RoutedExpertBindings::Individual { .. } = bindings else {
            return false;
        };
        [ExpertProjectionRole::Gate, ExpertProjectionRole::Up, ExpertProjectionRole::Down]
            .into_iter()
            .all(|projection| {
                let tensors = bindings.individual(projection);
                !tensors.is_empty()
                    && tensors
                        .iter()
                        .all(|binding| matches!(binding.storage, TensorStorage::Float8 { .. }))
            })
    }

    fn experts(&self) -> usize {
        self.gate_up.experts
    }

    fn hidden(&self) -> usize {
        self.down.output_features
    }

    fn intermediate(&self) -> usize {
        self.down.input_features
    }
}
