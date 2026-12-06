//! Rotation of the latent attention's rope part: frequencies computed once on
//! the host (`PositionEncodingSpec::inverse_frequencies`), which the kernels
//! read per pair, or none when the part never rotates.

use mircuda::DeviceBuffer;
use models::semantic::PositionEncodingSpec;

use crate::{CudaBackend, Error, Result};

/// The rope part's rotation on the device.
#[derive(Clone, Debug)]
pub(super) struct DeviceRotary {
    /// `[rope_dim / 2]` rotary inverse frequencies.
    pub(super) inverse_frequencies: DeviceBuffer<f32>,
    /// Factor on the rotary cosine and sine.
    pub(super) scale: f32,
}

/// The rotation of `position`'s rope part, or `None` for latent attention
/// without positions (Kimi Linear's `mla_use_nope`), which attends over the
/// rope part as projected.
#[allow(clippy::cast_possible_truncation)]
pub(super) fn load(
    backend: &CudaBackend,
    position: &PositionEncodingSpec,
    rope_dim: usize,
) -> Result<Option<DeviceRotary>> {
    let Some((inverse, scale)) = position.inverse_frequencies(rope_dim)? else {
        return match position {
            PositionEncodingSpec::None => Ok(None),
            PositionEncodingSpec::Rotary(_) => Err(Error::UnsupportedDecoderLayer(
                "CUDA has no latent attention with this rotary scaling".into(),
            )),
        };
    };
    let frequencies = inverse.into_iter().map(|value| value as f32).collect::<Vec<_>>();
    let mut staging = backend.inner.context.allocate_pinned(frequencies.len())?;
    staging.copy_from_slice(&frequencies)?;
    let mut inverse_frequencies =
        backend.inner.pool.allocate(&backend.inner.stream, frequencies.len())?;
    backend.inner.stream.copy_to_device(&mut staging, &mut inverse_frequencies)?;
    Ok(Some(DeviceRotary { inverse_frequencies, scale: scale as f32 }))
}
