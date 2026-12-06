//! The rotary part of latent attention: explicit (`YaRN`) frequencies with
//! their attention factor, and the optional per-position query temperature.

use models::semantic::{
    LatentAttentionSpec, PositionEncodingSpec, QueryTemperature, RotaryPairingSpec,
};

use crate::engine::{Array, Error, Result, Stream};

#[derive(Debug)]
struct ActiveRotation {
    /// MLX's `freqs`: the wavelength of every pair, `1 / inverse frequency`.
    wavelengths: Array,
    dimensions: i32,
    traditional: bool,
    /// `YaRN`'s factor on the rotated values.
    factor: f32,
}

#[derive(Debug)]
pub(super) struct LatentRotary {
    /// `None` when the rope part never rotates (Kimi Linear's `mla_use_nope`),
    /// its rows then attending as they are.
    rotation: Option<ActiveRotation>,
    temperature: Option<QueryTemperature>,
}

impl LatentRotary {
    #[allow(clippy::cast_possible_truncation)]
    pub(super) fn new(spec: &LatentAttentionSpec) -> Result<Self> {
        let rotation = spec.position.inverse_frequencies(spec.rope_head_dim)?;
        if rotation.is_none() && spec.position != PositionEncodingSpec::None {
            return Err(Error::InvalidModel(
                "latent attention's rotary part is unsupported".into(),
            ));
        }
        let rotation = match (rotation, spec.rotary_pairing) {
            (Some((inverse, factor)), Some(pairing)) => {
                let wavelengths =
                    inverse.iter().map(|value| value.recip() as f32).collect::<Vec<_>>();
                let count = i32::try_from(wavelengths.len())?;
                Some(ActiveRotation {
                    wavelengths: Array::from_f32(&wavelengths, &[count])?,
                    dimensions: i32::try_from(spec.rope_head_dim)?,
                    traditional: pairing == RotaryPairingSpec::Interleaved,
                    factor: factor as f32,
                })
            },
            (Some(_), None) => {
                return Err(Error::InvalidModel(
                    "rotary latent attention is missing rotary pairing".into(),
                ));
            },
            (None, _) => None,
        };
        Ok(Self {
            rotation,
            temperature: spec.query_temperature,
        })
    }

    #[cfg(test)]
    pub(super) const fn with_wavelengths(
        wavelengths: Array,
        dimensions: i32,
        traditional: bool,
        factor: f32,
    ) -> Self {
        Self {
            rotation: Some(ActiveRotation {
                wavelengths,
                dimensions,
                traditional,
                factor,
            }),
            temperature: None,
        }
    }

    /// Rotates `[.., sequence, rope]` values starting at `position`.
    pub(super) fn apply(&self, input: &Array, position: i32, stream: &Stream) -> Result<Array> {
        let Some(rotation) = self.rotation.as_ref() else {
            return Array::from_native(input.native().clone());
        };
        let input = if (rotation.factor - 1.0).abs() > f32::EPSILON {
            input.multiply_scalar(rotation.factor, stream)?
        } else {
            input.astype_like(input, stream)?
        };
        input.rope_with_frequencies(
            rotation.dimensions,
            rotation.traditional,
            &rotation.wavelengths,
            position,
            stream,
        )
    }

    /// Queries `[.., heads, sequence, width]` at their temperature.
    #[allow(clippy::cast_possible_truncation)]
    pub(super) fn temper(
        &self,
        queries: &Array,
        position: i32,
        sequence: i32,
        stream: &Stream,
    ) -> Result<Array> {
        let Some(temperature) = self.temperature else {
            return Array::from_native(queries.native().clone());
        };
        let first = usize::try_from(position)?;
        let factors = (0..usize::try_from(sequence)?)
            .map(|offset| temperature.factor(first + offset) as f32)
            .collect::<Vec<_>>();
        let factors =
            Array::from_f32(&factors, &[1, 1, sequence, 1])?.astype_like(queries, stream)?;
        queries.multiply(&factors, stream)
    }
}
