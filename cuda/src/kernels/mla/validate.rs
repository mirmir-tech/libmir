//! Launch checks of the latent attention pipeline.

use mircuda::{DeviceBuffer, bf16};

use super::{
    LatentAbsorption, LatentAttention, LatentAttentionInputs, LatentAttentionLayer, LatentCacheView,
};
use crate::{
    Error, Result,
    kernels::geometry::{product, require},
};

impl LatentAttention {
    pub(super) fn validate(
        &self,
        tokens: usize,
        absorption: &LatentAbsorption,
        layer: &LatentAttentionLayer<'_>,
        cache: &LatentCacheView<'_>,
        inputs: &LatentAttentionInputs<'_>,
        output: &DeviceBuffer<bf16>,
    ) -> Result<()> {
        let spec = self.spec;
        // The semantic spec validates the window and beta; the kernels have
        // no position offset.
        let temperature = layer.temperature.is_none_or(|temperature| temperature.offset == 0);
        if tokens == 0
            || tokens > spec.max_queries
            || !layer.softmax_scale.is_finite()
            || !temperature
        {
            return Err(Error::InvalidPagedKv("invalid latent attention launch"));
        }
        let rows = product(tokens, spec.heads)?;
        require(
            "latent query",
            product(rows, spec.nope_dim + spec.rope_dim)?,
            inputs.query.len(),
        )?;
        require("latent input", product(tokens, spec.row_width())?, inputs.latent.len())?;
        require("latent positions", tokens, inputs.positions.len())?;
        require("latent slot mapping", tokens, inputs.slot_mapping.len())?;
        require("latent query sequences", tokens, inputs.query_sequences.len())?;
        require("latent norm", spec.latent_rank, layer.latent_norm.len())?;
        absorption.check(&layer.up)?;
        let (key, value) = absorption.weight_lengths()?;
        require("latent key up-projection", key, layer.up.key().len())?;
        require("latent value up-projection", value, layer.up.value().len())?;
        match (spec.rotary_pairing, layer.rotary) {
            (Some(_), Some(rotary)) => require(
                "latent rotary frequencies",
                spec.rope_dim / 2,
                rotary.inverse_frequencies.len(),
            )?,
            (None, None) => {},
            _ => return Err(Error::InvalidPagedKv("latent rotation differs from its kernels")),
        }
        if cache.table_stride == 0 {
            return Err(Error::InvalidPagedKv("latent block tables have no columns"));
        }
        require("latent block tables", cache.table_stride, cache.block_tables.len())?;
        require("latent pages", self.spec.page_bytes(1)?, cache.pages.len())?;
        require("latent output", product(tokens, spec.heads * spec.value_dim)?, output.len())
    }
}
