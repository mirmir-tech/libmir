use serde::{Deserialize, Serialize};

mod per_layer;

pub use per_layer::{PerLayerEmbeddingRole, PerLayerInputRole};

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "scope", rename_all = "snake_case")]
pub enum LogicalTensorRole {
    Embedding,
    FinalNorm,
    Output,
    VisionProjection,
    /// A tensor of the per-layer inputs (Gemma 4's E models).
    PerLayerEmbedding {
        tensor: PerLayerEmbeddingRole,
    },
    Layer {
        index: usize,
        tensor: LayerTensorRole,
    },
    /// A tensor of multi-token prediction module `depth`.
    Prediction {
        depth: usize,
        tensor: PredictionTensorRole,
    },
    Auxiliary {
        path: String,
    },
}

impl LogicalTensorRole {
    /// The decoder-layer role of a decoder layer's or prediction module's
    /// tensor.
    #[must_use]
    pub const fn layer_tensor(&self) -> Option<&LayerTensorRole> {
        match self {
            Self::Layer { tensor, .. }
            | Self::Prediction {
                tensor: PredictionTensorRole::Layer { tensor },
                ..
            } => Some(tensor),
            _ => None,
        }
    }
}

/// Tensors of one multi-token prediction module.
///
/// The fusion of the next token's embedding with the decoder's last hidden
/// state, then an attention block and a routed block with decoder-layer
/// roles, then the output norm before the shared head.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PredictionTensorRole {
    /// `enorm`: normalizes the embedding of the next token.
    EmbeddingNorm,
    /// `hnorm`: normalizes the decoder's last hidden state.
    HiddenNorm,
    /// `eh_proj`: projects the concatenated pair back to the hidden width.
    Fusion,
    /// `final_layernorm`: normalizes the module output before the shared head.
    FinalNorm,
    /// `k_scale` / `v_scale`: FP8 K/V cache scales of the module's attention,
    /// unused while K/V stays in BF16.
    CacheScale { projection: AttentionProjectionRole },
    /// A tensor of the module's attention or routed block.
    Layer { tensor: LayerTensorRole },
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LayerTensorRole {
    InputNorm,
    PostAttentionNorm,
    PreDenseNorm,
    PostDenseNorm,
    PreExpertNorm,
    PostExpertNorm,
    PostFeedForwardNorm,
    AttentionProjection {
        projection: AttentionProjectionRole,
    },
    QueryNorm,
    KeyNorm,
    AttentionSinks,
    LinearAttention {
        tensor: LinearAttentionTensorRole,
    },
    Router,
    RouterNormScale,
    RouterExpertScale,
    LayerScale,
    /// A tensor gating the layer's per-layer input (Gemma 4's E models).
    PerLayerInput {
        tensor: PerLayerInputRole,
    },
    FeedForwardProjection {
        projection: FeedForwardProjectionRole,
    },
    ExpertProjection {
        expert: Option<usize>,
        projection: ExpertProjectionRole,
    },
    SharedExpertProjection {
        projection: FeedForwardProjectionRole,
    },
    SharedExpertOutputGate,
    StateSpace {
        tensor: StateSpaceTensorRole,
    },
    RouterCorrectionBias,
    LatentProjection {
        projection: LatentProjectionRole,
    },
    LatentAttention {
        tensor: LatentAttentionTensorRole,
    },
    Auxiliary {
        path: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttentionProjectionRole {
    Query,
    Key,
    Value,
    Qkv,
    Output,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeedForwardProjectionRole {
    Gate,
    Up,
    Down,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpertProjectionRole {
    Gate,
    Up,
    GateUp,
    Down,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinearAttentionTensorRole {
    DecayLog,
    Convolution,
    TimeBias,
    QkvProjection,
    GateProjection,
    AlphaProjection,
    BetaProjection,
    Norm,
    OutputProjection,
    /// Kimi Delta Attention's own convolutions over its query, key and value
    /// projections (which bind as attention projections).
    QueryConvolution,
    KeyConvolution,
    ValueConvolution,
    /// Kimi Delta Attention's low-rank decay projection (`f_a`, `f_b`).
    DecayDown,
    DecayUp,
    /// Kimi Delta Attention's low-rank output gate projection (`g_a`, `g_b`).
    GateDown,
    GateUp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StateSpaceTensorRole {
    /// `A_log`: logarithm of the negated per-head decay.
    DecayLog,
    /// `D`: per-head skip connection scale.
    SkipScale,
    /// Causal depthwise convolution over `x`, `B`, and `C`.
    Convolution,
    /// Per-head time-step bias.
    TimeBias,
    /// Fused `z | xBC | dt` input projection.
    InputProjection,
    /// Gated grouped `RMSNorm` weight.
    GatedNorm,
    OutputProjection,
}

/// Multi-head latent attention projections besides the direct query
/// (`q_proj`) and output projections, which keep their attention roles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LatentAttentionTensorRole {
    /// Hidden state to the query latent (`q_a_proj`).
    QueryDown,
    QueryLatentNorm,
    /// Query latent to every head's query (`q_b_proj`).
    QueryUp,
    /// Hidden state to the key/value latent plus the shared rotary key
    /// (`kv_a_proj_with_mqa`).
    KeyValueDown,
    KeyValueLatentNorm,
    /// Key/value latent to every head's position-free key and value
    /// (`kv_b_proj`).
    KeyValueUp,
    /// The key part of `kv_b_proj`, transposed per head for absorption:
    /// `[heads, latent, nope]` (GGUF `attn_k_b`).
    KeyUp,
    /// The value part of `kv_b_proj` per head: `[heads, value, latent]`
    /// (GGUF `attn_v_b`).
    ValueUp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LatentProjectionRole {
    /// Hidden state to the latent space routed experts run in.
    Input,
    /// Latent expert output back to the hidden state.
    Output,
}

mod kimi;
mod paired;
mod parse;
mod prediction;

pub(super) use parse::parse;
