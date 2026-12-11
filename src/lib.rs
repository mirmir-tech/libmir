#![doc = include_str!("../README.md")]
#![deny(missing_docs)]

mod cancellation;
mod config;
#[cfg(any(feature = "cpu", feature = "metal", feature = "cuda"))]
pub mod decision;
mod embedding;
mod engine;
mod error;
mod generation;
mod memory;
mod model;
mod rerank;
mod scheduler;
mod session;
mod telemetry;

/// Architecture admission: the typed refusals `AdmissionCheck::refusal`
/// carries, and the plans each backend admits.
pub use architecture;
pub use cancellation::CancellationToken;
pub use config::{MemoryRuntimeConfig, OutputHeadPrecision, RuntimeConfig, VisionRuntimeConfig};
pub use embedding::{EmbeddingOutput, EmbeddingRequest};
pub use engine::Engine;
pub use error::{Error, ResponseFormatError, Result, ToolCallError};
pub use foundation::{
    conversation::{
        Conversation, FunctionCall, FunctionDefinition, Message, Tool, ToolCall, ToolChoice,
    },
    model::{BackendTarget, ModelId},
};
pub use generation::{
    GenerationOutput, GenerationRequest, ReasoningCyclePolicy, ResponseFormat, ToolConstraints,
};
pub use memory::{MemorySnapshot, ModelMemoryEstimate};
#[cfg(feature = "metal")]
pub use metal::DecodeReservation as MetalDecodeReservation;
pub use model::{
    AdmissionCheck, AdmissionCheckKind, AdmissionStatus, ArchitectureOutcome,
    BackendAdmissionReport, CacheStatsReader, CheckSubject, CheckpointEncoding, EncodingKind,
    IMAGE_PLACEHOLDER, Library, LoadPreview, MODEL_FORMAT_REGISTRY_SCHEMA_VERSION, Model,
    ModelDescriptor, ModelLoadOptions, ModelSource, PreparedPrompt, PreparedVisionPrompt,
    PromptPreparationTimings, RemoteModelContract, RemoteTaskMetadata, RemoteVisionContract,
    UnloadedTensors, WeightEncoding,
};
pub use models::{
    chat::{ReasoningEffort, ReasoningHistory, ReasoningMode, TemplateKind},
    execution::{
        ArchitectureCapability, ArchitectureRequirements, CausalScoringTask, EmbeddingTask,
        ModelTask, PoolingMode, TaskExecutionPlan, TaskKind,
    },
    generation::{GenerationChannel, GenerationOverrides, GenerationSettings, GenerationToken},
    gguf,
    layout::{WeightContainer, json as config_json},
    tokenizer::{TokenizerAssets, TokenizerKind},
    weights::{
        DenseDType, FloatDType, TensorCatalog, TensorDType, TensorInfo, safetensors_header_len,
    },
};
pub use rerank::{RerankOutput, RerankRequest, RerankResult};
pub use runtime::{
    RuntimeError,
    backend::{
        BackendInfo, DecodeOutput, DecodeTimings, ModelHandle, PrefillOutput, PrefillTimings,
        SamplingLogits,
    },
    kv::{CacheStats, KvCacheDType},
    metrics::GenerationMetrics,
    progress::{ProgressCount, ProgressEvent, ProgressStage, ProgressUnit},
    scheduler::{CachedPrefillPolicy, PrefillDecodePolicy, PrefillRefillPolicy},
    speculation::{DraftTokens, InvalidDraftTokens, Speculation},
};
pub use session::Session;
pub use telemetry::{DeviceTelemetryReader, DeviceTelemetrySnapshot};
