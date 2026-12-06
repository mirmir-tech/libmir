use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use mircuda::{Compiler, CompilerConfig, DeviceInfo, Driver, MemoryPoolStats};

use super::{
    CudaBackend, CudaExecutionPlanner, CudaHardwareProfile, CudaRuntime,
    feed_forward::DenseScratchPool, layer_scratch::LayerScratchPool, scratch_pool::ScratchPool,
    tuning::CudaAutoTuner,
};
use crate::{CudaConfig, Error, Result, TensorUploadBatch, kernels::DenseCast};

impl CudaBackend {
    /// Initializes one CUDA device, explicit stream, memory pool, and plan
    /// cache.
    pub fn new(config: CudaConfig) -> Result<Self> {
        let CudaConfig {
            device_ordinal,
            memory_pool_release_threshold,
            nvrtc_include_paths,
            nvrtc_cache_directory,
            planning,
            tuning,
            model_session: _,
        } = config;
        let driver = Driver::initialize()?;
        let device = driver
            .devices()?
            .into_iter()
            .find(|device| device.ordinal() == device_ordinal)
            .ok_or(Error::DeviceUnavailable(device_ordinal))?;
        let context = driver.create_context(device)?;
        let info = context.device_info()?;
        let stream = context.create_stream()?;
        let auxiliary_stream = context.create_stream()?;
        let pool = context.default_memory_pool()?;
        pool.set_release_threshold(memory_pool_release_threshold)?;
        let compiler = Arc::new(Compiler::with_config(
            context.clone(),
            CompilerConfig {
                include_paths: nvrtc_include_paths,
                cache_directory: nvrtc_cache_directory,
            },
        )?);
        let planner = CudaExecutionPlanner::new(CudaHardwareProfile::from_device(&info)?, planning);
        let tuner = CudaAutoTuner::new(&info, tuning);
        Ok(Self {
            inner: Arc::new(CudaRuntime {
                dense_scratch: DenseScratchPool::default(),
                layer_scratch: LayerScratchPool::default(),
                gated_delta_scratch: ScratchPool::default(),
                gated_attention_scratch: ScratchPool::default(),
                kimi_delta_scratch: ScratchPool::default(),
                selected_dense_scratch: ScratchPool::default(),
                shared_moe_scratch: ScratchPool::default(),
                gated_delta_batches: ScratchPool::default(),
                latent_moe_scratch: ScratchPool::default(),
                latent_attention_scratch: ScratchPool::default(),
                mamba2_scratch: ScratchPool::default(),
                decode_workspaces: ScratchPool::default(),
                device: info,
                context,
                stream,
                auxiliary_stream,
                pool,
                pool_release_slack: memory_pool_release_threshold,
                compiler,
                mxfp8_scratch: Mutex::new(HashMap::new()),
                nvfp4_bucket_scratch: Mutex::new(HashMap::new()),
                ggml_scratch: Mutex::new(HashMap::new()),
                ggml_activations: Mutex::new(HashMap::new()),
                nvfp4_marlin_scratch: Mutex::new(HashMap::new()),
                gated_delta_workspace: Mutex::new(None),
                planner,
                tuner,
            }),
        })
    }

    /// Returns the selected CUDA device properties.
    #[must_use]
    pub fn device_info(&self) -> &DeviceInfo {
        &self.inner.device
    }

    /// Returns the immutable model-level execution planner.
    #[must_use]
    pub fn execution_planner(&self) -> &CudaExecutionPlanner {
        &self.inner.planner
    }

    /// Returns CUDA pool accounting without synchronizing execution.
    pub fn memory_pool_stats(&self) -> Result<MemoryPoolStats> {
        Ok(self.inner.pool.stats()?)
    }

    /// Returns driver-reported free and total device memory.
    pub fn memory_info(&self) -> Result<(usize, usize)> {
        Ok(self.inner.context.memory_info()?)
    }

    /// Starts a direct-from-checkpoint asynchronous tensor upload batch.
    #[must_use]
    pub fn begin_tensor_upload(&self) -> TensorUploadBatch {
        TensorUploadBatch::new(
            self.inner.context.clone(),
            self.inner.stream.clone(),
            self.inner.pool.clone(),
        )
    }

    pub(crate) fn prepare_dense_cast(&self) -> Result<DenseCast> {
        DenseCast::compile(&self.inner.compiler)
    }

    pub(crate) fn auxiliary_backend(&self) -> Self {
        Self {
            inner: Arc::new(CudaRuntime {
                dense_scratch: DenseScratchPool::default(),
                layer_scratch: LayerScratchPool::default(),
                gated_delta_scratch: ScratchPool::default(),
                gated_attention_scratch: ScratchPool::default(),
                kimi_delta_scratch: ScratchPool::default(),
                selected_dense_scratch: ScratchPool::default(),
                shared_moe_scratch: ScratchPool::default(),
                gated_delta_batches: ScratchPool::default(),
                latent_moe_scratch: ScratchPool::default(),
                latent_attention_scratch: ScratchPool::default(),
                mamba2_scratch: ScratchPool::default(),
                decode_workspaces: ScratchPool::default(),
                device: self.inner.device.clone(),
                context: self.inner.context.clone(),
                stream: self.inner.auxiliary_stream.clone(),
                auxiliary_stream: self.inner.auxiliary_stream.clone(),
                pool: self.inner.pool.clone(),
                pool_release_slack: self.inner.pool_release_slack,
                compiler: self.inner.compiler.clone(),
                mxfp8_scratch: Mutex::new(HashMap::new()),
                nvfp4_bucket_scratch: Mutex::new(HashMap::new()),
                ggml_scratch: Mutex::new(HashMap::new()),
                ggml_activations: Mutex::new(HashMap::new()),
                nvfp4_marlin_scratch: Mutex::new(HashMap::new()),
                gated_delta_workspace: Mutex::new(None),
                planner: self.inner.planner,
                tuner: self.inner.tuner.clone(),
            }),
        }
    }
}
