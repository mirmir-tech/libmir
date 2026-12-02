use std::{
    collections::HashMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::PathBuf,
    sync::Arc,
};

use mircuda::{Context, DeviceElement, MemoryPool, PinnedBuffer, Stream, bf16, f16};
use models::weights::TensorInfo;

use self::{
    metadata::{ggml_blocks, metadata},
    pending::{PendingBuffer, PendingStorage, PendingTensor},
};
use super::storage::{CudaTensor, CudaTensorDType, CudaTensorSet};
use crate::{
    Error, Result,
    kernels::{DenseCast, GgmlBlocks},
};

mod metadata;
mod pending;

const DEFAULT_STAGING_LIMIT: usize = 512 * 1024 * 1024;

/// Asynchronous checkpoint upload batch with bounded pinned staging.
#[derive(Debug)]
pub struct TensorUploadBatch {
    context: Context,
    stream: Stream,
    pool: MemoryPool,
    pending: Vec<PendingTensor>,
    tensors: HashMap<String, CudaTensor>,
    inline_files: HashMap<PathBuf, Arc<[u8]>>,
    staging_bytes: usize,
    staging_limit: usize,
}

impl TensorUploadBatch {
    pub(crate) fn new(context: Context, stream: Stream, pool: MemoryPool) -> Self {
        Self {
            context,
            stream,
            pool,
            pending: Vec::new(),
            tensors: HashMap::new(),
            inline_files: HashMap::new(),
            staging_bytes: 0,
            staging_limit: DEFAULT_STAGING_LIMIT,
        }
    }

    pub(crate) fn insert_inline_file(&mut self, path: impl Into<PathBuf>, bytes: Arc<[u8]>) {
        let _prev = self.inline_files.insert(path.into(), bytes);
    }

    /// Reads one payload directly into pinned memory and enqueues one H2D
    /// transfer.
    pub fn enqueue(&mut self, info: &TensorInfo) -> Result<()> {
        let (dtype, elements) = metadata(info)?;
        // GGML blocks go to a padded allocation, which their kernels need.
        if ggml_blocks(info).is_some() {
            let storage = self.stage_blocks(info, elements)?;
            return self.push(info, storage);
        }
        let storage = match dtype {
            CudaTensorDType::F16 => PendingStorage::F16(self.stage::<f16>(info, elements)?),
            CudaTensorDType::Bf16 => PendingStorage::Bf16(self.stage::<bf16>(info, elements)?),
            CudaTensorDType::F32 => PendingStorage::F32(self.stage::<f32>(info, elements)?),
            CudaTensorDType::F8E4M3 => PendingStorage::F8E4M3(self.stage::<u8>(info, elements)?),
            CudaTensorDType::F8E5M2 => PendingStorage::F8E5M2(self.stage::<u8>(info, elements)?),
            CudaTensorDType::U32 => PendingStorage::U32(self.stage::<u32>(info, elements)?),
            CudaTensorDType::I32 => PendingStorage::I32(self.stage::<i32>(info, elements)?),
            CudaTensorDType::U8 => PendingStorage::U8(self.stage::<u8>(info, elements)?),
            CudaTensorDType::I8 => PendingStorage::I8(self.stage::<i8>(info, elements)?),
        };
        self.push(info, storage)
    }

    pub(crate) fn enqueue_as_bf16(&mut self, info: &TensorInfo, cast: &DenseCast) -> Result<()> {
        let (dtype, elements) = metadata(info)?;
        let storage = match dtype {
            CudaTensorDType::Bf16 => PendingStorage::Bf16(self.stage::<bf16>(info, elements)?),
            CudaTensorDType::F16 => {
                let source = self.stage::<f16>(info, elements)?;
                let mut output = self.pool.allocate::<bf16>(&self.stream, elements)?;
                cast.f16_to_bf16(&self.stream, &source.device, &mut output)?;
                PendingStorage::F16ToBf16 { source, output }
            },
            CudaTensorDType::F32 => {
                let source = self.stage::<f32>(info, elements)?;
                let mut output = self.pool.allocate::<bf16>(&self.stream, elements)?;
                cast.f32_to_bf16(&self.stream, &source.device, &mut output)?;
                PendingStorage::F32ToBf16 { source, output }
            },
            _ => {
                return Err(Error::DTypeMismatch {
                    name: info.name.clone(),
                    expected: "F16, BF16, or F32 dense storage",
                });
            },
        };
        self.push(info, storage)
    }

    pub(crate) fn enqueue_float_as_bf16(
        &mut self,
        info: &TensorInfo,
        cast: &DenseCast,
    ) -> Result<()> {
        if info.dtype.as_float().is_some() {
            self.enqueue_as_bf16(info, cast)
        } else {
            self.enqueue(info)
        }
    }

    /// Synchronizes the final bounded batch and returns device tensors.
    pub fn finish(mut self) -> Result<CudaTensorSet> {
        self.flush()?;
        Ok(CudaTensorSet {
            tensors: self.tensors,
            context: self.context,
            stream: self.stream,
        })
    }

    fn push(&mut self, info: &TensorInfo, storage: PendingStorage) -> Result<()> {
        self.staging_bytes =
            self.staging_bytes.checked_add(info.payload_bytes()?).ok_or_else(|| {
                Error::InvalidTensorSize {
                    name: info.name.clone(),
                    expected: usize::MAX,
                    actual: self.staging_bytes,
                }
            })?;
        self.pending
            .push(PendingTensor::new(info.name.clone(), info.shape.clone(), storage));
        if self.staging_bytes >= self.staging_limit {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        self.stream.synchronize()?;
        for pending in self.pending.drain(..) {
            let tensor = pending.complete();
            let name = tensor.name.clone();
            if self.tensors.insert(name.clone(), tensor).is_some() {
                return Err(Error::DuplicateTensor(name));
            }
        }
        self.staging_bytes = 0;
        Ok(())
    }

    #[cfg(all(test, target_os = "linux"))]
    pub(super) fn set_staging_limit(&mut self, bytes: usize) {
        self.staging_limit = bytes.max(1);
    }

    fn stage<T: DeviceElement>(
        &self,
        info: &TensorInfo,
        elements: usize,
    ) -> Result<PendingBuffer<T>> {
        let mut staging = self.read_pinned::<T>(info, elements)?;
        let mut device = self.pool.allocate::<T>(&self.stream, elements)?;
        self.stream.copy_to_device(&mut staging, &mut device)?;
        Ok(PendingBuffer { device, staging })
    }

    fn stage_blocks(&self, info: &TensorInfo, bytes: usize) -> Result<PendingStorage> {
        let mut staging = self.read_pinned::<u8>(info, bytes)?;
        let mut blocks = GgmlBlocks::allocate(&self.pool, &self.stream, bytes)?;
        self.stream.copy_to_device(&mut staging, blocks.view_mut())?;
        Ok(PendingStorage::GgmlBlocks { blocks, staging })
    }

    fn read_pinned<T: DeviceElement>(
        &self,
        info: &TensorInfo,
        elements: usize,
    ) -> Result<PinnedBuffer<T>> {
        let offset = info.payload_start()?;
        let length = info.payload_bytes()?;
        let mut staging = self.context.allocate_pinned::<T>(elements)?;
        if let Some(inline) = self.inline_files.get(&info.file) {
            let start = usize::try_from(offset)?;
            let slice = inline.get(start..start + length).ok_or_else(|| {
                Error::MissingTensor(format!("inline tensor `{}` out of bounds", info.name))
            })?;
            staging.with_bytes_mut(|bytes| bytes.copy_from_slice(slice))?;
            return Ok(staging);
        }
        let mut file = File::open(&info.file)?;
        file.seek(SeekFrom::Start(offset))?;
        let read = staging.with_bytes_mut(|bytes| file.read_exact(bytes))?;
        read?;
        release_file_cache(&file, offset, length);
        Ok(staging)
    }
}

/// Drops the page cache of a checkpoint range already read: on unified
/// memory it would compete with the device allocations it was read into.
#[cfg(target_os = "linux")]
pub fn release_file_cache(file: &File, offset: u64, length: usize) {
    let length = u64::try_from(length).unwrap_or(u64::MAX);
    if let Err(error) = rustix::fs::fadvise(
        file,
        offset,
        std::num::NonZeroU64::new(length),
        rustix::fs::Advice::DontNeed,
    ) {
        tracing::debug!(%error, offset, length, "could not release checkpoint file cache");
    }
}

#[cfg(not(target_os = "linux"))]
pub fn release_file_cache(_file: &File, _offset: u64, _length: usize) {}
