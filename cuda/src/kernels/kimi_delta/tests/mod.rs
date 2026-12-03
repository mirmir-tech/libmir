//! Kimi Delta Attention kernels against FP32 host references.

mod chunked;
mod gates;
mod recurrence;

use std::path::PathBuf;

use mircuda::{Compiler, Context, DeviceBuffer, DeviceElement, Driver, MemoryPool, Stream, bf16};

use super::KimiDeltaSpec;
use crate::Result;

pub(super) const SPEC: KimiDeltaSpec = KimiDeltaSpec { heads: 2, key_dim: 128, value_dim: 12 };

pub(super) struct Runtime {
    pub(super) context: Context,
    pub(super) compiler: Compiler,
    pub(super) pool: MemoryPool,
    pub(super) stream: Stream,
}

impl Runtime {
    pub(super) fn new() -> Result<Self> {
        let driver = Driver::initialize()?;
        let device = driver.devices()?.into_iter().next().ok_or(mircuda::Error::InvalidLaunch)?;
        let context = driver.create_context(device)?;
        let stream = context.create_stream()?;
        let pool = context.default_memory_pool()?;
        let compiler = Compiler::with_include_paths(
            context.clone(),
            [PathBuf::from("/usr/local/cuda/include")],
        )?;
        Ok(Self { context, compiler, pool, stream })
    }

    pub(super) fn copy<T: DeviceElement + Copy>(&self, values: &[T]) -> Result<DeviceBuffer<T>> {
        let mut host = self.context.allocate_pinned::<T>(values.len())?;
        host.copy_from_slice(values)?;
        let mut device = self.pool.allocate::<T>(&self.stream, values.len())?;
        self.stream.copy_to_device(&mut host, &mut device)?;
        self.stream.synchronize()?;
        Ok(device)
    }

    pub(super) fn copy_bf16(&self, values: &[f32]) -> Result<DeviceBuffer<bf16>> {
        self.copy(&values.iter().copied().map(bf16::from_f32).collect::<Vec<_>>())
    }

    pub(super) fn read<T: DeviceElement + Copy>(&self, device: &DeviceBuffer<T>) -> Result<Vec<T>> {
        let mut host = self.context.allocate_pinned::<T>(device.len())?;
        self.stream.copy_to_host(device, &mut host)?;
        self.stream.synchronize()?;
        Ok(host.to_vec()?)
    }

    pub(super) fn read_bf16(&self, device: &DeviceBuffer<bf16>) -> Result<Vec<f32>> {
        Ok(self.read(device)?.into_iter().map(bf16::to_f32).collect())
    }
}

/// Deterministic values in `[low, high)`, rounded through BF16 so the host
/// reads what the device reads.
pub(super) fn values(count: usize, seed: u64, low: f32, high: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(1);
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = f32::from(u16::try_from(state >> 48).unwrap_or(0)) / 65_536.0;
            bf16::from_f32((high - low).mul_add(unit, low)).to_f32()
        })
        .collect()
}

pub(super) fn assert_close(actual: &[f32], expected: &[f32], relative: f32, absolute: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() <= b.abs().mul_add(relative, absolute), "{index}: {a} != {b}");
    }
}
