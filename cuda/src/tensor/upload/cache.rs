//! Page cache of checkpoint files on unified memory, where it competes with
//! the device allocations the checkpoint was read into.

use std::{fs::File, path::Path};

/// Drops the page cache of a checkpoint range already read.
#[cfg(target_os = "linux")]
pub fn release_file_cache(file: &File, offset: u64, length: usize) {
    let length = u64::try_from(length).unwrap_or(u64::MAX);
    advise_dont_need(file, offset, std::num::NonZeroU64::new(length));
}

/// Drops the whole page cache of every file once a checkpoint is resident:
/// read-ahead past each released range leaves pages of ranges read earlier
/// (3.5 GiB of Kimi Linear's 98 GB checkpoint on GB10).
#[cfg(target_os = "linux")]
pub fn release_files_cache<'a>(files: impl IntoIterator<Item = &'a Path>) {
    let mut released = std::collections::BTreeSet::new();
    for path in files {
        if !released.insert(path) {
            continue;
        }
        match File::open(path) {
            Ok(file) => advise_dont_need(&file, 0, None),
            Err(error) => {
                tracing::debug!(%error, path = %path.display(), "could not open checkpoint file");
            },
        }
    }
}

#[cfg(target_os = "linux")]
fn advise_dont_need(file: &File, offset: u64, length: Option<std::num::NonZeroU64>) {
    if let Err(error) = rustix::fs::fadvise(file, offset, length, rustix::fs::Advice::DontNeed) {
        tracing::debug!(%error, offset, ?length, "could not release checkpoint file cache");
    }
}

#[cfg(not(target_os = "linux"))]
pub fn release_file_cache(_file: &File, _offset: u64, _length: usize) {}

#[cfg(not(target_os = "linux"))]
pub fn release_files_cache<'a>(_files: impl IntoIterator<Item = &'a Path>) {}
