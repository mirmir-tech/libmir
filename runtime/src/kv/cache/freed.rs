//! Per-model queues of blocks freed under [`super::KvResidency::Mapped`].
//!
//! Several models on Metal can share one logical [`KvCache`] while owning
//! separate sparse arenas. Each registered model receives its own copy of
//! freed-block notifications stamped with the freed generation so every arena
//! can reclaim its tiles without racing with another session's reuse.

use std::{
    collections::{BTreeMap, HashMap},
    mem,
};

use foundation::model::ModelId;

use super::{BlockId, FreedBlock, KvCache, KvResidency};

#[derive(Debug, Default)]
pub(super) struct FreedQueues {
    by_model: HashMap<ModelId, BTreeMap<BlockId, u64>>,
    unclaimed: BTreeMap<BlockId, u64>,
}

impl KvCache {
    /// Registers a model so it receives freed-block notifications for its own
    /// arenas while sharing this cache.
    pub fn register_freed_consumer(&mut self, model: ModelId) {
        let _queue = self.freed.by_model.entry(model).or_default();
    }

    /// Removes a model's freed-block queue when the model unloads.
    pub fn unregister_freed_consumer(&mut self, model: &ModelId) {
        let _removed = self.freed.by_model.remove(model);
    }

    /// Records a block freed while storage maps blocks individually.
    pub(super) fn note_freed(&mut self, id: BlockId, generation: u64) {
        if self.residency != KvResidency::Mapped {
            return;
        }
        if self.freed.by_model.is_empty() {
            record_entry(&mut self.freed.unclaimed, id, generation);
            return;
        }
        for queue in self.freed.by_model.values_mut() {
            record_entry(queue, id, generation);
        }
    }

    /// Drops a pending free entry for `model` when `model` itself immediately
    /// re-allocates `id`, leaving other models' queues intact so their arenas
    /// still reclaim stale tiles.
    pub(crate) fn mark_reused_by(&mut self, model: &ModelId, id: BlockId) {
        if let Some(queue) = self.freed.by_model.get_mut(model) {
            let _removed = queue.remove(&id);
        }
        let _removed = self.freed.unclaimed.remove(&id);
    }

    /// Drains blocks freed since `model` last checked (`Mapped` residency
    /// only).
    pub(crate) fn take_freed(&mut self, model: &ModelId) -> Vec<FreedBlock> {
        if self.residency != KvResidency::Mapped {
            return Vec::new();
        }
        let drained = if let Some(queue) = self.freed.by_model.get_mut(model) {
            mem::take(queue)
        } else {
            let _queue = self.freed.by_model.entry(model.clone()).or_default();
            mem::take(&mut self.freed.unclaimed)
        };
        drained
            .into_iter()
            .map(|(id, generation)| FreedBlock { id, generation })
            .collect()
    }
}

fn record_entry(queue: &mut BTreeMap<BlockId, u64>, id: BlockId, generation: u64) {
    queue
        .entry(id)
        .and_modify(|current| *current = (*current).max(generation))
        .or_insert(generation);
}
