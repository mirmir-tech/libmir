#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockId(pub u32);

/// A freed K/V block stamped with the allocation generation that was freed.
///
/// Backends ignore entries older than the latest generation committed for the
/// block, preventing delayed free notifications from unmapping a block already
/// re-allocated and written by another session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FreedBlock {
    pub id: BlockId,
    pub generation: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockHash(pub [u8; 32]);

#[derive(Debug, Clone)]
pub struct KvBlock {
    pub id: BlockId,
    pub ref_count: u32,
    pub hash: Option<[u8; 32]>,
    pub token_count: usize,
    generation: u64,
    is_free: bool,
}

impl KvBlock {
    #[must_use]
    pub fn new(id: BlockId) -> Self {
        Self {
            id,
            ref_count: 0,
            hash: None,
            token_count: 0,
            generation: 0,
            is_free: true,
        }
    }

    pub fn allocate(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.is_free = false;
        self.ref_count = 1;
    }

    pub fn reset(&mut self) {
        self.ref_count = 0;
        self.hash = None;
        self.token_count = 0;
        self.is_free = true;
    }

    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    #[must_use]
    pub fn is_free(&self) -> bool {
        self.is_free
    }
}

impl BlockHash {
    #[must_use]
    pub fn from_tokens(
        model: &foundation::model::ModelId,
        parent: Option<Self>,
        tokens: &[u32],
    ) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(model.as_str().as_bytes());
        if let Some(parent) = parent {
            hasher.update(&parent.0);
        }
        for token in tokens {
            hasher.update(&token.to_le_bytes());
        }
        Self(*hasher.finalize().as_bytes())
    }
}
