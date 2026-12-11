use super::BlockId;

#[derive(Debug, Clone, Default)]
pub struct BlockTable {
    blocks: Vec<BlockId>,
    generations: Vec<u64>,
    block_size: usize,
    token_len: usize,
}

impl BlockTable {
    #[must_use]
    pub fn with_block_size(block_size: usize) -> Self {
        Self {
            blocks: Vec::new(),
            generations: Vec::new(),
            block_size,
            token_len: 0,
        }
    }

    pub fn push(&mut self, block: BlockId) {
        self.push_with_generation(block, 0);
    }

    pub fn push_with_generation(&mut self, block: BlockId, generation: u64) {
        self.blocks.push(block);
        self.generations.push(generation);
    }

    pub fn set_token_len(&mut self, token_len: usize) {
        self.token_len = token_len;
    }

    #[must_use]
    pub fn blocks(&self) -> &[BlockId] {
        &self.blocks
    }

    #[must_use]
    pub fn generations(&self) -> &[u64] {
        &self.generations
    }

    #[must_use]
    pub fn token_len(&self) -> usize {
        self.token_len
    }

    #[must_use]
    pub fn block_size(&self) -> Option<usize> {
        (self.block_size > 0).then_some(self.block_size)
    }

    #[must_use]
    pub fn capacity(&self, block_size: usize) -> usize {
        self.blocks.len() * block_size
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }
}
