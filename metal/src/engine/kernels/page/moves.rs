use mirtal::{AliasingDispatch, Array, Stream};

use super::super::Kernels;
use crate::engine::{Error, Result};

const PAGE_MOVE_16_KERNEL: &str = "mirmir_page_move_16";
const PAGE_MOVE_32_KERNEL: &str = "mirmir_page_move_32";
const PAGE_MOVE_THREADS: usize = 256;
const PAGES_ALIAS_INPUT_INDEX: u32 = 2;

impl Kernels {
    /// Copies the pages of every head from `sources` to `targets` (disjoint
    /// blocks) within `pages`, an arena `[kv_heads, capacity, ...]`, in place.
    pub(crate) fn page_move(
        &self,
        stream: &Stream,
        sources: &Array,
        targets: &Array,
        pages: &Array,
        moves: usize,
    ) -> Result<Array> {
        if sources.len() != moves || targets.len() != moves {
            return Err(Error::InvalidModel("page move index length mismatch".into()));
        }
        let shape = pages.shape()?;
        let (kv_heads, capacity) = match shape.dimensions() {
            [heads, capacity, ..] => (*heads, *capacity),
            _ => return Err(Error::InvalidModel("page arena has no block axis".into())),
        };
        let page_elements = shape.dimensions()[2..]
            .iter()
            .try_fold(1_usize, |acc, &dim| acc.checked_mul(dim))
            .ok_or(Error::ShapeOverflow)?;
        let (function, page_words) = match pages.dtype()?.size() {
            2 => (PAGE_MOVE_16_KERNEL, page_elements),
            4 => (PAGE_MOVE_32_KERNEL, page_elements),
            _ => return Err(Error::InvalidModel("page arena dtype cannot be moved".into())),
        };
        let threads = moves
            .checked_mul(kv_heads)
            .and_then(|value| value.checked_mul(page_words))
            .ok_or(Error::ShapeOverflow)?;
        if threads == 0 {
            return Err(Error::InvalidModel("page move dispatch has no threads".into()));
        }
        let _ = u32::try_from(threads)?;
        let dispatch = AliasingDispatch::new([PAGES_ALIAS_INPUT_INDEX])
            .constants([
                u32::try_from(moves)?,
                u32::try_from(kv_heads)?,
                u32::try_from(capacity)?,
                u32::try_from(page_words)?,
            ])
            .grid([threads, 1, 1])
            .threadgroup([threads.min(PAGE_MOVE_THREADS), 1, 1]);
        let [copied] = self.paged_kv.export(function)?.dispatch_aliasing_array(
            stream,
            &[sources, targets, pages],
            &dispatch,
        )?;
        Ok(copied)
    }
}
