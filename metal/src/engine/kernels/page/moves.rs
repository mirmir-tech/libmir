use super::super::Kernels;
use crate::engine::{Error, Result};

impl Kernels {
    /// Copies the pages of every head from `sources` to `targets` (disjoint
    /// blocks) within `pages`, an arena `[kv_heads, capacity, ...]`, in place.
    pub(crate) fn page_move(
        &self,
        stream: &mirtal::Stream,
        sources: &mirtal::Array,
        targets: &mirtal::Array,
        pages: &mirtal::Array,
        moves: usize,
    ) -> Result<mirtal::Array> {
        let shape = pages.shape()?;
        let (kv_heads, capacity) = match shape.dimensions() {
            [heads, capacity, ..] => (*heads, *capacity),
            _ => return Err(Error::InvalidModel("page arena has no block axis".into())),
        };
        let page_elements = shape.dimensions()[2..].iter().product::<usize>();
        let (function, page_words) = match pages.dtype()?.size() {
            2 => ("mirmir_page_move_16", page_elements),
            4 => ("mirmir_page_move_32", page_elements),
            _ => return Err(Error::InvalidModel("page arena dtype cannot be moved".into())),
        };
        let threads = moves
            .checked_mul(kv_heads)
            .and_then(|value| value.checked_mul(page_words))
            .ok_or(Error::ShapeOverflow)?;
        let dispatch = mirtal::AliasingDispatch::new([2])
            .constants([
                u32::try_from(moves)?,
                u32::try_from(kv_heads)?,
                u32::try_from(capacity)?,
                u32::try_from(page_words)?,
            ])
            .grid([threads, 1, 1])
            .threadgroup([threads.min(256), 1, 1]);
        let [copied] = self.paged_kv.export(function)?.dispatch_aliasing_array(
            stream,
            &[sources, targets, pages],
            &dispatch,
        )?;
        Ok(copied)
    }
}
