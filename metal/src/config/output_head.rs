/// Storage of a decoder's 16-bit output head (`lm_head`), which every decode
/// step reads whole.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MetalOutputHead {
    /// Run the head as the checkpoint stores it.
    #[default]
    Checkpoint,
    /// Quantize a BF16 or F16 head to MLX's 8-bit affine format (groups of
    /// 64) on load: half the bytes per decode step. Tied heads, which read
    /// the embedding, and heads already quantized stay as stored.
    Affine8,
}
