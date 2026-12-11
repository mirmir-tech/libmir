use super::*;
use crate::engine::{Array as EngineArray, DenseLinear, Stream};

/// A dense projection joins a compiled graph with the same product and
/// bias as its eager forward; a clipped one stays out, since the graph
/// would skip its clamps.
#[test]
fn dense_projections_join_compiled_graphs_unless_clipped() -> Result<()> {
    let stream = Stream::new_gpu()?;
    let weight = EngineArray::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
    let bias = EngineArray::from_f32(&[10.0, 20.0], &[2])?;
    let dense = BoundLinear::Dense(DenseLinear::from_arrays(&weight, Some(bias), &stream)?);
    let graph = GraphLinear::new(&dense)?;
    assert!(graph.is_some(), "a dense projection joins the graph");
    let Some(graph) = graph else {
        return Ok(());
    };
    let input = EngineArray::from_f32(&[1.0, 1.0, 1.0, 2.0, 0.0, 1.0], &[2, 3])?;
    let output = EngineArray::from_native(graph.forward(stream.native().graph(), input.native())?)?;
    assert_eq!(
        output.to_vec_f32(&stream)?,
        dense.forward(&input, &stream)?.to_vec_f32(&stream)?
    );
    assert_eq!(output.to_vec_f32(&stream)?, [16.0, 35.0, 15.0, 34.0]);

    let bound = || -> Result<_> {
        Ok((EngineArray::from_f32(&[-1.0], &[1])?, EngineArray::from_f32(&[1.0], &[1])?))
    };
    let clipped =
        BoundLinear::Dense(DenseLinear::from_clipped_arrays(&weight, bound()?, bound()?, &stream)?);
    assert!(GraphLinear::new(&clipped)?.is_none());
    Ok(())
}
