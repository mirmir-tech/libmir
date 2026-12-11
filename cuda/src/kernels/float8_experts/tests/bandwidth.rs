use mircuda::bf16;

use super::{super::*, Fixture, Lcg};

const EXPERTS: u32 = 256;
const SELECTED: usize = 8;
const ROUTINGS: usize = 64;
const REPEATS: usize = 256;

/// Bandwidth of decode-sized gathered products over a Qwen3.6-35B-A3B bank:
/// `[gate | up]` (1024 x 2048) and down (2048 x 512) for each selection.
#[test]
#[ignore = "decode bandwidth measurement"]
#[allow(clippy::cast_precision_loss, clippy::print_stderr)]
fn gathered_decode_bandwidth() -> Result<()> {
    let fixture = Fixture::new()?;
    for tokens in [1, 4] {
        for (output_features, input_features, input_rows, selections_per_input) in
            [(1024, 2048, tokens, SELECTED), (2048, 512, tokens * SELECTED, 1)]
        {
            let spec = Float8ExpertSpec {
                input_rows,
                selections_per_input,
                experts: EXPERTS as usize,
                input_features,
                output_features,
                block: Float8ScaleBlock { rows: 128, columns: 128 },
            }
            .validate()?;
            let weight =
                fixture.pool.allocate_zeroed::<u8>(&fixture.stream, spec.weight_elements()?)?;
            let scales = fixture.copy(&vec![1e-2_f32; spec.scale_elements()?])?;
            let input = fixture.copy(&vec![bf16::from_f32(0.5); input_rows * input_features])?;
            let mut random = Lcg(11);
            let routings = (0..ROUTINGS)
                .map(|_| {
                    let picks = (0..tokens * SELECTED)
                        .map(|_| random.next() % EXPERTS)
                        .collect::<Vec<u32>>();
                    fixture.copy(&picks)
                })
                .collect::<Result<Vec<_>>>()?;
            let operation = Float8GatheredExperts::compile(&fixture.compiler, spec)?;
            let mut output =
                fixture.pool.allocate_zeroed::<bf16>(&fixture.stream, spec.output_elements()?)?;
            let started = fixture.context.create_event(true)?;
            let completed = fixture.context.create_event(true)?;
            started.record(&fixture.stream)?;
            for repeat in 0..REPEATS {
                operation.execute(
                    &fixture.stream,
                    &mut Float8ExpertOperands {
                        input: &input,
                        weight: &weight,
                        scales: &scales,
                        selected: &routings[repeat % ROUTINGS],
                        output: &mut output,
                    },
                )?;
            }
            completed.record(&fixture.stream)?;
            completed.synchronize()?;
            let micros = started.elapsed_ms(&completed)? * 1_000.0 / REPEATS as f32;
            let bytes = (tokens * SELECTED * output_features * input_features) as f32;
            eprintln!(
                "tokens {tokens} {output_features:>4}x{input_features:<4} {micros:7.1} us {:6.1} GB/s",
                bytes / micros / 1_000.0
            );
        }
    }
    Ok(())
}
