use std::path::PathBuf;

use mircuda::{Compiler, Context, DeviceBuffer, DeviceElement, Driver, MemoryPool, Stream, bf16};

use super::*;

/// E4M3 bit pattern to value; 0x7f and 0xff (NaN) are never generated.
fn e4m3(bits: u8) -> f32 {
    let sign = if bits & 0x80 == 0 {
        1.0
    } else {
        -1.0
    };
    let exponent = i32::from((bits >> 3) & 0x0f);
    let mantissa = f32::from(bits & 0x07);
    sign * if exponent == 0 {
        mantissa / 8.0 * 2f32.powi(-6)
    } else {
        (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7)
    }
}

/// Deterministic pseudo-random sequence.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }

    fn unit(&mut self) -> f32 {
        f32::from(u16::try_from(self.next() % 2001).unwrap_or(0)) / 1000.0 - 1.0
    }
}

#[test]
fn gathers_block_scaled_experts_per_selection() -> Result<()> {
    let fixture = Fixture::new()?;
    // Two tokens, three selections each, over four 72x160 experts with
    // 32x64 scale tiles: partial last tiles in both directions.
    let spec = Float8ExpertSpec {
        input_rows: 2,
        selections_per_input: 3,
        experts: 4,
        input_features: 160,
        output_features: 72,
        block: Float8ScaleBlock { rows: 32, columns: 64 },
    }
    .validate()?;
    let mut random = Lcg(7);
    let weight = (0..spec.weight_elements()?)
        .map(|_| {
            let bits = (random.next() % 0x7f) as u8;
            if random.next().is_multiple_of(2) {
                bits
            } else {
                bits | 0x80
            }
        })
        .collect::<Vec<u8>>();
    let scales = (0..spec.scale_elements()?)
        .map(|_| (random.unit().abs() + 0.01) * 1e-2)
        .collect::<Vec<f32>>();
    let input = (0..spec.input_rows * spec.input_features)
        .map(|_| bf16::from_f32(random.unit()))
        .collect::<Vec<bf16>>();
    // Selection 4 is out of range and must produce zeros.
    let selected = [3_u32, 0, 2, 1, 4, 3];

    let operation = Float8GatheredExperts::compile(&fixture.compiler, spec)?;
    let mut output =
        fixture.pool.allocate_zeroed::<bf16>(&fixture.stream, spec.output_elements()?)?;
    operation.execute(
        &fixture.stream,
        &mut Float8ExpertOperands {
            input: &fixture.copy(&input)?,
            weight: &fixture.copy(&weight)?,
            scales: &fixture.copy(&scales)?,
            selected: &fixture.copy(&selected)?,
            output: &mut output,
        },
    )?;
    let actual = fixture.read(&output)?;

    let (rows, columns) = (spec.output_features, spec.input_features);
    let (scale_rows, scale_columns) = (rows.div_ceil(32), columns.div_ceil(64));
    for (assignment, &expert) in selected.iter().enumerate() {
        let token = assignment / spec.selections_per_input;
        for row in 0..rows {
            let expected = if expert as usize >= spec.experts {
                0.0
            } else {
                let expert = expert as usize;
                (0..columns)
                    .map(|column| {
                        let scale = scales[expert * scale_rows * scale_columns
                            + (row / 32) * scale_columns
                            + column / 64];
                        e4m3(weight[(expert * rows + row) * columns + column])
                            * scale
                            * input[token * columns + column].to_f32()
                    })
                    .sum::<f32>()
            };
            let value = actual[assignment * rows + row].to_f32();
            assert!(
                (value - expected).abs() <= 1e-2 * expected.abs().max(1e-2),
                "assignment {assignment} row {row}: {value} vs {expected}"
            );
        }
    }
    Ok(())
}

#[test]
fn rejects_unaligned_geometry() {
    let spec = Float8ExpertSpec {
        input_rows: 1,
        selections_per_input: 1,
        experts: 1,
        input_features: 128,
        output_features: 128,
        block: Float8ScaleBlock { rows: 128, columns: 128 },
    };
    assert!(spec.validate().is_ok());
    assert!(Float8ExpertSpec { input_features: 120, ..spec }.validate().is_err());
    assert!(
        Float8ExpertSpec {
            block: Float8ScaleBlock { rows: 128, columns: 72 },
            ..spec
        }
        .validate()
        .is_err()
    );
}

struct Fixture {
    context: Context,
    stream: Stream,
    pool: MemoryPool,
    compiler: Compiler,
}

impl Fixture {
    fn new() -> Result<Self> {
        let driver = Driver::initialize()?;
        let device = driver.devices()?.into_iter().next().ok_or(mircuda::Error::InvalidLaunch)?;
        let context = driver.create_context(device)?;
        Ok(Self {
            stream: context.create_stream()?,
            pool: context.default_memory_pool()?,
            compiler: Compiler::with_include_paths(
                context.clone(),
                [PathBuf::from("/usr/local/cuda/include")],
            )?,
            context,
        })
    }

    fn copy<T: DeviceElement + Copy>(&self, values: &[T]) -> Result<DeviceBuffer<T>> {
        let mut host = self.context.allocate_pinned::<T>(values.len())?;
        host.copy_from_slice(values)?;
        let mut device = self.pool.allocate::<T>(&self.stream, values.len())?;
        self.stream.copy_to_device(&mut host, &mut device)?;
        Ok(device)
    }

    fn read<T: DeviceElement + Copy>(&self, values: &DeviceBuffer<T>) -> Result<Vec<T>> {
        let mut host = self.context.allocate_pinned::<T>(values.len())?;
        self.stream.copy_to_host(values, &mut host)?;
        Ok(host.to_vec()?)
    }
}
