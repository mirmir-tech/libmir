use runtime::backend::{DeviceSampling, SamplingLogits, TokenMask};

use super::{supports_device_token, unmasked};

fn masked(sampling: DeviceSampling) -> runtime::Result<SamplingLogits> {
    let mask = TokenMask::new(vec![u32::MAX; 4], 100)?;
    Ok(SamplingLogits::Masked { mask, sampling })
}

/// Masked rows sample on the device, as the unmasked policy their mask asks
/// for once its bias is applied.
#[test]
fn masked_rows_sample_as_their_unmasked_policy() -> runtime::Result<()> {
    assert!(supports_device_token(&masked(DeviceSampling::Greedy)?));
    assert_eq!(unmasked(&masked(DeviceSampling::Greedy)?), SamplingLogits::None);
    let nucleus = DeviceSampling::Random {
        temperature: 0.7,
        top_p: 0.9,
        top_k: 0,
        draw: 0.25,
    };
    assert_eq!(
        unmasked(&masked(nucleus)?),
        SamplingLogits::Sample {
            vocab_size: 100,
            temperature: 0.7,
            top_p: 0.9,
            top_k: 100,
            draw: 0.25
        }
    );
    let bounded = DeviceSampling::Random {
        temperature: 1.0,
        top_p: 1.0,
        top_k: 500,
        draw: 0.5,
    };
    assert!(matches!(unmasked(&masked(bounded)?), SamplingLogits::Sample { top_k: 100, .. }));
    assert_eq!(unmasked(&SamplingLogits::Full), SamplingLogits::Full);
    Ok(())
}
