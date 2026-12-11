use models::weights::{
    BlockQuantization, ExpertProjectionRole, Float8ActivationScale, Float8Format,
    Float8ParameterDType, Float8Quantization, Float8ScaleGranularity, Float8ScaleMode, LayerSlot,
    LayerTensorRole, RoutedExpertBindings, TensorBinding, TensorPacking, TensorStorage,
};

use super::{IndividualBank, RoutedExpertLoader};
use crate::metal::MetalDecoderRuntime;

fn dense() -> TensorStorage {
    TensorStorage::Dense {
        dtype: models::weights::DenseDType::Bf16,
        bias: None,
    }
}

fn nvfp4() -> TensorStorage {
    TensorStorage::BlockQuantized {
        format: BlockQuantization::NVFP4,
        scales: "scales".into(),
        global_scale: None,
        input_scale: None,
        bias: None,
        packing: TensorPacking::Separate,
    }
}

/// Qwen3.6's official FP8 experts: E4M3 with a BF16 grid of 128 × 128
/// multiplier blocks and dynamic activations.
fn float8(activation_scale: Float8ActivationScale) -> TensorStorage {
    TensorStorage::Float8 {
        format: Float8Quantization {
            format: Float8Format::E4M3,
            scale_mode: Float8ScaleMode::Multiplier,
            scale_granularity: Float8ScaleGranularity::BlockGrid {
                output_groups: 1,
                input_groups: 1,
                output_block_size: Some(128),
                input_block_size: Some(128),
            },
            scale_dtype: Some(Float8ParameterDType::BF16),
            activation_scale,
            input_scale_dtype: None,
        },
        scale: Some("weight_scale_inv".into()),
        input_scale: None,
        bias: None,
    }
}

fn expert(
    expert: usize,
    projection: ExpertProjectionRole,
    storage: TensorStorage,
) -> TensorBinding {
    TensorBinding {
        role: LayerSlot::Decoder(0)
            .role(LayerTensorRole::ExpertProjection { expert: Some(expert), projection }),
        source: format!("experts.{expert}.{projection:?}"),
        shape: vec![8, 16],
        logical_shape: None,
        transforms: Vec::new(),
        storage,
    }
}

fn individual(storage: &dyn Fn(usize) -> TensorStorage) -> Vec<TensorBinding> {
    (0..2)
        .flat_map(|index| {
            [ExpertProjectionRole::Gate, ExpertProjectionRole::Up, ExpertProjectionRole::Down]
                .map(|projection| expert(index, projection, storage(index)))
        })
        .collect()
}

fn experts(tensors: &[TensorBinding]) -> RoutedExpertBindings<'_> {
    RoutedExpertBindings::Individual { tensors, layer: LayerSlot::Decoder(0) }
}

/// Per-expert banks stack dense, NVFP4, packed-integer and dynamic E4M3
/// storage, each bank in one storage.
#[test]
fn an_individual_bank_is_one_storage() {
    let bank = |tensors: &[TensorBinding]| {
        IndividualBank::of(&experts(tensors).individual(ExpertProjectionRole::Up))
    };
    assert_eq!(bank(&individual(&|_| dense())), Some(IndividualBank::Dense));
    assert_eq!(bank(&individual(&|_| nvfp4())), Some(IndividualBank::NvFp4));
    assert_eq!(
        bank(&individual(&|index| if index == 0 {
            dense()
        } else {
            nvfp4()
        })),
        None
    );
    let dynamic = float8(Float8ActivationScale::DynamicToken);
    assert_eq!(bank(&individual(&|_| dynamic.clone())), Some(IndividualBank::Float8));
    // A static activation scale would be dropped by the affine bank.
    let fixed = float8(Float8ActivationScale::StaticTensor);
    assert_eq!(bank(&individual(&|_| fixed.clone())), None);
    assert_eq!(IndividualBank::of(&[]), None);
}

/// Dense experts stored per expert run where their runtime stacks them,
/// and are refused by GPT-OSS's clamped loader, which reads stacked experts
/// only; ungated stacked experts run only on the state-space hybrid.
#[test]
fn each_runtime_admits_the_expert_layouts_its_loader_reads() {
    let tensors = individual(&|_| dense());
    let gated = RoutedExpertLoader::of(MetalDecoderRuntime::Dense);
    assert_eq!(gated, Some(RoutedExpertLoader::Gated));
    assert!(gated.is_some_and(|loader| loader.loads(experts(&tensors))));
    let clamped = RoutedExpertLoader::of(MetalDecoderRuntime::ClampedRouted);
    assert!(clamped.is_some_and(|loader| !loader.loads(experts(&tensors))));
    let ungated = expert(0, ExpertProjectionRole::Up, dense());
    let down = expert(0, ExpertProjectionRole::Down, dense());
    let stacked = RoutedExpertBindings::UngatedStacked { up: &ungated, down: &down };
    assert!(!RoutedExpertLoader::Gated.loads(stacked));
    assert!(!RoutedExpertLoader::GatedStacked.loads(stacked));
    assert!(RoutedExpertLoader::Ungated.loads(stacked));
    let state_space = RoutedExpertLoader::of(MetalDecoderRuntime::StateSpaceHybrid);
    assert!(state_space.is_some_and(|loader| loader.loads(experts(&tensors))));
    assert_eq!(RoutedExpertLoader::of(MetalDecoderRuntime::DenseAndRouted), None);
}
