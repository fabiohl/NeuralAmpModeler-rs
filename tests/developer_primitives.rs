// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Regression guards for developer-facing primitives.
//!
//! These integration tests pin the public surface of the A2 runtime weight
//! update APIs, host-precomputed FiLM modulation, memory/state introspection
//! helpers, typed loader causes, retained model data, and coupled SRI bank
//! primitives. Removing or narrowing any of these items must fail this test
//! target at compile time; the behavioural checks keep the surviving entry
//! points from becoming inert stubs.

use neural_amp_modeler_rs::common::diagnostics::NamErrorCode;
use neural_amp_modeler_rs::dsp::oversample::{
    OversampleEngine, OversampleFactor, SriModelBank, deinterleave_x2, deinterleave_x4,
    reinterleave_x2, reinterleave_x4,
};
use neural_amp_modeler_rs::loader::nam_json::parse_nam_json;
use neural_amp_modeler_rs::loader::{
    JsonError, LoadError, LoadFailure, ModelLoader, PrewarmPolicy,
};
use neural_amp_modeler_rs::math::common::AlignedVec;
use neural_amp_modeler_rs::models::a2::{
    A2WeightCrossfadeScratch, A2WeightUpdateError, ActivationType, FiLMConfig, FiLMLayer,
    FiLMModulationError, GatingMode, WaveNetA2, WaveNetA2Cascade, WaveNetA2Dyn, a2_weight_count,
};
use neural_amp_modeler_rs::models::wavenet::{PostStackHead, WaveNetModel, WaveNetModelDyn};
use neural_amp_modeler_rs::models::{ModelError, StaticModel};
use neural_amp_modeler_rs::testing::fixtures::model_path;
use neural_amp_modeler_rs::{ChannelMode, SystemSnapshot};

fn assert_fn<F>(_: F) {}
fn assert_error<T: std::error::Error + Send + Sync + 'static>() {}
fn assert_copy_eq<T: Copy + Clone + PartialEq + Eq>() {}

fn a2_dyn(weights: &[f32]) -> WaveNetA2Dyn {
    let mut model = WaveNetA2Dyn::new(
        1,
        3,
        3,
        1,
        3,
        3,
        1,
        &[2],
        &[1],
        vec![ActivationType::Tanh],
        vec![GatingMode::None],
        vec![None],
    )
    .expect("dynamic A2 fixture must build");
    model.set_weights(weights).expect("weights must load");
    model
}

fn cascade_array(input_channels: usize, channels: usize, head_size: usize) -> WaveNetA2Dyn {
    WaveNetA2Dyn::new(
        input_channels,
        channels,
        channels,
        head_size,
        channels,
        channels,
        1,
        &[2],
        &[1],
        vec![ActivationType::Tanh],
        vec![GatingMode::None],
        vec![None],
    )
    .expect("cascade array must build")
}

fn load_fixture_model(filename: &str) -> StaticModel {
    let sys = SystemSnapshot::capture();
    let pair = ModelLoader::from_path(model_path(filename))
        .channel_mode(ChannelMode::Mono)
        .prewarm(PrewarmPolicy::SkipInitial)
        .load(&sys)
        .unwrap_or_else(|err| panic!("fixture {filename} must load: {err}"));
    *pair.model_l.expect("fixture must have a left model")
}

#[test]
fn runtime_weight_update_public_surface_is_pinned() {
    assert_fn::<fn(&mut WaveNetA2<3>, &[f32]) -> Result<(), A2WeightUpdateError>>(
        WaveNetA2::<3>::update_weights,
    );
    assert_fn::<fn(&mut WaveNetA2<8>, &[f32]) -> Result<(), A2WeightUpdateError>>(
        WaveNetA2::<8>::update_weights,
    );
    assert_fn::<fn(&mut WaveNetA2Dyn, &[f32]) -> Result<(), A2WeightUpdateError>>(
        WaveNetA2Dyn::update_weights,
    );
    assert_fn::<fn(&mut WaveNetA2Cascade, &[f32], f32) -> Result<(), A2WeightUpdateError>>(
        WaveNetA2Cascade::update_weights,
    );
    assert_fn::<fn(&WaveNetA2Dyn) -> Result<usize, A2WeightUpdateError>>(
        WaveNetA2Dyn::runtime_weight_count,
    );
    assert_fn::<fn(&WaveNetA2Cascade) -> Result<usize, A2WeightUpdateError>>(
        WaveNetA2Cascade::runtime_weight_count,
    );
    assert_fn::<fn(&mut WaveNetA2<3>, &[f32]) -> Result<(), ModelError>>(
        WaveNetA2::<3>::try_set_weights_finite,
    );
    assert_fn::<fn(&mut WaveNetA2<8>, &[f32]) -> Result<(), ModelError>>(
        WaveNetA2::<8>::try_set_weights_finite,
    );
    assert_fn::<fn(&mut WaveNetA2Dyn, &[f32]) -> Result<(), ModelError>>(
        WaveNetA2Dyn::try_set_weights_finite,
    );
    assert_fn::<fn(&WaveNetA2Dyn, usize) -> Result<A2WeightCrossfadeScratch, ModelError>>(
        WaveNetA2Dyn::prepare_weight_crossfade_scratch,
    );
    assert_fn::<
        fn(
            &mut WaveNetA2Dyn,
            &[f32],
            &[f32],
            &mut [f32],
            &mut A2WeightCrossfadeScratch,
        ) -> Result<(), A2WeightUpdateError>,
    >(WaveNetA2Dyn::update_weights_crossfaded);
    assert_fn::<fn(&A2WeightCrossfadeScratch) -> usize>(A2WeightCrossfadeScratch::max_block);
    assert_fn::<fn(&A2WeightCrossfadeScratch) -> usize>(A2WeightCrossfadeScratch::expected_weights);
    assert_fn::<fn(&A2WeightCrossfadeScratch) -> usize>(A2WeightCrossfadeScratch::memory_bytes);

    assert_copy_eq::<A2WeightUpdateError>();
    assert_error::<A2WeightUpdateError>();
    let variants = [
        A2WeightUpdateError::NotLoaded,
        A2WeightUpdateError::UnsupportedTopology,
        A2WeightUpdateError::WeightCountMismatch {
            expected: 2,
            actual: 1,
        },
        A2WeightUpdateError::NonFiniteHeadScale,
        A2WeightUpdateError::NonFiniteWeight { index: 3 },
        A2WeightUpdateError::ScratchMismatch,
    ];
    assert_eq!(
        variants[2],
        A2WeightUpdateError::WeightCountMismatch {
            expected: 2,
            actual: 1
        }
    );
}

#[test]
fn runtime_weight_updates_work_across_a2_variants() {
    fn static_roundtrip<const CH: usize>(initial: &[f32], next: &[f32]) {
        let mut model = WaveNetA2::<CH>::new().expect("static A2 must allocate");
        let mut control = WaveNetA2::<CH>::new().expect("control A2 must allocate");
        model
            .try_set_weights_finite(initial)
            .expect("finite weights must load");
        control
            .try_set_weights_finite(initial)
            .expect("control weights must load");
        model.set_max_buffer_size(16).expect("block size must set");
        control
            .set_max_buffer_size(16)
            .expect("block size must set");
        let input = [0.25f32; 8];
        let mut before = [0.0f32; 8];
        let mut before_control = [0.0f32; 8];
        model.process(&input, &mut before);
        control.process(&input, &mut before_control);
        assert_eq!(before.map(f32::to_bits), before_control.map(f32::to_bits));

        let expected = initial.len();
        assert_eq!(
            model.update_weights(&initial[..expected - 1]),
            Err(A2WeightUpdateError::WeightCountMismatch {
                expected,
                actual: expected - 1,
            })
        );
        let mut bad = next.to_vec();
        bad[0] = f32::NAN;
        assert_eq!(
            model.update_weights(&bad),
            Err(A2WeightUpdateError::NonFiniteWeight { index: 0 })
        );

        model.update_weights(next).expect("update must succeed");
        let mut after = [0.0f32; 8];
        let mut after_control = [0.0f32; 8];
        model.process(&input, &mut after);
        control.process(&input, &mut after_control);
        assert!(after.iter().all(|v| v.is_finite()));
        assert_ne!(
            after.map(f32::to_bits),
            after_control.map(f32::to_bits),
            "updated coefficients must reach the processing path"
        );
    }

    static_roundtrip::<3>(
        &vec![0.01; a2_weight_count::<3>()],
        &vec![-0.02; a2_weight_count::<3>()],
    );
    static_roundtrip::<8>(
        &vec![0.01; a2_weight_count::<8>()],
        &vec![-0.02; a2_weight_count::<8>()],
    );

    let mut unloaded = WaveNetA2Dyn::new(
        1,
        3,
        3,
        1,
        3,
        3,
        1,
        &[2],
        &[1],
        vec![ActivationType::Tanh],
        vec![GatingMode::None],
        vec![None],
    )
    .expect("dynamic A2 must allocate");
    assert_eq!(
        unloaded.runtime_weight_count(),
        Err(A2WeightUpdateError::NotLoaded)
    );
    assert_eq!(
        unloaded.update_weights(&[0.0; 44]),
        Err(A2WeightUpdateError::NotLoaded)
    );

    let initial = vec![0.01f32; 44];
    let next = vec![-0.02f32; 44];
    let mut model = a2_dyn(&initial);
    let mut control = a2_dyn(&initial);
    assert_eq!(model.runtime_weight_count(), Ok(44));
    for model in [&mut model, &mut control] {
        model.set_max_buffer_size(16).expect("block size must set");
    }
    let input = [0.25f32; 8];
    let mut before = [0.0f32; 8];
    let mut before_control = [0.0f32; 8];
    model.process(&input, &mut before);
    control.process(&input, &mut before_control);
    assert_eq!(before.map(f32::to_bits), before_control.map(f32::to_bits));
    model
        .update_weights(&next)
        .expect("dynamic update must succeed");
    let mut after = [0.0f32; 8];
    let mut after_control = [0.0f32; 8];
    model.process(&input, &mut after);
    control.process(&input, &mut after_control);
    assert!(after.iter().all(|v| v.is_finite()));
    assert_ne!(
        after.map(f32::to_bits),
        after_control.map(f32::to_bits),
        "updated dynamic coefficients must reach processing"
    );

    let mut crossfade_model = a2_dyn(&initial);
    crossfade_model
        .set_max_buffer_size(8)
        .expect("block size must set");
    let mut scratch = crossfade_model
        .prepare_weight_crossfade_scratch(8)
        .expect("crossfade scratch must prepare");
    assert_eq!(scratch.max_block(), 8);
    assert_eq!(scratch.expected_weights(), 44);
    assert!(scratch.memory_bytes() > 0);
    let mut output = [0.0f32; 8];
    crossfade_model
        .update_weights_crossfaded(&next, &input, &mut output, &mut scratch)
        .expect("crossfaded update must succeed");
    assert!(output.iter().all(|v| v.is_finite()));
    assert_eq!(
        crossfade_model.update_weights_crossfaded(&next, &[0.0; 9], &mut [0.0; 9], &mut scratch,),
        Err(A2WeightUpdateError::ScratchMismatch)
    );

    let mut first = cascade_array(1, 3, 3);
    let mut second = cascade_array(3, 3, 1);
    let first_weights = vec![0.01f32; 51];
    let second_weights = vec![0.01f32; 50];
    first
        .set_weights(&first_weights)
        .expect("first array loads");
    second
        .set_weights(&second_weights)
        .expect("second array loads");
    let mut cascade =
        WaveNetA2Cascade::try_new(vec![first, second], None, 1).expect("cascade must build");
    assert_eq!(cascade.runtime_weight_count(), Ok(101));
    let mut combined = Vec::with_capacity(101);
    combined.extend_from_slice(&first_weights);
    combined.extend_from_slice(&second_weights);
    cascade
        .update_weights(&combined, 0.5)
        .expect("cascade update must succeed");
    assert_eq!(
        cascade.update_weights(&combined, f32::NAN),
        Err(A2WeightUpdateError::NonFiniteHeadScale)
    );
    assert_eq!(
        cascade.update_weights(&combined[..100], 0.5),
        Err(A2WeightUpdateError::WeightCountMismatch {
            expected: 101,
            actual: 100,
        })
    );
    assert!(cascade.memory_bytes() > 0);
}

#[test]
fn precomputed_film_public_surface_is_pinned() {
    assert_fn::<fn(&mut FiLMLayer, &[f32], &[f32]) -> Result<(), FiLMModulationError>>(
        FiLMLayer::set_precomputed_modulation,
    );
    assert_fn::<fn(&mut FiLMLayer)>(FiLMLayer::use_conditioned_modulation);
    assert_fn::<fn(&FiLMLayer) -> bool>(FiLMLayer::has_precomputed_modulation);
    assert_fn::<fn(&FiLMLayer) -> usize>(FiLMLayer::memory_bytes);

    assert_fn::<fn(&WaveNetA2<3>) -> Result<usize, FiLMModulationError>>(
        WaveNetA2::<3>::activation_modulation_size,
    );
    assert_fn::<fn(&mut WaveNetA2<3>, &[f32], &[f32]) -> Result<(), FiLMModulationError>>(
        WaveNetA2::<3>::set_activation_modulation,
    );
    assert_fn::<fn(&mut WaveNetA2<3>) -> Result<(), FiLMModulationError>>(
        WaveNetA2::<3>::resume_activation_conditioning,
    );
    assert_fn::<fn(&WaveNetA2<8>) -> Result<usize, FiLMModulationError>>(
        WaveNetA2::<8>::activation_modulation_size,
    );
    assert_fn::<fn(&mut WaveNetA2<8>, &[f32], &[f32]) -> Result<(), FiLMModulationError>>(
        WaveNetA2::<8>::set_activation_modulation,
    );
    assert_fn::<fn(&mut WaveNetA2<8>) -> Result<(), FiLMModulationError>>(
        WaveNetA2::<8>::resume_activation_conditioning,
    );
    assert_fn::<fn(&WaveNetA2Dyn) -> Result<usize, FiLMModulationError>>(
        WaveNetA2Dyn::activation_modulation_size,
    );
    assert_fn::<fn(&mut WaveNetA2Dyn, &[f32], &[f32]) -> Result<(), FiLMModulationError>>(
        WaveNetA2Dyn::set_activation_modulation,
    );
    assert_fn::<fn(&mut WaveNetA2Dyn) -> Result<(), FiLMModulationError>>(
        WaveNetA2Dyn::resume_activation_conditioning,
    );
    assert_fn::<fn(&WaveNetA2Cascade) -> Result<usize, FiLMModulationError>>(
        WaveNetA2Cascade::activation_modulation_size,
    );
    assert_fn::<fn(&mut WaveNetA2Cascade, &[f32], &[f32]) -> Result<(), FiLMModulationError>>(
        WaveNetA2Cascade::set_activation_modulation,
    );
    assert_fn::<fn(&mut WaveNetA2Cascade) -> Result<(), FiLMModulationError>>(
        WaveNetA2Cascade::resume_activation_conditioning,
    );

    assert_copy_eq::<FiLMModulationError>();
    assert_error::<FiLMModulationError>();
    let variants = [
        FiLMModulationError::NotPrepared,
        FiLMModulationError::InvalidTopology,
        FiLMModulationError::SizeMismatch {
            expected: 3,
            scales: 2,
            shifts: 3,
        },
        FiLMModulationError::NonFiniteScale { index: 1 },
        FiLMModulationError::NonFiniteShift { index: 2 },
    ];
    assert_eq!(
        variants[2],
        FiLMModulationError::SizeMismatch {
            expected: 3,
            scales: 2,
            shifts: 3
        }
    );
}

#[test]
fn precomputed_film_layer_and_model_entry_points_work() {
    let mut layer = FiLMLayer::load(
        FiLMConfig {
            active: true,
            shift: true,
            groups: 1,
        },
        2,
        3,
        vec![0.1; 12],
        vec![0.2; 6],
    )
    .expect("FiLM layer must load");
    assert!(!layer.has_precomputed_modulation());
    assert_eq!(
        layer.set_precomputed_modulation(&[1.0; 2], &[0.0; 3]),
        Err(FiLMModulationError::SizeMismatch {
            expected: 3,
            scales: 2,
            shifts: 3
        })
    );
    assert_eq!(
        layer.set_precomputed_modulation(&[f32::NAN; 3], &[0.0; 3]),
        Err(FiLMModulationError::NonFiniteScale { index: 0 })
    );
    layer
        .set_precomputed_modulation(&[2.0; 3], &[0.25; 3])
        .expect("override must install");
    assert!(layer.has_precomputed_modulation());
    let mut samples = [0.5f32; 3];
    // SAFETY: the layer was loaded with cond_size=2 and channels=3.
    unsafe { layer.process(&mut samples, &[0.0, 0.0]) };
    assert_eq!(samples, [1.25; 3]);
    layer.use_conditioned_modulation();
    assert!(!layer.has_precomputed_modulation());

    let mut dynamic = match load_fixture_model("wavenet_a2_max.nam") {
        StaticModel::WavenetA2Dyn(model) => *model,
        _ => panic!("wavenet_a2_max.nam must load as dynamic A2"),
    };
    let features = dynamic
        .activation_modulation_size()
        .expect("activation-pre FiLM must be prepared");
    assert!(features > 0);
    let scales = vec![1.5f32; features];
    let shifts = vec![0.1f32; features];
    dynamic
        .set_activation_modulation(&scales, &shifts)
        .expect("model override must install");
    let input = [0.1f32; 8];
    let mut output = [0.0f32; 8];
    dynamic.process(&input, &mut output);
    assert!(output.iter().all(|v| v.is_finite()));
    dynamic
        .resume_activation_conditioning()
        .expect("resume must restore projections");
    let bad_scales = [0.0f32; 1];
    let bad_shifts = vec![0.0f32; features];
    assert_eq!(
        dynamic.set_activation_modulation(&bad_scales, &bad_shifts),
        Err(FiLMModulationError::SizeMismatch {
            expected: features,
            scales: 1,
            shifts: features
        })
    );

    let mut cascade =
        WaveNetA2Cascade::try_new(vec![dynamic], None, 1).expect("cascade must build");
    let cascade_features = cascade
        .activation_modulation_size()
        .expect("cascade activation-pre FiLM must be prepared");
    assert_eq!(cascade_features, features);
    cascade
        .set_activation_modulation(&scales, &shifts)
        .expect("cascade override must install");
    cascade
        .resume_activation_conditioning()
        .expect("cascade resume must succeed");

    let mut static_model = WaveNetA2::<3>::new().expect("static A2 must allocate");
    assert_eq!(
        static_model.activation_modulation_size(),
        Err(FiLMModulationError::NotPrepared)
    );
    assert_eq!(
        static_model.resume_activation_conditioning(),
        Err(FiLMModulationError::NotPrepared)
    );
}

#[test]
fn memory_and_state_introspection_surface_is_pinned() {
    assert_fn::<fn(&StaticModel) -> usize>(StaticModel::memory_bytes);
    assert_fn::<fn(&StaticModel) -> usize>(StaticModel::buffer_state_count);
    assert_fn::<fn(&WaveNetModel<16, 3, 8>) -> usize>(WaveNetModel::<16, 3, 8>::memory_bytes);
    assert_fn::<fn(&WaveNetModel<16, 3, 8>) -> usize>(WaveNetModel::<16, 3, 8>::buffer_state_count);
    assert_fn::<fn(&WaveNetModelDyn) -> usize>(WaveNetModelDyn::memory_bytes);
    assert_fn::<fn(&WaveNetModelDyn) -> usize>(WaveNetModelDyn::buffer_state_count);
    assert_fn::<fn(&PostStackHead) -> usize>(PostStackHead::memory_bytes);
    assert_fn::<fn(&WaveNetA2<3>) -> usize>(WaveNetA2::<3>::memory_bytes);
    assert_fn::<fn(&WaveNetA2<8>) -> usize>(WaveNetA2::<8>::memory_bytes);
    assert_fn::<fn(&WaveNetA2Dyn) -> usize>(WaveNetA2Dyn::memory_bytes);
    assert_fn::<fn(&WaveNetA2Cascade) -> usize>(WaveNetA2Cascade::memory_bytes);
    assert_fn::<fn(&FiLMLayer) -> usize>(FiLMLayer::memory_bytes);
    assert_fn::<fn(&OversampleEngine) -> usize>(OversampleEngine::memory_bytes);
    assert_fn::<fn(&SriModelBank) -> usize>(SriModelBank::memory_bytes);
    assert_fn::<fn(&AlignedVec<f32>) -> usize>(AlignedVec::<f32>::memory_bytes);

    let aligned = AlignedVec::<f32>::new(16, 0.0).expect("aligned buffer must allocate");
    assert_eq!(
        aligned.memory_bytes(),
        aligned.cap() * std::mem::size_of::<f32>()
    );

    let standard = load_fixture_model("BossWN-standard.nam");
    assert!(standard.buffer_state_count() > 0);
    assert!(standard.memory_bytes() > 0);
    match &standard {
        StaticModel::WavenetStandard(model) => {
            assert_eq!(standard.buffer_state_count(), model.buffer_state_count());
            assert_eq!(standard.memory_bytes(), model.memory_bytes());
            assert!(model.memory_bytes() > 0);
        }
        _ => panic!("BossWN-standard.nam must load as WaveNet Standard"),
    }

    let engine = OversampleEngine::new(OversampleFactor::X4, 64).expect("oversampler must build");
    assert!(engine.memory_bytes() > 0);

    let dynamic = a2_dyn(&[0.01; 44]);
    assert!(dynamic.memory_bytes() > 0);
    let cascade =
        WaveNetA2Cascade::try_new(vec![a2_dyn(&[0.01; 44])], None, 1).expect("cascade must build");
    assert!(cascade.memory_bytes() > 0);
}

#[test]
fn typed_loader_failure_and_retained_model_data_are_pinned() {
    assert_fn::<
        fn(
            ModelLoader<'static>,
            &'static SystemSnapshot,
        ) -> Result<neural_amp_modeler_rs::loader::LoadedModelPair, LoadFailure>,
    >(ModelLoader::load_detailed);
    assert_fn::<fn(&LoadFailure) -> &LoadError>(LoadFailure::error);
    assert_fn::<fn(LoadFailure) -> LoadError>(LoadFailure::into_error);
    assert_fn::<fn(&LoadFailure) -> NamErrorCode>(LoadFailure::code);
    assert_fn::<fn(&LoadFailure) -> Option<&(dyn std::error::Error + 'static)>>(LoadFailure::cause);
    assert_error::<LoadFailure>();

    let sys = SystemSnapshot::capture();
    let invalid = br#"{"version":"0.5.0","architecture":"LSTM","config":{"num_layers":1,"input_size":1,"hidden_size":8},"weights":[1e39],"sample_rate":48000}"#;
    let failure = ModelLoader::from_bytes_named(invalid, "guard.nam")
        .load_detailed(&sys)
        .expect_err("non-finite fixture must fail");
    assert_eq!(failure.code(), NamErrorCode::NamJsonWeightNotFinite);
    assert!(matches!(failure.error(), LoadError::NonFiniteWeights));
    assert!(
        failure
            .cause()
            .and_then(|cause| cause.downcast_ref::<JsonError>())
            .is_some(),
        "typed JSON cause must stay reachable"
    );
    let legacy: LoadError = failure.into();
    assert_eq!(legacy.code(), NamErrorCode::NamJsonWeightNotFinite);
    let prelude_failure: neural_amp_modeler_rs::prelude::LoadFailure =
        LoadFailure::from(LoadError::ModelTooLarge);
    assert_eq!(prelude_failure.code(), NamErrorCode::ModelTooLarge);

    let mut pair = ModelLoader::from_path(model_path("BossWN-standard.nam"))
        .channel_mode(ChannelMode::Mono)
        .prewarm(PrewarmPolicy::SkipInitial)
        .load(&sys)
        .expect("fixture must load");
    assert!(pair.model_data.is_some());
    assert!(pair.model_data().is_some());
    let data = pair
        .take_model_data()
        .expect("retained data must be available");
    assert_eq!(data.architecture, "WaveNet");
    assert!(!data.weights.is_empty());
    assert!(pair.model_data().is_none());
    assert!(pair.model_data.is_none());
}

#[test]
fn coupled_sri_bank_and_phase_kernels_surface_is_pinned() {
    assert_fn::<fn(&SriModelBank) -> bool>(SriModelBank::is_coupled_1x2);
    assert_fn::<fn(&SriModelBank) -> bool>(SriModelBank::is_sri_supported);
    assert_fn::<fn(&SriModelBank) -> usize>(SriModelBank::out_channels);
    assert_fn::<
        fn(
            &mut SriModelBank,
            &[f32],
            &mut [f32],
            &mut [f32],
            Option<&neural_amp_modeler_rs::common::spsc::RtStatusFlags>,
        ) -> usize,
    >(SriModelBank::process_1to2);
    assert_fn::<fn(&[f32], &mut [f32], &mut [f32])>(deinterleave_x2);
    assert_fn::<fn(&[f32], &[f32], &mut [f32])>(reinterleave_x2);
    assert_fn::<fn(&[f32], &mut [f32], &mut [f32], &mut [f32], &mut [f32])>(deinterleave_x4);
    assert_fn::<fn(&[f32], &[f32], &[f32], &[f32], &mut [f32])>(reinterleave_x4);

    let interleaved: Vec<f32> = (0..32).map(|i| i as f32).collect();
    let mut p0 = [0.0f32; 8];
    let mut p1 = [0.0f32; 8];
    let mut p2 = [0.0f32; 8];
    let mut p3 = [0.0f32; 8];
    deinterleave_x4(&interleaved, &mut p0, &mut p1, &mut p2, &mut p3);
    let mut roundtrip = [0.0f32; 32];
    reinterleave_x4(&p0, &p1, &p2, &p3, &mut roundtrip);
    assert_eq!(roundtrip, interleaved.as_slice());

    let interleaved_x2: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let mut q0 = [0.0f32; 8];
    let mut q1 = [0.0f32; 8];
    deinterleave_x2(&interleaved_x2, &mut q0, &mut q1);
    let mut roundtrip_x2 = [0.0f32; 16];
    reinterleave_x2(&q0, &q1, &mut roundtrip_x2);
    assert_eq!(roundtrip_x2, interleaved_x2.as_slice());

    let json = std::fs::read_to_string(model_path("linear_1x2.nam"))
        .expect("linear_1x2.nam must be readable");
    let data = parse_nam_json(&json).expect("linear_1x2.nam must parse");
    let mut bank = SriModelBank::from_config(&data, OversampleFactor::Off, 64)
        .expect("coupled bank must build");
    assert_eq!(bank.out_channels(), 2);
    assert!(bank.is_coupled_1x2());
    assert!(bank.is_sri_supported());
    assert!(bank.memory_bytes() > 0);
    let input = [0.1f32; 8];
    let mut left = [0.0f32; 8];
    let mut right = [0.0f32; 8];
    let written = bank.process_1to2(&input, &mut left, &mut right, None);
    assert_eq!(written, 8);
    assert!(left.iter().all(|v| v.is_finite()));
    assert!(right.iter().all(|v| v.is_finite()));
}
