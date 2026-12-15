// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Tests for the fluent [`ModelLoader`] and the host-facing helpers of [`LoadedModelPair`].

use std::path::Path;

use crate::common::diagnostics::SystemSnapshot;
use crate::dsp::calibration::ModelCalibrationMeta;
use crate::dsp::oversample::OversampleFactor;
use crate::loader::{ChannelMode, LoadOptions, ModelLoader, PrewarmPolicy, load_and_build_model};
use crate::models::{ModelGeometryError, StaticModel};

const MONO_LINEAR_JSON: &[u8] = br#"{"version":"0.7.0","architecture":"Linear",
    "config":{"receptive_field":1,"bias":false},"weights":[1.0]}"#;

fn fixture(name: &str) -> std::path::PathBuf {
    crate::testing::fixtures::model_path(name)
}

#[test]
fn channel_mode_default_is_mono_and_legacy_bool_maps_to_dual_mono() {
    assert_eq!(ChannelMode::default(), ChannelMode::Mono);
    assert_eq!(ChannelMode::from_dual_mono(false), ChannelMode::Mono);
    assert_eq!(ChannelMode::from_dual_mono(true), ChannelMode::DualMono);
}

#[test]
fn prewarm_policy_default_runs_initial_pass() {
    assert_eq!(PrewarmPolicy::default(), PrewarmPolicy::Default);
    assert_ne!(PrewarmPolicy::SkipInitial, PrewarmPolicy::Force);
}

#[test]
fn mono_mode_builds_left_only() {
    let sys = SystemSnapshot::capture();
    let pair = ModelLoader::from_path(fixture("wavenet.nam"))
        .channel_mode(ChannelMode::Mono)
        .load(&sys)
        .expect("wavenet.nam must load");

    assert!(pair.model_l.is_some());
    assert!(pair.model_r.is_none());
}

#[test]
fn dual_mono_mode_builds_independent_right_replica_for_mono_model() {
    let sys = SystemSnapshot::capture();
    let pair = ModelLoader::from_path(fixture("wavenet.nam"))
        .channel_mode(ChannelMode::DualMono)
        .load(&sys)
        .expect("wavenet.nam must load");

    assert!(pair.model_r.is_some());
}

#[test]
fn coupled_stereo_model_suppresses_right_replica_even_in_dual_mono() {
    let sys = SystemSnapshot::capture();
    let pair = ModelLoader::from_path(fixture("linear_1x2.nam"))
        .channel_mode(ChannelMode::DualMono)
        .load(&sys)
        .expect("linear_1x2.nam must load");

    assert_eq!(pair.mono().map(|m| m.num_output_channels()), Some(2));
    assert!(pair.model_r.is_none());
    assert!(pair.validate_host_geometry().is_ok());
}

#[test]
fn validate_host_geometry_accepts_mono_and_rejects_two_inputs() {
    let sys = SystemSnapshot::capture();
    let mono = ModelLoader::from_bytes(MONO_LINEAR_JSON)
        .load(&sys)
        .expect("synthetic mono model must load");
    assert_eq!(mono.validate_host_geometry(), Ok(()));

    let two_in = ModelLoader::from_path(fixture("linear_2x1.nam"))
        .load(&sys)
        .expect("linear_2x1.nam must load");
    assert_eq!(
        two_in.validate_host_geometry(),
        Err(ModelGeometryError::UnsupportedHostLayout {
            in_channels: 2,
            out_channels: 1,
        })
    );
}

#[test]
fn validate_host_geometry_accepts_container_with_consistent_submodels() {
    let sys = SystemSnapshot::capture();
    let pair = ModelLoader::from_path(fixture("slimmable_container.nam"))
        .load(&sys)
        .expect("slimmable_container.nam must load");

    assert!(matches!(pair.mono(), Some(StaticModel::Container(_))));
    assert_eq!(pair.validate_host_geometry(), Ok(()));
}

#[test]
fn validate_host_geometry_rejects_right_replica_with_mismatched_geometry() {
    let sys = SystemSnapshot::capture();
    let mut pair = ModelLoader::from_path(fixture("linear_1x2.nam"))
        .load(&sys)
        .expect("linear_1x2.nam must load");
    let replica = ModelLoader::from_path(fixture("linear_2x1.nam"))
        .load(&sys)
        .expect("linear_2x1.nam must load");
    pair.model_r = replica.model_l;

    assert_eq!(
        pair.validate_host_geometry(),
        Err(ModelGeometryError::UnsupportedHostLayout {
            in_channels: 2,
            out_channels: 1,
        })
    );
}

#[test]
fn calibration_meta_matches_pair_helper_for_mono_coupled_and_container() {
    let sys = SystemSnapshot::capture();
    for name in ["wavenet.nam", "linear_1x2.nam", "slimmable_container.nam"] {
        let pair = ModelLoader::from_path(fixture(name))
            .load(&sys)
            .unwrap_or_else(|e| panic!("{name} must load: {e}"));
        assert_eq!(
            pair.calibration_meta(),
            ModelCalibrationMeta::from_loaded_model(&pair),
            "calibration mismatch for {name}"
        );
    }
}

#[test]
fn calibration_meta_for_synthetic_model_is_empty() {
    let sys = SystemSnapshot::capture();
    let pair = ModelLoader::from_bytes(MONO_LINEAR_JSON)
        .load(&sys)
        .expect("synthetic mono model must load");

    let meta = pair.calibration_meta();
    assert!(meta.input_level_dbu.is_none());
    assert!(meta.output_level_dbu.is_none());
    assert!(meta.loudness.is_none());
}

#[test]
fn into_models_returns_left_and_optional_right() {
    let sys = SystemSnapshot::capture();
    let mono = ModelLoader::from_bytes(MONO_LINEAR_JSON)
        .load(&sys)
        .expect("synthetic mono model must load");
    let (_left, right) = mono.into_models().expect("loader pairs carry a left model");
    assert!(right.is_none());

    let mut cleared = ModelLoader::from_bytes(MONO_LINEAR_JSON)
        .load(&sys)
        .expect("synthetic mono model must load");
    cleared.model_l = None;
    assert!(cleared.into_models().is_none());
}

#[test]
fn from_bytes_named_detects_namb_and_rejects_unknown_extension() {
    let sys = SystemSnapshot::capture();
    let json = ModelLoader::from_bytes_named(MONO_LINEAR_JSON, "unit.nam")
        .load(&sys)
        .expect("named JSON must load");
    assert_eq!(json.architecture, "Linear");

    let unsupported = ModelLoader::from_path(Path::new("model.txt")).load(&sys);
    assert!(unsupported.is_err());
}

#[test]
fn builder_matches_legacy_wrapper_for_path_load() {
    let sys = SystemSnapshot::capture();
    let path = fixture("wavenet.nam");

    let legacy = load_and_build_model(&path, &sys, false, LoadOptions::default())
        .expect("legacy wrapper must load wavenet.nam");
    let fluent = ModelLoader::from_path(&path)
        .channel_mode(ChannelMode::Mono)
        .prewarm(PrewarmPolicy::Default)
        .load(&sys)
        .expect("ModelLoader must load wavenet.nam");

    assert_eq!(legacy.architecture, fluent.architecture);
    assert_eq!(legacy.topology, fluent.topology);
    assert_eq!(legacy.sample_rate, fluent.sample_rate);
    assert_eq!(legacy.model_l.is_some(), fluent.model_l.is_some());
}

#[test]
fn max_buffer_size_helpers_compose_capacity_and_clamp_zero() {
    let sys = SystemSnapshot::capture();
    let pair = ModelLoader::from_bytes(MONO_LINEAR_JSON)
        .max_buffer_size(0)
        .prewarm(PrewarmPolicy::SkipInitial)
        .load(&sys)
        .expect("zero capacity is clamped, not rejected");
    assert!(pair.mono().is_some());

    let loader =
        ModelLoader::from_bytes(MONO_LINEAR_JSON).max_buffer_size_for(OversampleFactor::X4, 256);
    assert_eq!(
        loader,
        ModelLoader::from_bytes(MONO_LINEAR_JSON).max_buffer_size(1024)
    );
}

#[test]
fn load_error_to_diagnostic_carries_code_message_and_hint() {
    let sys = SystemSnapshot::capture();
    let err = ModelLoader::from_bytes_named(b"not a model", "bad.nam")
        .load(&sys)
        .expect_err("garbage must fail to load");

    let diagnostic = err.to_diagnostic(&sys);
    assert_eq!(diagnostic.error_code(), err.code());
    assert_eq!(diagnostic.user_hint(), err.code().user_hint());
    assert_eq!(diagnostic.user_message(), err.to_string());
    assert!(!diagnostic.user_hint().is_empty());
}
