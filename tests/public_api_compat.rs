// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Public API compatibility pins.
//!
//! These tests record public API compatibility contracts: enum discriminants,
//! wire names and diagnostic codes that downstream hosts may persist,
//! serialize or match against must not drift silently. Additive changes are
//! allowed; changing an existing pin is a SemVer decision, not a refactor.

use neural_amp_modeler_rs::common::diagnostics::NamErrorCode;
use neural_amp_modeler_rs::loader::nam_json::WeightsLayout;
use neural_amp_modeler_rs::models::a2::activations::ActivationType;
use neural_amp_modeler_rs::models::a2::gating::GatingMode;

#[test]
fn weights_layout_discriminants_and_wire_names_are_stable() {
    assert_eq!(WeightsLayout::Original as u8, 0);
    assert_eq!(WeightsLayout::GateMajorLstm as u8, 1);
    assert_eq!(WeightsLayout::Interleaved4WaveNet as u8, 2);

    assert_eq!(
        serde_json::to_string(&WeightsLayout::Original).unwrap(),
        "\"Original\""
    );
    assert_eq!(
        serde_json::to_string(&WeightsLayout::GateMajorLstm).unwrap(),
        "\"GateMajorLstm\""
    );
    assert_eq!(
        serde_json::to_string(&WeightsLayout::Interleaved4WaveNet).unwrap(),
        "\"Interleaved4WaveNet\""
    );
}

#[test]
fn a2_enum_wire_names_are_stable() {
    assert_eq!(
        serde_json::to_string(&GatingMode::None).unwrap(),
        "\"none\""
    );
    assert_eq!(
        serde_json::to_string(&GatingMode::Gated).unwrap(),
        "\"gated\""
    );
    assert_eq!(
        serde_json::to_string(&GatingMode::Blended).unwrap(),
        "\"blended\""
    );

    assert_eq!(
        serde_json::to_string(&ActivationType::Tanh).unwrap(),
        r#"{"type":"Tanh"}"#
    );
    assert_eq!(
        serde_json::to_string(&ActivationType::HardTanh).unwrap(),
        r#"{"type":"HardTanh"}"#
    );
}

#[test]
fn diagnostic_codes_are_stable() {
    let pins = [
        (NamErrorCode::ModelTooLarge, "E1304", "MODEL_TOO_LARGE"),
        (
            NamErrorCode::NamJsonWeightNotFinite,
            "E1211",
            "NAM_JSON_WEIGHT_NOT_FINITE",
        ),
        (
            NamErrorCode::UnsupportedArchitecture,
            "E1300",
            "UNSUPPORTED_ARCHITECTURE",
        ),
        (
            NamErrorCode::HostFormatContractViolation,
            "E2304",
            "HOST_FORMAT_CONTRACT_VIOLATION",
        ),
    ];
    for (code, numeric, mnemonic) in pins {
        assert_eq!(code.code(), numeric);
        assert_eq!(code.mnemonic(), mnemonic);
    }
}

/// R1.8: the `.nam` loader's JSON classification preserves the v4.0.0 public
/// `LoadError` variants, their consumer-visible match arms and their `Display`
/// text. Each case is driven through the real byte-loading path, so the
/// loader mapping itself is pinned (not just the derive-generated messages).
#[test]
fn load_error_legacy_json_classification_is_stable() {
    use neural_amp_modeler_rs::SystemSnapshot;
    use neural_amp_modeler_rs::loader::{LoadError, LoadOptions, load_and_build_model_from_bytes};

    fn classify(err: &LoadError) -> &'static str {
        match err {
            LoadError::ModelTooLarge => "too_large",
            LoadError::NonFiniteWeights => "non_finite",
            LoadError::UnsupportedArchitecture(_) => "unsupported",
            _ => "other",
        }
    }

    fn load_err(json: &str) -> LoadError {
        let sys = SystemSnapshot::capture();
        load_and_build_model_from_bytes(json.as_bytes(), &sys, false, LoadOptions::default())
            .expect_err("fixture must be rejected")
    }

    // Training payload exceeds the JSON budget -> legacy `ModelTooLarge`.
    let over_budget = format!(
        r#"{{"version":"0.5.4","architecture":"LSTM","config":{{"layers":[]}},"weights":[],"metadata":{{"training":{{"p":"{}","q":"{}"}}}}}}"#,
        "x".repeat(600_000),
        "y".repeat(600_000)
    );
    let too_large = load_err(&over_budget);
    assert_eq!(classify(&too_large), "too_large");
    assert_eq!(
        too_large.to_string(),
        "Model file exceeds maximum allowed size"
    );
    assert_eq!(too_large.code(), NamErrorCode::ModelTooLarge);

    // Non-finite weight -> legacy `NonFiniteWeights`.
    let non_finite = load_err(
        r#"{"version":"0.5.0","architecture":"LSTM","config":{"num_layers":1,"input_size":1,"hidden_size":8},"weights":[1e39],"sample_rate":48000}"#,
    );
    assert_eq!(classify(&non_finite), "non_finite");
    assert_eq!(
        non_finite.to_string(),
        "Non-finite weights detected in model (NaN or Inf)"
    );
    assert_eq!(non_finite.code(), NamErrorCode::NamJsonWeightNotFinite);

    // Topology-limit rejection -> legacy `UnsupportedArchitecture(String)`.
    let unsupported = load_err(
        r#"{"version":"0.5.0","architecture":"LSTM","config":{"num_layers":1,"input_size":1,"hidden_size":513},"weights":[],"sample_rate":48000}"#,
    );
    assert_eq!(classify(&unsupported), "unsupported");
    assert!(
        unsupported
            .to_string()
            .contains("hidden_size=513 exceeds maximum"),
        "topology cause must survive in Display: {unsupported}"
    );
    assert_eq!(unsupported.code(), NamErrorCode::UnsupportedArchitecture);

    // Malformed version -> the v4.0.0 dedicated payload shape.
    let invalid_version = load_err(
        r#"{"version":"not-semver","architecture":"LSTM","config":{"layers":[]},"weights":[],"sample_rate":48000}"#,
    );
    match &invalid_version {
        LoadError::UnsupportedArchitecture(payload) => {
            assert_eq!(payload, "Invalid version format: not-semver");
        }
        other => panic!("expected UnsupportedArchitecture, got {other:?}"),
    }
    assert_eq!(
        invalid_version.to_string(),
        "Unsupported model architecture or topology: Invalid version format: not-semver"
    );
}

/// S1.1: `ModelLoader::load_detailed` reports the same legacy `LoadError` and
/// `NamErrorCode` as `ModelLoader::load`, and exposes the typed cause that the
/// legacy variant discards. Pinned through the bytes and the file entry points.
#[test]
fn load_detailed_matches_legacy_classification_and_exposes_typed_cause() {
    use neural_amp_modeler_rs::SystemSnapshot;
    use neural_amp_modeler_rs::loader::{JsonError, LoadError, ModelLoader, NambError};
    use neural_amp_modeler_rs::models::ModelError;
    use std::error::Error;

    let sys = SystemSnapshot::capture();

    let cases: [(&str, &str); 4] = [
        (
            "non_finite",
            r#"{"version":"0.5.0","architecture":"LSTM","config":{"num_layers":1,"input_size":1,"hidden_size":8},"weights":[1e39],"sample_rate":48000}"#,
        ),
        (
            "topology_limit",
            r#"{"version":"0.5.0","architecture":"LSTM","config":{"num_layers":1,"input_size":1,"hidden_size":513},"weights":[],"sample_rate":48000}"#,
        ),
        (
            "invalid_version",
            r#"{"version":"not-semver","architecture":"LSTM","config":{"layers":[]},"weights":[],"sample_rate":48000}"#,
        ),
        ("invalid_syntax", "{ invalid json syntax"),
    ];

    for (name, json) in cases {
        let legacy = ModelLoader::from_bytes_named(json.as_bytes(), "case.nam")
            .load(&sys)
            .expect_err(name);
        let detailed = ModelLoader::from_bytes_named(json.as_bytes(), "case.nam")
            .load_detailed(&sys)
            .expect_err(name);

        assert_eq!(
            format!("{:?}", detailed.error()),
            format!("{legacy:?}"),
            "{name}"
        );
        assert_eq!(detailed.to_string(), legacy.to_string(), "{name}");
        assert_eq!(detailed.code(), legacy.code(), "{name}");
        assert!(
            detailed.cause().is_some(),
            "{name}: typed JSON cause must be exposed"
        );
        assert!(
            detailed
                .cause()
                .is_some_and(|c| c.downcast_ref::<JsonError>().is_some()),
            "{name}: cause must be a JsonError"
        );
    }

    let non_finite = ModelLoader::from_bytes_named(cases[0].1.as_bytes(), "case.nam")
        .load_detailed(&sys)
        .expect_err("non-finite weight must be rejected");
    assert!(matches!(non_finite.error(), LoadError::NonFiniteWeights));
    assert!(matches!(
        non_finite
            .cause()
            .and_then(|c| c.downcast_ref::<JsonError>()),
        Some(JsonError::WeightNotFinite { .. })
    ));
    assert!(
        non_finite.source().is_some(),
        "std::error::Error::source must expose the cause"
    );

    let syntax = ModelLoader::from_bytes_named(cases[3].1.as_bytes(), "case.nam")
        .load_detailed(&sys)
        .expect_err("invalid syntax must be rejected");
    assert!(matches!(syntax.error(), LoadError::Json(_)));
    let serde_cause = syntax
        .cause()
        .and_then(|c| c.downcast_ref::<JsonError>())
        .and_then(|e| e.source())
        .and_then(|c| c.downcast_ref::<serde_json::Error>());
    assert!(
        serde_cause.is_some_and(|e| e.is_syntax() || e.is_eof() || e.is_data()),
        "serde_json::Error must remain reachable through the JsonError source"
    );

    let unknown_arch = ModelLoader::from_bytes_named(
        br#"{"version":"0.5.0","architecture":"NoSuchArchitecture","config":{},"weights":[],"sample_rate":48000}"#,
        "case.nam",
    )
    .load_detailed(&sys)
    .expect_err("unknown architecture must be rejected");
    // Legacy `LoadError::code()` for `ModelBuildFailed` stays `ModelBuildFailed`;
    // the typed `ModelError` cause keeps the precise dispatcher code.
    assert_eq!(unknown_arch.code(), NamErrorCode::ModelBuildFailed);
    let model_error = unknown_arch
        .cause()
        .and_then(|c| c.downcast_ref::<ModelError>())
        .expect("dispatcher failure must expose its ModelError");
    assert_eq!(model_error.code(), NamErrorCode::UnsupportedArchitecture);
    assert!(unknown_arch.to_string().contains(model_error.reason()));

    let io = ModelLoader::from_path("/nonexistent/s1_1_missing.nam")
        .load_detailed(&sys)
        .expect_err("missing file must be rejected");
    assert!(matches!(io.error(), LoadError::Io(_)));
    assert!(
        io.cause()
            .is_some_and(|c| c.downcast_ref::<std::io::Error>().is_some())
    );

    let namb = ModelLoader::from_bytes_named(b"BMAN\x00\x00\x00\x00", "case.namb")
        .load_detailed(&sys)
        .expect_err("truncated namb must be rejected");
    assert!(matches!(namb.error(), LoadError::Namb(_)));
    assert!(
        namb.cause()
            .is_some_and(|c| c.downcast_ref::<NambError>().is_some())
    );

    let sentinel = "S1_1_SENSITIVE_SENTINEL";
    let leaky = format!(
        r#"{{"version":"0.5.0","architecture":"LSTM","config":{{"num_layers":1,"input_size":1,"hidden_size":513}},"weights":[],"sample_rate":48000,"metadata":{{"name":"{sentinel}"}}}}"#
    );
    let leaky_failure = ModelLoader::from_bytes_named(leaky.as_bytes(), "case.nam")
        .load_detailed(&sys)
        .expect_err("topology limit must be rejected");
    let rendered = format!(
        "{leaky_failure} {leaky_failure:?} {:?}",
        leaky_failure.cause()
    );
    assert!(
        !rendered.contains(sentinel),
        "unrelated metadata must not appear in the detailed diagnostic"
    );
}

#[test]
fn load_failure_is_send_sync_error() {
    fn assert_bounds<T: std::error::Error + Send + Sync + 'static>() {}
    assert_bounds::<neural_amp_modeler_rs::loader::LoadFailure>();
    assert_bounds::<neural_amp_modeler_rs::loader::LoadError>();
}

#[cfg(feature = "testing")]
#[test]
fn prelude_and_testing_channel_mode_do_not_collide() {
    use neural_amp_modeler_rs::prelude::*;
    use neural_amp_modeler_rs::testing::*;

    let loader_mode = ChannelMode::Mono;
    let vector_mode = VectorChannelMode::Mono;
    assert_eq!(
        loader_mode,
        neural_amp_modeler_rs::loader::ChannelMode::Mono
    );
    assert_eq!(
        vector_mode,
        neural_amp_modeler_rs::testing::vector_protocol::VectorChannelMode::Mono
    );
}

#[test]
fn prelude_and_tier2_types_implement_debug() {
    use neural_amp_modeler_rs::common::spsc::{
        CabSimSwapPayload, GcOverflowBuffer, ParamPayload, ResamplerSwapPayload, RtStatusFlags,
        SlimModelPair,
    };
    use neural_amp_modeler_rs::dsp::pipeline::DspPipelineContext;
    use neural_amp_modeler_rs::dsp::telemetry::LatencyHistogram;
    use neural_amp_modeler_rs::prelude::*;

    fn assert_debug<T: std::fmt::Debug>() {}

    // Tier 1 / prelude
    assert_debug::<StaticModel>();
    assert_debug::<CabSimPair>();
    assert_debug::<CabSimAdapter>();
    assert_debug::<CabSimLoadedIr>();
    assert_debug::<ConvEngine>();
    assert_debug::<NamResampler>();
    assert_debug::<StreamingResampleBuffer>();
    assert_debug::<OversampleEngine>();
    assert_debug::<SriModelBank>();
    assert_debug::<UnifiedNoiseGate>();
    assert_debug::<MusicalNoiseGate>();
    assert_debug::<OutputLimiter>();

    // Tier 2
    assert_debug::<ParamPayload>();
    assert_debug::<ResamplerSwapPayload>();
    assert_debug::<CabSimSwapPayload>();
    assert_debug::<SlimModelPair>();
    assert_debug::<RtStatusFlags>();
    assert_debug::<AdaptiveCompute>();
    assert_debug::<DspPipelineContext<'_>>();
    assert_debug::<GcOverflowBuffer>();
    assert_debug::<LatencyHistogram>();
}

#[test]
fn enums_implement_hash_serde_and_cabsim_ir_is_clone() {
    use neural_amp_modeler_rs::prelude::*;
    use std::hash::Hash;

    fn assert_hash<T: Hash>() {}
    fn assert_serde<T: serde::Serialize + for<'de> serde::Deserialize<'de>>() {}
    fn assert_clone<T: Clone>() {}

    assert_hash::<NamErrorCode>();
    assert_hash::<OversampleFactor>();
    assert_hash::<OutputLimitPolicy>();
    assert_hash::<SlimOverride>();
    assert_hash::<AdaptiveComputeMode>();
    assert_hash::<NoiseGateMode>();
    assert_hash::<IrLevelPolicy>();
    assert_hash::<OutputMode>();
    assert_hash::<ChannelMode>();
    assert_hash::<PrewarmPolicy>();
    assert_hash::<GatingMode>();
    assert_hash::<ActivationPrecision>();

    assert_serde::<NoiseGateMode>();
    assert_serde::<OutputMode>();
    assert_serde::<ChannelMode>();
    assert_serde::<PrewarmPolicy>();

    assert_clone::<CabSimLoadedIr>();

    let mode_json = serde_json::to_string(&ChannelMode::DualMono).unwrap();
    assert_eq!(
        serde_json::from_str::<ChannelMode>(&mode_json).unwrap(),
        ChannelMode::DualMono
    );
    let prewarm_json = serde_json::to_string(&PrewarmPolicy::SkipInitial).unwrap();
    assert_eq!(
        serde_json::from_str::<PrewarmPolicy>(&prewarm_json).unwrap(),
        PrewarmPolicy::SkipInitial
    );
    let gate_json = serde_json::to_string(&NoiseGateMode::EcoSilence).unwrap();
    assert_eq!(
        serde_json::from_str::<NoiseGateMode>(&gate_json).unwrap(),
        NoiseGateMode::EcoSilence
    );
    let out_json = serde_json::to_string(&OutputMode::Calibrated).unwrap();
    assert_eq!(
        serde_json::from_str::<OutputMode>(&out_json).unwrap(),
        OutputMode::Calibrated
    );
}

#[test]
fn onboarding_ergonomics_and_prelude_exports_compile() {
    use neural_amp_modeler_rs::LoadFailure as RootLoadFailure;
    use neural_amp_modeler_rs::prelude::*;

    // Prelude re-exports
    let _: Option<AdaptiveCompute> = None;
    let _: Option<NamDiagnostic> = None;
    let _: Option<ModelInfo> = None;
    let _: Option<RootLoadFailure> = None;

    // `impl AsRef<Path>` on `CabSimPair::from_path` accepts `&str`.
    let err = CabSimPair::from_path(
        "/nonexistent/missing_ir.wav",
        48_000,
        IrLevelPolicy::LoudnessNormalized,
        128,
    );
    assert!(err.is_err());

    // `load_detailed_with_system_capture` returns `LoadFailure`, and
    // `LoadedModelPair::model_info` accepts `&str`.
    let json = br#"{"version":"0.7.0","architecture":"Linear",
        "config":{"receptive_field":1,"bias":false},"weights":[1.0]}"#;
    let pair = ModelLoader::from_bytes_named(json, "unit.nam")
        .load_detailed_with_system_capture()
        .expect("synthetic linear model should load");
    let info = pair.model_info("models/unit.nam");
    assert_eq!(info.path_basename, "unit.nam");
}
