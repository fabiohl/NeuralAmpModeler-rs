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
