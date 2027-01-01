// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Fault-injection tests for the enriched structured loader logging.
//!
//! Feeds synthetically corrupted payloads (NaN/Inf weights, invalid
//! `sample_rate`, NAMB CRC corruption) through the full `load_and_build_model`
//! path and verifies that:
//!
//! 1. The `LogBuffer` captures the expected structured rejection message
//!    (affected field, value, byte offset).
//! 2. The returned `LoadError` variant and the emitted `NamErrorCode` are the
//!    correct (specific, non-generic) ones.

use crate::common::diagnostics::{LoggerConfig, NamLogger, SystemSnapshot};
use crate::loader::nam_json::{JsonError, NamConfig, NamModelData, WeightsLayout};
use crate::loader::namb::{FLAG_HAS_CRC32, NambHeader, test_fix_v2_crc};
use crate::loader::namb_encoder::encode_namb;
use crate::loader::{LoadError, LoadOptions, load_and_build_model};
use std::path::PathBuf;
use std::sync::Mutex;

/// Serializes the LogBuffer-sensitive tests in this module against each other
/// (the global ring buffer is shared with every other test in the process).
static LOG_TESTS_MUTEX: Mutex<()> = Mutex::new(());

/// Ensures the global `NamLogger` is installed once (OnceLock-safe) with a
/// `Debug` level filter so WARN/ERROR records reach the `LogBuffer`.
fn ensure_logger() {
    let _ = NamLogger::init(LoggerConfig {
        level_filter: log::LevelFilter::Debug,
        emit_stderr: false,
        buffer_capacity: None,
    });
}

/// Snapshot of all records currently held in the global `LogBuffer`.
fn log_snapshot() -> Vec<crate::common::diagnostics::LogRecord> {
    NamLogger::log_buffer()
        .map(|b| b.snapshot())
        .unwrap_or_default()
}

/// Returns `true` if the buffer contains a record whose level and message
/// match the given predicates.
fn buffer_has(
    snapshot: &[crate::common::diagnostics::LogRecord],
    level: &str,
    needle: &str,
) -> bool {
    snapshot
        .iter()
        .any(|r| r.level == level && r.message.contains(needle))
}

fn temp_path(tag: &str, ext: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "nam_loader_log_{}_{}.{}",
        std::process::id(),
        tag,
        ext
    ))
}

/// Minimal finite LSTM JSON — the fault-injection base payload.
fn lstm_json(weights: &str, sample_rate: &str) -> String {
    format!(
        r#"{{
        "version": "0.5.4",
        "architecture": "LSTM",
        "config": {{ "num_layers": 1, "hidden_size": 8, "layers": [] }},
        "weights": [{}],
        "sample_rate": {}
    }}"#,
        weights, sample_rate
    )
}

fn write_temp(path: &PathBuf, bytes: &[u8]) {
    std::fs::write(path, bytes).expect("temp file must be writable");
}

/// Synthetic LSTM model with the given weights (used to build NAMB payloads).
fn synthetic_lstm(weights: Vec<f32>) -> NamModelData {
    NamModelData {
        version: Some("0.5.0".to_string()),
        architecture: "LSTM".to_string(),
        config: NamConfig {
            layers: vec![],
            head: None,
            head_scale: Some(1.0),
            num_layers: Some(1),
            hidden_size: Some(8),
            receptive_field: None,
            bias: None,
            submodels: None,
            ..Default::default()
        },
        weights,
        sample_rate: Some(48000.0),
        metadata: None,
        weights_layout: WeightsLayout::Original,
    }
}

/// JSON weight `1e39` saturates to `+Inf` in f32 — the weights visitor must
/// reject it with a structured WARN (field/value/offset). The loader preserves
/// the v4.0.0 public contract: the historical `LoadError::NonFiniteWeights`
/// unit variant (and its `Display` message) is returned.
#[test]
fn test_json_nan_inf_weight_rejected_with_structured_log() {
    let _guard = LOG_TESTS_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    ensure_logger();

    let json = lstm_json("0.1, 1e39, 0.2", "48000");
    let path = temp_path("json_inf_weight", "nam");
    write_temp(&path, json.as_bytes());

    let sys = SystemSnapshot::capture();
    let res = load_and_build_model(&path, &sys, false, LoadOptions::default());
    std::fs::remove_file(&path).ok();

    let err = res.expect_err("NaN/Inf weight must be rejected");
    assert!(
        matches!(err, LoadError::NonFiniteWeights),
        "expected the legacy LoadError::NonFiniteWeights variant, got: {err:?}"
    );
    assert_eq!(
        err.to_string(),
        "Non-finite weights detected in model (NaN or Inf)",
        "the legacy Display message is part of the compatibility contract"
    );

    let snap = log_snapshot();
    assert!(
        buffer_has(
            &snap,
            "WARN",
            "[Loader] Invalid field rejected: field='weights[1]'"
        ),
        "LogBuffer must capture the structured WARN for weights[1], got:\n{}",
        snap.iter()
            .map(|r| format!("[{}] {}", r.level, r.message))
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert!(
        buffer_has(&snap, "WARN", "offset_bytes=4"),
        "LogBuffer WARN must carry the byte offset (index 1 × 4 = 4)"
    );
    assert!(
        buffer_has(&snap, "ERROR", "NamJsonWeightNotFinite"),
        "LogBuffer must capture the specific NamErrorCode, got:\n{}",
        snap.iter()
            .map(|r| format!("[{}] {}", r.level, r.message))
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// `sample_rate: 1e39` saturates to `+Inf` — the sample-rate visitor must
/// reject with a structured WARN and the loader must map to the specific
/// `NamJsonInvalidSampleRate` code.
#[test]
fn test_json_non_finite_sample_rate_rejected_with_structured_log() {
    let _guard = LOG_TESTS_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    ensure_logger();

    let json = lstm_json("0.1, 0.2", "1e39");
    let path = temp_path("json_inf_sr", "nam");
    write_temp(&path, json.as_bytes());

    let sys = SystemSnapshot::capture();
    let res = load_and_build_model(&path, &sys, false, LoadOptions::default());
    std::fs::remove_file(&path).ok();

    let err = res.expect_err("non-finite sample_rate must be rejected");
    assert!(
        matches!(err, LoadError::Json(JsonError::InvalidSampleRate { .. })),
        "expected LoadError::Json(InvalidSampleRate), got: {err:?}"
    );

    let snap = log_snapshot();
    assert!(
        buffer_has(
            &snap,
            "WARN",
            "[Loader] Invalid field rejected: field='sample_rate'"
        ),
        "LogBuffer must capture the structured WARN for sample_rate"
    );
    assert!(
        buffer_has(&snap, "ERROR", "NamJsonInvalidSampleRate"),
        "LogBuffer must capture the specific NamErrorCode"
    );
}

/// NAMB binary weight section with a NaN float — the binary parser must emit
/// the structured WARN (with the absolute byte offset) and the loader must map
/// to `NambNonFiniteWeight` / `LoadError::NonFiniteWeights`.
#[test]
fn test_namb_nan_weight_rejected_with_structured_log() {
    let _guard = LOG_TESTS_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    ensure_logger();

    let model = synthetic_lstm(vec![0.1, 0.0, 0.2]);
    let mut namb = encode_namb(&model, 2, WeightsLayout::Original).expect("encode must succeed");
    let off = std::mem::offset_of!(NambHeader, weights_offset);
    let weights_offset = u32::from_le_bytes(namb[off..off + 4].try_into().unwrap()) as usize;
    namb[weights_offset + 4..weights_offset + 8].copy_from_slice(&f32::NAN.to_le_bytes());
    test_fix_v2_crc(&mut namb);
    let path = temp_path("namb_nan_weight", "namb");
    write_temp(&path, &namb);

    let sys = SystemSnapshot::capture();
    let res = load_and_build_model(&path, &sys, false, LoadOptions::default());
    std::fs::remove_file(&path).ok();

    let err = res.expect_err("NAMB NaN weight must be rejected");
    assert!(
        matches!(
            err,
            LoadError::Namb(crate::loader::NambError::NonFiniteWeight { .. })
        ),
        "expected LoadError::Namb(NonFiniteWeight), got: {err:?}"
    );

    let snap = log_snapshot();
    assert!(
        buffer_has(
            &snap,
            "WARN",
            "[Loader] Invalid field rejected: field='weights[1]'"
        ),
        "LogBuffer must capture the structured WARN for the NaN weight slot"
    );
    assert!(
        buffer_has(&snap, "WARN", "value=NaN"),
        "LogBuffer WARN must carry the offending value (NaN)"
    );
    assert!(
        buffer_has(&snap, "ERROR", "NambNonFiniteWeight"),
        "LogBuffer must capture the specific NAMB error code"
    );
}

/// NAMB with a corrupted weight byte (CRC mismatch) — the CRC gate must emit
/// the structured WARN and the loader must map to `NambCrc32Mismatch`.
#[test]
fn test_namb_crc_mismatch_rejected_with_structured_log() {
    let _guard = LOG_TESTS_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    ensure_logger();

    let model = synthetic_lstm(vec![0.1, 0.2, 0.3]);
    let mut namb = encode_namb(&model, 2, WeightsLayout::Original).expect("encode must succeed");

    // Corrupt the last weight byte (inside the CRC-covered region, after the
    // header + JSON metadata gap). The CRC check runs before the binary
    // weights are read, so this deterministically surfaces CrcMismatch.
    let last = namb.len() - 1;
    namb[last] ^= 0xFF;

    let path = temp_path("namb_crc_mismatch", "namb");
    write_temp(&path, &namb);

    let sys = SystemSnapshot::capture();
    let res = load_and_build_model(&path, &sys, false, LoadOptions::default());
    std::fs::remove_file(&path).ok();

    let err = res.expect_err("NAMB CRC mismatch must be rejected");
    assert!(
        matches!(
            err,
            LoadError::Namb(crate::loader::NambError::CrcMismatch { .. })
        ),
        "expected LoadError::Namb(CrcMismatch), got: {err:?}"
    );

    let snap = log_snapshot();
    assert!(
        buffer_has(
            &snap,
            "WARN",
            "[Loader] Invalid CRC rejected: field='crc32'"
        ),
        "LogBuffer must capture the structured CRC WARN"
    );
    assert!(
        buffer_has(&snap, "ERROR", "NambCrc32Mismatch"),
        "LogBuffer must capture the specific NAMB CRC error code"
    );
}

/// Metadata float `1e39` saturates to `+Inf` and is caught by the post-parse
/// `validate_metadata_floats` gate (F-14) — structured WARN + the specific
/// `InvalidMetadata` code.
#[test]
fn test_json_non_finite_metadata_rejected_with_structured_log() {
    let _guard = LOG_TESTS_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    ensure_logger();

    let json = r#"{
        "version": "0.5.4",
        "architecture": "LSTM",
        "config": { "num_layers": 1, "hidden_size": 8, "layers": [] },
        "weights": [0.1],
        "sample_rate": 48000,
        "metadata": { "input_level_dbu": 1e39 }
    }"#;
    let path = temp_path("json_inf_metadata", "nam");
    write_temp(&path, json.as_bytes());

    let sys = SystemSnapshot::capture();
    let res = load_and_build_model(&path, &sys, false, LoadOptions::default());
    std::fs::remove_file(&path).ok();

    let err = res.expect_err("non-finite metadata must be rejected");
    assert!(
        matches!(err, LoadError::InvalidMetadata(_)),
        "expected LoadError::InvalidMetadata, got: {err:?}"
    );

    let snap = log_snapshot();
    assert!(
        buffer_has(
            &snap,
            "WARN",
            "[Loader] Invalid field rejected: field='input_level_dbu'"
        ),
        "LogBuffer must capture the structured metadata WARN"
    );
    assert!(
        buffer_has(&snap, "ERROR", "InvalidMetadata"),
        "LogBuffer must capture the InvalidMetadata code"
    );
}

/// Requesting a dual-mono load instantiates an independent `model_r` replica
/// without emitting any divergence warning.
#[test]
fn test_dual_mono_load_instantiates_right_replica_without_warning() {
    let _guard = LOG_TESTS_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    ensure_logger();

    let path = crate::testing::fixtures::model_path("wavenet.nam");
    let sys = SystemSnapshot::capture();
    let res = load_and_build_model(&path, &sys, true, LoadOptions::default());

    let pair = res.expect("wavenet.nam should load successfully");
    assert!(pair.model_l.is_some());
    assert!(pair.model_r.is_some());

    let snap = log_snapshot();
    assert!(
        !buffer_has(&snap, "WARN", "[Loader] Requested dual-mono processing"),
        "dual-mono load must not emit a feature-divergence warning"
    );
}

/// Unit test verifying that a real `NambError` can be inspected directly via
/// `if let LoadError::Namb(e) = err` without string matching (Finding F6).
#[test]
fn test_load_error_structured_namb_inspection() {
    let _guard = LOG_TESTS_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    ensure_logger();

    let model = synthetic_lstm(vec![0.1, 0.2, 0.3]);
    let mut namb = encode_namb(&model, 2, WeightsLayout::Original).expect("encode must succeed");

    // Corrupt the CRC region
    let last = namb.len() - 1;
    namb[last] ^= 0xFF;

    let path = temp_path("namb_structured_crc", "namb");
    write_temp(&path, &namb);

    let sys = SystemSnapshot::capture();
    let res = load_and_build_model(&path, &sys, false, LoadOptions::default());
    std::fs::remove_file(&path).ok();

    let err = res.expect_err("corrupted CRC must fail");

    // Direct structured inspection without String::contains or downcasting:
    if let LoadError::Namb(namb_err) = err {
        match namb_err {
            crate::loader::NambError::CrcMismatch { expected, got } => {
                assert_ne!(
                    expected, got,
                    "CRC mismatch must contain differing expected and got checksums"
                );
            }
            other => panic!("expected NambError::CrcMismatch, got: {other:?}"),
        }
    } else {
        panic!("expected LoadError::Namb, got: {err:?}");
    }
}

/// Unit test verifying that a real `JsonError` can be inspected directly via
/// `if let LoadError::Json(e) = err` without string matching (Finding F6).
#[test]
fn test_load_error_structured_json_inspection() {
    let _guard = LOG_TESTS_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    ensure_logger();

    let json = "{ invalid json syntax";
    let path = temp_path("json_structured_syntax", "nam");
    write_temp(&path, json.as_bytes());

    let sys = SystemSnapshot::capture();
    let res = load_and_build_model(&path, &sys, false, LoadOptions::default());
    std::fs::remove_file(&path).ok();

    let err = res.expect_err("invalid json syntax must fail");

    // Direct structured inspection without String::contains:
    if let LoadError::Json(json_err) = err {
        match json_err {
            crate::loader::JsonError::Serde(serde_err) => {
                assert!(
                    serde_err.is_syntax() || serde_err.is_data() || serde_err.is_eof(),
                    "serde_err must indicate syntax or parsing error"
                );
            }
            other => panic!("expected JsonError::Serde, got: {other:?}"),
        }
    } else {
        panic!("expected LoadError::Json, got: {err:?}");
    }
}

/// Verifies that loading a model with an invalid envelope records the structured
/// `NamErrorCode::NamJsonInvalidEnvelope` (E1220) into `LogBuffer` and is rendered
/// in `DiagnosticBundle` (testing rules §4 / NC-1.2).
#[test]
fn test_loader_rejects_invalid_envelope_logs_to_buffer() {
    let _guard = LOG_TESTS_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    ensure_logger();

    let json = r#"{"version": "0.5.4", "architecture": "WaveNet", "config": {}}"#;
    let path = temp_path("invalid_envelope_log", "nam");
    write_temp(&path, json.as_bytes());

    let sys = SystemSnapshot::capture();
    let res = load_and_build_model(&path, &sys, false, LoadOptions::default());
    std::fs::remove_file(&path).ok();

    let err = res.expect_err("missing weights envelope must fail");
    match &err {
        LoadError::Json(crate::loader::JsonError::InvalidEnvelope { reason }) => {
            assert!(
                reason.contains("weights"),
                "reason should mention missing weights, got: {reason}"
            );
        }
        other => panic!("expected LoadError::Json(InvalidEnvelope), got: {other:?}"),
    }

    let snap = log_snapshot();
    assert!(
        buffer_has(&snap, "ERROR", "NamJsonInvalidEnvelope"),
        "LogBuffer must capture NamJsonInvalidEnvelope code"
    );

    let bundle = crate::common::diagnostics::DiagnosticBundle::capture();
    let rendered = bundle.render();
    assert!(
        rendered.contains("NamJsonInvalidEnvelope"),
        "DiagnosticBundle::render() must include NamJsonInvalidEnvelope in recent log trace"
    );
}

// ── Single source for logged vs returned codes ───────────────────────────

/// Asserts that some `[Loader] Model build failed` record carries exactly the
/// code exposed by the returned `LoadError`.
fn assert_logged_code_matches(snapshot: &[crate::common::diagnostics::LogRecord], err: &LoadError) {
    let needle = format!("code={:?}", err.code());
    assert!(
        buffer_has(snapshot, "ERROR", &needle),
        "logged code must match returned LoadError::code() ({needle}), got:\n{}",
        snapshot
            .iter()
            .filter(|r| r.level == "ERROR")
            .map(|r| r.message.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// Invalid UTF-8 used to be logged as `FileReadError` while the returned
/// `LoadError::InvalidUtf8` exposed `NamJsonParseError`.
#[test]
fn test_invalid_utf8_logged_code_matches_returned_error() {
    let _guard = LOG_TESTS_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    ensure_logger();

    let path = temp_path("invalid_utf8_code", "nam");
    write_temp(&path, &[b'{', 0xff, 0xfe, b'}']);

    let sys = SystemSnapshot::capture();
    let err = load_and_build_model(&path, &sys, false, LoadOptions::default())
        .expect_err("invalid UTF-8 must fail");
    std::fs::remove_file(&path).ok();

    assert!(matches!(err, LoadError::InvalidUtf8(_)), "{err:?}");
    assert_logged_code_matches(&log_snapshot(), &err);
}

/// NAMB offsets below the header used to be logged as `NambTruncated` while
/// the returned typed error was classified as `NambInvalidHeaderField`.
#[test]
fn test_namb_invalid_offset_logged_code_matches_returned_error() {
    let _guard = LOG_TESTS_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    ensure_logger();

    let header_size = std::mem::size_of::<NambHeader>();
    let mut data = vec![0u8; header_size];
    // SAFETY: `data` is exactly `size_of::<NambHeader>()` bytes, aligned and
    // valid for one write; `data` outlives the borrow.
    let header = unsafe { &mut *data.as_mut_ptr().cast::<NambHeader>() };
    header.magic = 0x4E414D42;
    header.version = 2;
    header.flags = FLAG_HAS_CRC32;
    header.weights_offset = (header_size - 1) as u32;

    let path = temp_path("namb_invalid_offset_code", "namb");
    write_temp(&path, &data);

    let sys = SystemSnapshot::capture();
    let err = load_and_build_model(&path, &sys, false, LoadOptions::default())
        .expect_err("weights_offset < header must fail");
    std::fs::remove_file(&path).ok();

    assert!(
        matches!(
            err,
            LoadError::Namb(crate::loader::NambError::InvalidWeightsOffset { .. })
        ),
        "{err:?}"
    );
    assert_logged_code_matches(&log_snapshot(), &err);
}

/// NAMB metadata parse failures used to be logged as `ModelBuildFailed`
/// while the returned typed error exposes `NamJsonParseError`.
#[test]
fn test_namb_metadata_json_logged_code_matches_returned_error() {
    let _guard = LOG_TESTS_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    ensure_logger();

    let model = synthetic_lstm(vec![0.1, 0.2, 0.3]);
    let mut namb = encode_namb(&model, 2, WeightsLayout::Original).expect("encode must succeed");
    let header_size = std::mem::size_of::<NambHeader>();
    assert_eq!(namb[header_size], b'{');
    namb[header_size] = b'}'; // invalid JSON
    test_fix_v2_crc(&mut namb);

    let path = temp_path("namb_bad_metadata_code", "namb");
    write_temp(&path, &namb);

    let sys = SystemSnapshot::capture();
    let err = load_and_build_model(&path, &sys, false, LoadOptions::default())
        .expect_err("invalid metadata JSON must fail");
    std::fs::remove_file(&path).ok();

    assert!(
        matches!(
            err,
            LoadError::Namb(crate::loader::NambError::MetadataJson(_))
        ),
        "{err:?}"
    );
    assert_logged_code_matches(&log_snapshot(), &err);
}

/// Unsupported JSON topology is returned as the legacy
/// `LoadError::UnsupportedArchitecture(String)` variant, preserving the v4.0.0
/// match and `Display` contract.
#[test]
fn test_json_topology_logged_code_matches_returned_error() {
    let _guard = LOG_TESTS_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    ensure_logger();

    // Valid SemVer so the parser reaches topology validation instead of
    // failing earlier on `InvalidVersionFormat`; hidden_size exceeds the
    // documented 512 cap, which is a topology-limit rejection.
    let json = r#"{
        "version": "0.5.0",
        "architecture": "LSTM",
        "config": { "num_layers": 1, "input_size": 1, "hidden_size": 513 },
        "weights": [],
        "sample_rate": 48000
    }"#;
    let path = temp_path("json_topology_code", "nam");
    write_temp(&path, json.as_bytes());

    let sys = SystemSnapshot::capture();
    let err = load_and_build_model(&path, &sys, false, LoadOptions::default())
        .expect_err("unsupported topology must fail");
    std::fs::remove_file(&path).ok();

    assert!(
        matches!(err, LoadError::UnsupportedArchitecture(_)),
        "{err:?}"
    );
    assert!(
        err.to_string().contains("unsupported topology"),
        "the topology cause must be preserved in Display: {err}"
    );
    assert_logged_code_matches(&log_snapshot(), &err);
}

/// Malformed `version` keeps the v4.0.0 dedicated payload and message:
/// `UnsupportedArchitecture("Invalid version format: <raw>")`.
#[test]
fn test_json_invalid_version_display_matches_v4_contract() {
    let _guard = LOG_TESTS_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    ensure_logger();

    let json = r#"{
        "version": "not-semver",
        "architecture": "LSTM",
        "config": { "layers": [] },
        "weights": [],
        "sample_rate": 48000
    }"#;
    let path = temp_path("json_invalid_version", "nam");
    write_temp(&path, json.as_bytes());

    let sys = SystemSnapshot::capture();
    let err = load_and_build_model(&path, &sys, false, LoadOptions::default())
        .expect_err("malformed version must fail");
    std::fs::remove_file(&path).ok();

    match &err {
        LoadError::UnsupportedArchitecture(payload) => {
            assert_eq!(payload, "Invalid version format: not-semver");
        }
        other => panic!("expected UnsupportedArchitecture, got {other:?}"),
    }
    assert_eq!(
        err.to_string(),
        "Unsupported model architecture or topology: Invalid version format: not-semver"
    );
    assert_logged_code_matches(&log_snapshot(), &err);
}

/// A SlimmableContainer without its own rate whose children declare conflicting
/// rates must return the typed `InvalidTopology` with `SequentialSampleRateMismatch`
/// (E1309), and the `LogBuffer`/`DiagnosticBundle` must carry the same code —
/// never a generic `ModelBuildFailed` (E1303).
#[test]
fn test_rate_conflict_invalid_topology_logs_matching_code() {
    let _guard = LOG_TESTS_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    ensure_logger();

    let linear = |rate: u32| {
        format!(
            r#"{{"version":"0.7.0","architecture":"Linear","sample_rate":{rate},"config":{{"receptive_field":1,"bias":false}},"weights":[1.0]}}"#
        )
    };
    let json = format!(
        r#"{{"version":"0.7.0","architecture":"SlimmableContainer","config":{{"submodels":[{{"max_value":1.0,"model":{}}},{{"max_value":1.0,"model":{}}}]}},"weights":[]}}"#,
        linear(44100),
        linear(48000)
    );
    let path = temp_path("rate_conflict_e1309", "nam");
    write_temp(&path, json.as_bytes());

    let sys = SystemSnapshot::capture();
    let res = load_and_build_model(&path, &sys, false, LoadOptions::default());
    std::fs::remove_file(&path).ok();

    let err = res.expect_err("conflicting child rates must be rejected");
    match &err {
        LoadError::InvalidTopology { code, .. } => {
            assert_eq!(
                *code,
                crate::common::diagnostics::NamErrorCode::SequentialSampleRateMismatch,
                "expected E1309, got {err:?}"
            );
        }
        other => panic!("expected LoadError::InvalidTopology, got: {other:?}"),
    }

    let snap = log_snapshot();
    assert_logged_code_matches(&snap, &err);

    let bundle = crate::common::diagnostics::DiagnosticBundle::capture();
    let rendered = bundle.render();
    assert!(
        rendered.contains("SequentialSampleRateMismatch"),
        "DiagnosticBundle::render() must surface the E1309 code from the recent log trace"
    );
}
