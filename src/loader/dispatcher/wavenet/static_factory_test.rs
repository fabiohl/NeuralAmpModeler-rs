// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use super::*;
use crate::loader::dispatcher::build_model;
use crate::loader::nam_json::parse_nam_json;
use std::fs;

const A2_MAX_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/models/wavenet_a2_max.nam"
);

const CONDITION_DSP_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/models/wavenet_condition_dsp.nam"
);

const A2_DYNAMIC_BLENDED_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/models/a2_dynamic_blended_ch3.nam"
);

#[test]
fn test_a2_max_accepted_after_guard_retirement() {
    let json = fs::read_to_string(A2_MAX_FIXTURE).expect("Fixture wavenet_a2_max.nam not found");
    let data = parse_nam_json(&json).expect("Failed to parse fixture");

    // KB-A2-MAX retired (Fase 3, 2026-10-08): parity verified, no unlock needed.
    let model = build_model(&data).expect("A2 Max must build after KB-A2-MAX retirement");
    assert!(
        matches!(*model, StaticModel::WavenetA2Dyn(_)),
        "Expected WavenetA2Dyn variant"
    );
}

/// A nested `condition_dsp` sub-model is deserialized via raw
/// `serde_json::from_value`, which bypasses `parse_nam_json` — the dispatcher
/// must re-apply the root version-range validation to the sub-model itself.
/// A sub-model declaring a version below the supported minimum must fail the
/// whole build, mirroring what the root parser would do for a standalone file.
#[test]
fn test_condition_dsp_version_below_minimum_rejected() {
    let json = fs::read_to_string(CONDITION_DSP_FIXTURE)
        .expect("Fixture wavenet_condition_dsp.nam not found");
    let mut root: serde_json::Value = serde_json::from_str(&json).expect("Fixture must be JSON");
    root["config"]["condition_dsp"]["version"] = serde_json::json!("0.4.0");
    let data: NamModelData =
        serde_json::from_value(root).expect("Root model must still deserialize");

    let err = build_model(&data)
        .err()
        .expect("Sub-model version below minimum 0.5.0 must be rejected");
    let msg = err.to_string();
    assert!(
        msg.contains("below minimum supported 0.5.0"),
        "Error must cite the sub-model version range violation, got: {msg}"
    );
}

/// Same invariant as `test_condition_dsp_version_below_minimum_rejected`, but
/// exercised through the A2-Dynamic condition_dsp site: a valid A2-Dynamic
/// host model with a grafted `condition_dsp` sub-model whose version exceeds
/// the supported maximum must be rejected before any sub-model construction.
#[test]
fn test_condition_dsp_version_above_maximum_rejected_a2_dynamic() {
    let json = fs::read_to_string(A2_DYNAMIC_BLENDED_FIXTURE)
        .expect("Fixture a2_dynamic_blended_ch3.nam not found");
    let sub_json = fs::read_to_string(CONDITION_DSP_FIXTURE)
        .expect("Fixture wavenet_condition_dsp.nam not found");

    let mut root: serde_json::Value =
        serde_json::from_str(&json).expect("A2-Dynamic fixture must be valid JSON");
    let mut sub: serde_json::Value =
        serde_json::from_str(&sub_json).expect("condition_dsp fixture must be valid JSON");
    sub["version"] = serde_json::json!("1.0.0");
    root["config"]["condition_dsp"] = sub;

    let data: NamModelData =
        serde_json::from_value(root).expect("Grafted model must still deserialize");

    let err = build_model(&data)
        .err()
        .expect("Sub-model version above maximum 0.7.x must be rejected");
    let msg = err.to_string();
    assert!(
        msg.contains("exceeds maximum supported 0.7.x"),
        "Error must cite the sub-model version range violation, got: {msg}"
    );
}

#[test]
fn test_wavenet_condition_lstm_policy_and_compatible_composition() {
    use crate::models::NamModel;
    use crate::models::wavenet::WaveNetModelDyn;

    let mismatch_path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/models/wavenet_condition_lstm.nam"
    );
    let valid_path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/models/wavenet_condition_lstm_valid.nam"
    );

    // 1. Incompatible fixture (condition_size=3, LSTM out_channels=1) is rejected.
    let mismatch_json = fs::read_to_string(mismatch_path).expect("read mismatch fixture");
    let mismatch_data = parse_nam_json(&mismatch_json).expect("parse mismatch fixture");
    assert!(
        build_model(&mismatch_data).is_err(),
        "incompatible condition_dsp LSTM must fail closed"
    );

    // 2. Compatible fixture (condition_size=3 == LSTM out_channels=3) is still gated by
    // `reject_condition_dsp_lstm` at the loader boundary until a dedicated parity/f64 task lifts it.
    let valid_json = fs::read_to_string(valid_path).expect("read valid fixture");
    let valid_data = parse_nam_json(&valid_json).expect("parse valid fixture");
    let gate_err = build_model(&valid_data)
        .err()
        .expect("loader policy gate reject_condition_dsp_lstm remains active");
    assert!(
        gate_err
            .to_string()
            .contains("LSTM condition_dsp is not supported"),
        "unexpected error: {gate_err}"
    );

    // 3. Verify the underlying WaveNetModelDyn + LstmModelDyn (out_channels=3) composition
    // constructs, matches channel invariants, and produces finite deterministic audio.
    let cond_json = valid_data
        .config
        .condition_dsp
        .as_ref()
        .expect("condition_dsp present");
    let cond_data: NamModelData =
        serde_json::from_value(cond_json.clone()).expect("deserialize inner LSTM");
    let cond_model = crate::loader::dispatcher::build_model(&cond_data).expect("build 3-ch LSTM");
    assert_eq!(cond_model.num_input_channels(), 1);
    assert_eq!(cond_model.num_output_channels(), 3);

    let mut outer_only: serde_json::Value =
        serde_json::from_str(&valid_json).expect("parse outer JSON");
    outer_only["config"]["condition_dsp"] = serde_json::Value::Null;
    let outer_data: NamModelData =
        serde_json::from_value(outer_only).expect("deserialize outer WaveNet");
    let outer_box = build_model(&outer_data).expect("build outer WaveNet arrays");
    let outer_dyn = match *outer_box {
        StaticModel::WavenetDyn(w) => *w,
        other => panic!("expected WavenetDyn, got {}", other.class_label()),
    };

    let mut composed = WaveNetModelDyn::from_parts(
        outer_dyn.ch,
        outer_dyn.k,
        outer_dyn.head,
        outer_dyn.arrays,
        outer_dyn.head_scale,
        outer_dyn.receptive_field_size,
        Some(cond_model),
        outer_dyn.post_stack_head,
        outer_dyn.slimmable_capable,
        outer_dyn.allowed_channels,
    )
    .expect("WaveNetModelDyn::from_parts with 3-ch LstmModelDyn must succeed");
    assert_eq!(composed.num_input_channels(), 1);
    assert_eq!(composed.num_output_channels(), 1);
    assert_eq!(
        composed.condition_dsp().map(NamModel::num_output_channels),
        Some(3)
    );

    composed.reset(48_000, 64).expect("reset");
    let input: Vec<f32> = (0..256).map(|i| 0.5 * ((i as f32) * 0.07).sin()).collect();
    let mut out_a = vec![0.0f32; 256];
    for i in (0..256).step_by(64) {
        composed.process(&input[i..i + 64], &mut out_a[i..i + 64]);
    }
    assert!(
        out_a.iter().all(|s| s.is_finite()),
        "output must stay finite"
    );
    assert!(out_a.iter().any(|&s| s != 0.0), "output must be non-zero");

    composed.reset(48_000, 32).expect("reset 2");
    let mut out_b = vec![0.0f32; 256];
    for i in (0..256).step_by(32) {
        composed.process(&input[i..i + 32], &mut out_b[i..i + 32]);
    }
    assert_eq!(
        out_a, out_b,
        "composed WaveNet+LSTM must be block-invariant across resets"
    );
}
