// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Negative regression tests for hard-limits validation in the model parser and loader.
//!
//! Feeds the parser and loader with forged, exaggerated, or malformed
//! inputs and asserts that the library rejects them gracefully (Soft Reject)
//! within 50 ms, never panicking.

use std::time::Instant;

/// Helper: builds a minimal valid WaveNet JSON, then replaces `layers` with the given array.
fn wavenet_json_with_layers(layers_json: &str) -> String {
    format!(
        r#"{{
        "version": "0.5.4",
        "architecture": "WaveNet",
        "config": {{
            "layers": {},
            "head": null,
            "head_scale": 0.02
        }},
        "weights": [0.1],
        "sample_rate": 48000
    }}"#,
        layers_json
    )
}

/// Helper: builds a minimal valid LSTM JSON, then replaces `num_layers`/`hidden_size`.
fn lstm_json(hidden_size: usize) -> String {
    format!(
        r#"{{
        "version": "0.5.4",
        "architecture": "LSTM",
        "config": {{
            "num_layers": 2,
            "hidden_size": {},
            "layers": []
        }},
        "weights": [0.1, 0.2]
    }}"#,
        hidden_size
    )
}

// ── JSON Parser Negative Tests ──

/// 9 layers — one above MAX_LAYERS (8).
#[test]
fn test_reject_too_many_layers() {
    let layers: Vec<String> = (0..9)
        .map(|_| {
            r#"{"input_size":1,"condition_size":1,"head_size":4,"channels":8,"kernel_size":3,"dilations":[1],"activation":"Tanh","gated":false,"head_bias":false}"#.to_string()
        })
        .collect();
    let layers_json = format!("[{}]", layers.join(","));
    let json = wavenet_json_with_layers(&layers_json);
    let t0 = Instant::now();
    let result = crate::loader::nam_json::parse_nam_json(&json);
    let elapsed = t0.elapsed();
    assert!(result.is_err(), "9 layers must be rejected");
    assert!(
        elapsed.as_micros() < 50_000,
        "rejection took {} µs, expected < 50 ms",
        elapsed.as_micros()
    );
}

/// Exactly at MAX_LAYERS (8) — must succeed.
#[test]
fn test_accept_max_layers() {
    let layers: Vec<String> = (0..8)
        .map(|_| {
            r#"{"input_size":1,"condition_size":1,"head_size":4,"channels":8,"kernel_size":3,"dilations":[1],"activation":"Tanh","gated":false,"head_bias":false}"#.to_string()
        })
        .collect();
    let layers_json = format!("[{}]", layers.join(","));
    let json = wavenet_json_with_layers(&layers_json);
    let result = crate::loader::nam_json::parse_nam_json(&json);
    assert!(result.is_ok(), "8 layers must be accepted");
}

/// hidden_size = 1024 (double MAX_HIDDEN_SIZE = 512) — must reject.
#[test]
fn test_reject_large_hidden_size() {
    let json = lstm_json(1024);
    let t0 = Instant::now();
    let result = crate::loader::nam_json::parse_nam_json(&json);
    let elapsed = t0.elapsed();
    assert!(result.is_err(), "hidden_size=1024 must be rejected");
    assert!(
        elapsed.as_micros() < 50_000,
        "rejection took {} µs, expected < 50 ms",
        elapsed.as_micros()
    );
}

/// hidden_size = 513 (one above MAX_HIDDEN_SIZE) — must reject.
#[test]
fn test_reject_hidden_size_just_above_limit() {
    let json = lstm_json(513);
    let result = crate::loader::nam_json::parse_nam_json(&json);
    assert!(result.is_err(), "hidden_size=513 must be rejected");
}

/// hidden_size = 512 (at MAX_HIDDEN_SIZE) — must succeed.
#[test]
fn test_accept_hidden_size_at_limit() {
    let json = lstm_json(512);
    let result = crate::loader::nam_json::parse_nam_json(&json);
    assert!(result.is_ok(), "hidden_size=512 must be accepted");
}

/// Both limits breached — too many layers AND hidden_size > MAX_HIDDEN_SIZE.
/// The layer check happens first and short-circuits.
#[test]
fn test_reject_both_limits_breached() {
    let layers: Vec<String> = (0..12)
        .map(|_| {
            r#"{"input_size":1,"condition_size":1,"head_size":4,"channels":8,"kernel_size":3,"dilations":[1],"activation":"Tanh","gated":false,"head_bias":false}"#.to_string()
        })
        .collect();
    let layers_json = format!("[{}]", layers.join(","));
    let json = format!(
        r#"{{
        "version": "0.5.4",
        "architecture": "LSTM",
        "config": {{
            "num_layers": 12,
            "hidden_size": 9999,
            "layers": {}
        }},
        "weights": [0.1]
    }}"#,
        layers_json
    );
    let t0 = Instant::now();
    let result = crate::loader::nam_json::parse_nam_json(&json);
    let elapsed = t0.elapsed();
    assert!(result.is_err(), "combined limits breach must be rejected");
    assert!(
        elapsed.as_micros() < 50_000,
        "rejection took {} µs, expected < 50 ms",
        elapsed.as_micros()
    );
}

/// 0 layers — must succeed (valid degenerate case).
#[test]
fn test_accept_zero_layers() {
    let json = wavenet_json_with_layers("[]");
    let result = crate::loader::nam_json::parse_nam_json(&json);
    assert!(result.is_ok(), "0 layers must be accepted");
}

// ── IR Loader Negative Tests ──

fn malformed_temp_wav_path(name: &str) -> std::path::PathBuf {
    static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "nam_rs_malformed_{}_{}_{}",
        std::process::id(),
        seq,
        name
    ))
}

/// WAV file with sample count exceeding MAX_IR_LENGTH (192000).
/// Generates a PCM16 mono WAV with 200000 samples programmatically.
#[test]
fn test_reject_ir_too_many_samples() {
    let path = malformed_temp_wav_path("oversized_ir.wav");

    let num_samples: u32 = 200_000;
    let data_size = num_samples * 2;
    let file_size: u32 = 36 + data_size;
    let sample_rate: u32 = 48_000;
    let byte_rate = sample_rate * 2;
    let block_align: u16 = 2;
    let bits_per_sample: u16 = 16;

    let mut buf = Vec::with_capacity(44 + data_size as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&file_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&1u16.to_le_bytes()); // mono
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&bits_per_sample.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_size.to_le_bytes());
    let silence = vec![0u8; (num_samples * 2) as usize];
    buf.extend_from_slice(&silence);

    std::fs::write(&path, &buf).expect("write oversized IR test WAV");

    let t0 = Instant::now();
    let result = crate::dsp::cabsim::loader::CabSimLoadedIr::load_from_path(
        &path,
        0,
        crate::dsp::cabsim::IrLevelPolicy::Preserved,
    );
    let elapsed = t0.elapsed();
    std::fs::remove_file(&path).ok();

    assert!(result.is_err(), "200k-sample IR must be rejected");
    assert!(
        elapsed.as_micros() < 50_000,
        "IR rejection took {} µs, expected < 50 ms",
        elapsed.as_micros()
    );
}

/// WAV with exactly MAX_IR_LENGTH samples — must succeed.
#[test]
fn test_accept_ir_at_limit() {
    let path = malformed_temp_wav_path("ir_at_limit.wav");

    let num_samples: u32 = 192_000;
    let data_size = num_samples * 2;
    let file_size: u32 = 36 + data_size;
    let sample_rate: u32 = 48_000;
    let byte_rate = sample_rate * 2;
    let block_align: u16 = 2;
    let bits_per_sample: u16 = 16;

    let mut buf = Vec::with_capacity(44 + data_size as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&file_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&bits_per_sample.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_size.to_le_bytes());
    let silence = vec![0u8; (num_samples * 2) as usize];
    buf.extend_from_slice(&silence);

    std::fs::write(&path, &buf).expect("write limit IR test WAV");

    let result = crate::dsp::cabsim::loader::CabSimLoadedIr::load_from_path(
        &path,
        0,
        crate::dsp::cabsim::IrLevelPolicy::Preserved,
    );
    std::fs::remove_file(&path).ok();

    assert!(
        result.is_ok(),
        "192k-sample IR must be accepted (at MAX_IR_LENGTH)"
    );
}

/// Multiple quick rejections — ensures the rejection path is stable
/// under repeated abuse.
#[test]
fn test_repeated_rejections_are_stable() {
    let layers: Vec<String> = (0..20)
        .map(|_| {
            r#"{"input_size":1,"condition_size":1,"head_size":4,"channels":8,"kernel_size":3,"dilations":[1],"activation":"Tanh","gated":false,"head_bias":false}"#.to_string()
        })
        .collect();
    let layers_json = format!("[{}]", layers.join(","));
    let json = wavenet_json_with_layers(&layers_json);

    for _ in 0..50 {
        let result = crate::loader::nam_json::parse_nam_json(&json);
        assert!(result.is_err(), "must reject on every iteration");
    }
}

// ── Kernel-size hard limit (F-01) ──

/// A WaveNet A1 free-geometry model with `kernel_size` above the dynamic
/// kernel cap (`MAX_KERNEL_SIZE == 16`) must be rejected at build time with a
/// descriptive error — never silently truncated into the fixed MAX_KERNEL tap
/// array of `Conv1dDyn` (F-01).
#[test]
fn test_reject_kernel_size_above_dynamic_cap() {
    for k in [17usize, 64] {
        let layer = format!(
            r#"{{"input_size":1,"condition_size":1,"head_size":4,"channels":8,"kernel_size":{},"dilations":[1],"activation":"Tanh","gated":false,"head_bias":false}}"#,
            k
        );
        let json = wavenet_json_with_layers(&format!("[{layer}]"));
        let data = crate::loader::nam_json::parse_nam_json(&json).expect("JSON parse must succeed");
        let result = crate::loader::dispatcher::build_model(&data);
        let msg = match result {
            Ok(_) => panic!("kernel_size={k} must be rejected"),
            Err(e) => e.to_string(),
        };
        assert!(
            msg.contains("kernel_size") || msg.contains("exceeds maximum"),
            "error should describe the kernel cap, got: {msg}"
        );
    }
}

/// H-03: a WaveNet A1 free-geometry model with `condition_size` above the
/// semantic cap must be rejected before the dynamic engine allocates
/// conditioning buffers proportional to it (no OOM-class allocation).
#[test]
fn test_reject_oversized_condition_size_a1_free_geometry() {
    let layer = r#"{"input_size":1,"condition_size":5000,"head_size":4,"channels":8,"kernel_size":3,"dilations":[1],"activation":"Tanh","gated":false,"head_bias":false}"#.to_string();
    let json = wavenet_json_with_layers(&format!("[{layer}]"));
    let data = crate::loader::nam_json::parse_nam_json(&json).expect("JSON parse must succeed");
    let result = crate::loader::dispatcher::build_model(&data);
    let msg = match result {
        Ok(_) => panic!("condition_size=5000 must be rejected"),
        Err(e) => e.to_string(),
    };
    assert!(
        msg.contains("condition_size") && msg.contains("exceeds maximum"),
        "error should describe the condition_size cap, got: {msg}"
    );
}

// ── Envelope Schema Validation Negative Tests (NC-1.1 / GAP-06) ──

#[test]
fn test_reject_envelope_missing_weights() {
    let json = r#"{
        "version": "0.5.4",
        "architecture": "WaveNet",
        "config": {}
    }"#;
    let t0 = Instant::now();
    let res = crate::loader::nam_json::parse_nam_json(json);
    let elapsed = t0.elapsed();

    assert!(
        matches!(
            res,
            Err(crate::loader::nam_json::JsonError::InvalidEnvelope { ref reason }) if reason.contains("weights")
        ),
        "expected InvalidEnvelope missing weights, got: {res:?}"
    );
    assert!(
        elapsed.as_micros() < 50_000,
        "rejection took {} µs, expected < 50 ms",
        elapsed.as_micros()
    );
}

#[test]
fn test_reject_envelope_non_object_root() {
    let json = r#"["not", "an", "object"]"#;
    let t0 = Instant::now();
    let res = crate::loader::nam_json::parse_nam_json(json);
    let elapsed = t0.elapsed();

    assert!(
        matches!(
            res,
            Err(crate::loader::nam_json::JsonError::InvalidEnvelope { ref reason }) if reason.contains("must be a JSON object")
        ),
        "expected InvalidEnvelope non-object root, got: {res:?}"
    );
    assert!(
        elapsed.as_micros() < 50_000,
        "rejection took {} µs, expected < 50 ms",
        elapsed.as_micros()
    );
}

#[test]
fn test_reject_envelope_wrong_types_and_nulls() {
    let cases = [
        (
            r#"{"version": null, "architecture": "WaveNet", "config": {}, "weights": []}"#,
            "version",
        ),
        (
            r#"{"version": 123, "architecture": "WaveNet", "config": {}, "weights": []}"#,
            "version",
        ),
        (
            r#"{"version": "0.5.4", "architecture": ["WaveNet"], "config": {}, "weights": []}"#,
            "architecture",
        ),
        (
            r#"{"version": "0.5.4", "architecture": "WaveNet", "config": "not_obj", "weights": []}"#,
            "config",
        ),
        (
            r#"{"version": "0.5.4", "architecture": "WaveNet", "config": {}, "weights": "not_arr"}"#,
            "weights",
        ),
    ];

    for (json, field) in cases {
        let t0 = Instant::now();
        let res = crate::loader::nam_json::parse_nam_json(json);
        let elapsed = t0.elapsed();

        assert!(
            matches!(
                res,
                Err(crate::loader::nam_json::JsonError::InvalidEnvelope { ref reason }) if reason.contains(field)
            ),
            "expected InvalidEnvelope for field {field}, got: {res:?}"
        );
        assert!(
            elapsed.as_micros() < 50_000,
            "rejection took {} µs, expected < 50 ms",
            elapsed.as_micros()
        );
    }
}

#[test]
fn test_load_and_build_model_rejects_missing_envelope_keys() {
    let temp_dir = std::env::temp_dir();
    let test_file = temp_dir.join(format!("nam_invalid_envelope_{}.nam", std::process::id()));
    let json = r#"{"version": "0.5.4", "architecture": "WaveNet", "config": {}}"#;
    std::fs::write(&test_file, json).expect("failed to write test file");

    let sys = crate::common::diagnostics::SystemSnapshot::capture();
    let res = crate::loader::load_and_build_model(
        &test_file,
        &sys,
        false,
        crate::loader::LoadOptions::default(),
    );
    let _ = std::fs::remove_file(&test_file);

    match res {
        Err(crate::loader::LoadError::Json(
            crate::loader::nam_json::JsonError::InvalidEnvelope { reason },
        )) => {
            assert!(
                reason.contains("weights"),
                "error message must mention weights, got: {reason}"
            );
            // Verify message does not leak local filesystem path
            assert!(
                !reason.contains(&test_file.to_string_lossy().into_owned()),
                "reason must not leak file path"
            );
        }
        other => panic!("expected LoadError::Json(InvalidEnvelope), got: {other:?}"),
    }
}

fn build_stereo_wav_f32(num_frames: usize) -> Vec<u8> {
    let channels: u16 = 2;
    let bits: u16 = 32;
    let block_align: u16 = channels * (bits / 8); // 8 bytes per frame
    let sample_rate: u32 = 48_000;
    let byte_rate: u32 = sample_rate * u32::from(block_align);
    let data_len: u32 = (num_frames * usize::from(block_align)) as u32;
    let riff_len: u32 = 36 + data_len;

    let mut wav = Vec::with_capacity((44 + data_len as usize).min(4 * 1024 * 1024));
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_len.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
    wav.extend_from_slice(&channels.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&block_align.to_le_bytes());
    wav.extend_from_slice(&bits.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    wav.resize(44 + data_len as usize, 0);
    wav
}

#[test]
fn stereo_wav_frame_alignment_odd_and_max_boundaries() {
    use crate::dsp::cabsim::ir_parse::{MAX_IR_LENGTH, parse_wav_stereo};

    // Odd frame count (1 frame = 8 bytes) must be accepted for stereo float32.
    let odd = build_stereo_wav_f32(1);
    let (l, r, sr) = parse_wav_stereo(&odd).expect("1-frame stereo WAV must be accepted");
    assert_eq!(sr, 48_000);
    assert_eq!(l.len(), 1);
    assert_eq!(r.expect("right channel").len(), 1);

    let odd3 = build_stereo_wav_f32(3);
    let (l3, r3, _) = parse_wav_stereo(&odd3).expect("3-frame stereo WAV must be accepted");
    assert_eq!(l3.len(), 3);
    assert_eq!(r3.expect("right channel").len(), 3);

    // Non-frame-divisible stereo payload (4 extra bytes = half frame) must be rejected.
    let mut bad_payload = build_stereo_wav_f32(2);
    let bad_data_len = 2u32 * 8 + 4;
    let bad_riff_len = 36 + bad_data_len;
    bad_payload[4..8].copy_from_slice(&bad_riff_len.to_le_bytes());
    bad_payload[40..44].copy_from_slice(&bad_data_len.to_le_bytes());
    bad_payload.extend_from_slice(&[0u8; 4]);
    assert!(parse_wav_stereo(&bad_payload).is_err());

    // Exact MAX_IR_LENGTH frames accepted; MAX_IR_LENGTH + 1 rejected.
    let at_max = build_stereo_wav_f32(MAX_IR_LENGTH);
    let (lm, rm, _) = parse_wav_stereo(&at_max).expect("stereo WAV at MAX_IR_LENGTH accepted");
    assert_eq!(lm.len(), MAX_IR_LENGTH);
    assert_eq!(rm.expect("right channel").len(), MAX_IR_LENGTH);

    let over_max = build_stereo_wav_f32(MAX_IR_LENGTH + 1);
    assert!(
        parse_wav_stereo(&over_max).is_err(),
        "stereo WAV at MAX_IR_LENGTH + 1 must be rejected"
    );
}
