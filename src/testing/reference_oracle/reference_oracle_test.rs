// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use std::path::PathBuf;

use crate::loader::nam_json::model::NamModelData;

use super::*;

#[test]
fn test_oracle_a2_multichannel_dispersion() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let nam_path = manifest_dir.join("tests/fixtures/models/wavenet_a2_max.nam");
    if !nam_path.exists() {
        return;
    }
    let json_data = std::fs::read_to_string(&nam_path).expect("Failed to read A2 Max model");
    let model_data: NamModelData =
        serde_json::from_str(&json_data).expect("Failed to parse A2 Max JSON");
    let cond_json = model_data
        .config
        .condition_dsp
        .as_ref()
        .expect("condition_dsp must exist");
    let cond_model: NamModelData =
        serde_json::from_value(cond_json.clone()).expect("Failed to parse condition_dsp JSON");

    let num_frames = 256;
    let input: Vec<f64> = (0..num_frames).map(|i| (i as f64 * 0.05).sin()).collect();
    let config = PrecisionConfig::default();
    let out = oracle_condition_dsp_channels(&cond_model, &input, &config)
        .expect("A2 Max condition_dsp must be in the oracle domain");

    let num_channels = 8;
    assert_eq!(
        out.len(),
        num_frames * num_channels,
        "Expected {} interleaved samples ({} frames × {} channels), got {}",
        num_frames * num_channels,
        num_frames,
        num_channels,
        out.len()
    );

    // Compute standard deviation across channels per frame after initial receptive field window (frames 64..256).
    let mut total_std = 0.0;
    let mut valid_frames = 0;
    for f in 64..num_frames {
        let frame_slice = &out[f * num_channels..(f + 1) * num_channels];
        let mean = frame_slice.iter().sum::<f64>() / num_channels as f64;
        let variance =
            frame_slice.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / num_channels as f64;
        total_std += variance.sqrt();
        valid_frames += 1;
    }
    let avg_std = total_std / valid_frames as f64;
    println!("// Measured: average inter-channel std dev = {avg_std:.6e}");
    assert!(
        avg_std > 1e-4,
        "Expected inter-channel std dev > 1e-4, got {avg_std:.6e}"
    );
}

fn load_fixture(name: &str) -> NamModelData {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/models")
        .join(name);
    let json =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("failed to read {name}: {e}"));
    serde_json::from_str(&json).unwrap_or_else(|e| panic!("failed to parse {name}: {e}"))
}

#[test]
fn oracle_domain_accepts_two_array_a1_and_a2() {
    let a1 = load_fixture("BossWN-standard.nam");
    assert!(
        super::oracle_domain(&a1).is_ok(),
        "two-array A1 must be supported"
    );

    let a2 = load_fixture("wavenet_a2_lite.nam");
    assert!(super::oracle_domain(&a2).is_ok(), "A2 must be supported");
}

#[test]
fn oracle_domain_rejects_unknown_architecture() {
    let mut model = load_fixture("BossWN-standard.nam");
    model.architecture = "UnknownFutureArchitecture".to_string();
    assert!(matches!(
        super::oracle_domain(&model),
        Err(OracleError::UnsupportedArchitecture { .. })
    ));
}

#[test]
fn oracle_domain_and_forward_support_container_fixture() {
    let container = load_fixture("a2_example.nam");
    assert_eq!(container.architecture, "SlimmableContainer");
    assert!(
        super::oracle_domain(&container).is_ok(),
        "SlimmableContainer a2_example.nam must be supported natively in f64 oracle"
    );

    let input: Vec<f64> = (0..128).map(|i| 0.25 * (i as f64 * 0.05).sin()).collect();
    let cfg = PrecisionConfig::default();

    // Default (None) picks the highest max_value submodel (slot 1, max_value=1.0).
    let default_out = super::try_oracle_forward(&container, &input, &cfg)
        .expect("default SlimmableContainer f64 oracle must succeed");
    let slot1_out = super::oracle_slimmable_container_forward(&container, &input, &cfg, Some(1.0))
        .expect("slot 1 f64 oracle must succeed");
    assert_eq!(default_out, slot1_out);
    assert_eq!(default_out.len(), input.len());
    assert!(default_out.iter().all(|s| s.is_finite()));

    // Slot 0 (slim_value = 0.25 < 0.5) selects the first submodel and matches it directly.
    let slot0_out = super::oracle_slimmable_container_forward(&container, &input, &cfg, Some(0.25))
        .expect("slot 0 f64 oracle must succeed");
    let sub0_json = container.config.submodels.as_ref().unwrap()[0]
        .get("model")
        .unwrap();
    let sub0_data: NamModelData =
        serde::Deserialize::deserialize(sub0_json).expect("deserialize submodel 0");
    let sub0_direct =
        super::try_oracle_forward(&sub0_data, &input, &cfg).expect("direct submodel 0 oracle");
    assert_eq!(slot0_out, sub0_direct);
}

#[test]
fn oracle_domain_rejects_single_array_and_slimmable_wavenet() {
    let head = load_fixture("wavenet_head_dilation.nam");
    assert!(matches!(
        super::oracle_domain(&head),
        Err(OracleError::UnsupportedTopology { .. })
    ));

    let slimmable = load_fixture("slimmable_wavenet.nam");
    assert!(matches!(
        super::oracle_domain(&slimmable),
        Err(OracleError::UnsupportedTopology { .. })
    ));
}

#[test]
#[should_panic(expected = "f64 reference oracle")]
fn oracle_forward_panics_instead_of_returning_silence() {
    let mut model = load_fixture("BossWN-standard.nam");
    model.architecture = "SlimmableContainer".to_string();
    let _ = oracle_forward(&model, &[0.0; 8], &PrecisionConfig::default());
}

#[test]
fn oracle_domain_rejects_unsupported_condition_dsp() {
    let mut model = load_fixture("wavenet_condition_dsp.nam");
    let condition = model
        .config
        .condition_dsp
        .as_mut()
        .expect("fixture must embed condition_dsp");
    condition["architecture"] = serde_json::Value::String("Linear".to_string());

    assert!(matches!(
        super::oracle_domain(&model),
        Err(OracleError::UnsupportedTopology { .. })
    ));
}

// ── Multichannel LSTM oracle ─────────────────────────────────────────

fn load_lstm_fixture(name: &str) -> NamModelData {
    load_fixture(name)
}

fn sweep_like(n: usize) -> Vec<f64> {
    (0..n).map(|i| (i as f64 * 0.017).sin() * 0.5).collect()
}

#[test]
fn lstm_multichannel_interleaving_and_length() {
    let model = load_lstm_fixture("lstm_mc1x3.nam");
    let input = sweep_like(64);
    let out = super::try_oracle_forward(&model, &input, &PrecisionConfig::default())
        .expect("multichannel LSTM must be in the oracle domain");
    assert_eq!(out.len(), 64 * 3, "expected interleaved 3-channel output");
    // Channels must not be identical (a broadcast would make them identical).
    let mut identical = true;
    for f in 0..64 {
        if out[f * 3] != out[f * 3 + 1] || out[f * 3 + 1] != out[f * 3 + 2] {
            identical = false;
            break;
        }
    }
    assert!(
        !identical,
        "output channels are identical — head projection not per-channel"
    );
}

#[test]
fn lstm_multichannel_2x2_stereo_input() {
    let model = load_lstm_fixture("lstm_mc2x2.nam");
    // 2-channel interleaved input, 64 frames.
    let mut input = vec![0.0f64; 128];
    for f in 0..64 {
        input[f * 2] = (f as f64 * 0.05).sin();
        input[f * 2 + 1] = 0.5 * (f as f64 * 0.11).cos();
    }
    let out = super::try_oracle_forward(&model, &input, &PrecisionConfig::default())
        .expect("2x2 multichannel LSTM must be in the oracle domain");
    assert_eq!(out.len(), 128);
    assert!(out.iter().all(|v| v.is_finite()));
}

#[test]
fn lstm_multichannel_rejects_bad_input_length() {
    let model = load_lstm_fixture("lstm_mc2x2.nam");
    let input = vec![0.1f64; 7]; // not a multiple of in_channels=2
    assert!(matches!(
        super::try_oracle_forward(&model, &input, &PrecisionConfig::default()),
        Err(OracleError::UnsupportedTopology { .. })
    ));
}

#[test]
fn lstm_multichannel_rejects_invalid_shapes() {
    let base = load_lstm_fixture("lstm_mc1x3.nam");

    // in_channels = 0
    let mut m = base.clone();
    m.config.in_channels = Some(0);
    assert!(matches!(
        super::oracle_domain(&m),
        Err(OracleError::UnsupportedTopology { .. })
    ));

    // out_channels = 0
    let mut m = base.clone();
    m.config.out_channels = Some(0);
    assert!(matches!(
        super::oracle_domain(&m),
        Err(OracleError::UnsupportedTopology { .. })
    ));

    // input_size mismatch (input_size != in_channels)
    let mut m = base.clone();
    m.config.input_size = Some(2);
    assert!(matches!(
        super::oracle_domain(&m),
        Err(OracleError::UnsupportedTopology { .. })
    ));

    // Truncated weight stream
    let mut m = base.clone();
    m.weights.pop();
    assert!(matches!(
        super::oracle_domain(&m),
        Err(OracleError::UnsupportedTopology { .. })
    ));

    // Extra weight
    let mut m = base;
    m.weights.push(0.0);
    assert!(matches!(
        super::oracle_domain(&m),
        Err(OracleError::UnsupportedTopology { .. })
    ));
}

#[test]
fn lstm_multichannel_prefix_is_fragmentation_invariant() {
    // The oracle processes frame-by-frame; a prefix of the input must produce
    // exactly the prefix of the full output (block-of-1 equivalence).
    let model = load_lstm_fixture("lstm_mc2x2.nam");
    let input: Vec<f64> = (0..200).map(|i| (i as f64 * 0.037).sin() * 0.7).collect();
    let full = super::try_oracle_forward(&model, &input, &PrecisionConfig::default()).unwrap();
    for frames in [1usize, 7, 64, 100] {
        let partial = &input[..frames * 2];
        let out = super::try_oracle_forward(&model, partial, &PrecisionConfig::default()).unwrap();
        assert_eq!(out.len(), frames * 2);
        for (i, (a, b)) in out.iter().zip(full[..frames * 2].iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "mismatch at sample {i}");
        }
    }
}

#[test]
fn lstm_multichannel_silence_and_reset_semantics() {
    // Silence in → finite output; repeated fresh calls are bit-identical
    // (oracle is stateless across calls; initial states come from the file).
    let model = load_lstm_fixture("lstm_mc1x3.nam");
    let zeros = vec![0.0f64; 128];
    let a = super::try_oracle_forward(&model, &zeros, &PrecisionConfig::default()).unwrap();
    let b = super::try_oracle_forward(&model, &zeros, &PrecisionConfig::default()).unwrap();
    assert!(a.iter().all(|v| v.is_finite()));
    assert_eq!(a, b, "oracle must be deterministic across fresh calls");

    // Non-zero initial hidden/cell in the fixture must influence the output:
    // a zero-initialised clone of the same fixture must differ.
    let mut zeroed = model.clone();
    // hidden init (2 f32) + cell init (2 f32) sit right after layer-0 gate weights+bias.
    // For lstm_mc1x3: 4*2*(1+2)=24 gate weights + 8 bias = 32 floats, then 4 state floats.
    for v in zeroed.weights.iter_mut().take(36).skip(32) {
        *v = 0.0;
    }
    let c = super::try_oracle_forward(&zeroed, &zeros, &PrecisionConfig::default()).unwrap();
    assert_ne!(a, c, "initial hidden/cell state must influence the output");
}

#[test]
fn lstm_multichannel_head_projection_matches_hand_computation() {
    // Single frame, hidden=1, 1 layer, in=1 -> out=2, with hand-set weights.
    // Weights layout: gates [I,F,G,O][H=1][IH=2] row-major, bias[4],
    // init hidden[1], init cell[1], head [out=2][h=1], head_bias[2].
    let mut model = load_lstm_fixture("lstm_mc1x3.nam");
    // Repurpose the parsed model with fully known weights.
    let h = 1usize;
    let ih = 2usize;
    let mut w = Vec::new();
    // gate I: w_ih = [0.5, -0.25], gate F: [0.1, 0.2], gate G: [0.3, -0.1], gate O: [-0.2, 0.4]
    // layout [gate][H][IH] row-major with H=1
    w.extend_from_slice(&[0.5f32, -0.25]); // I
    w.extend_from_slice(&[0.1f32, 0.2]); // F
    w.extend_from_slice(&[0.3f32, -0.1]); // G
    w.extend_from_slice(&[-0.2f32, 0.4]); // O
    w.extend_from_slice(&[0.1, -0.2, 0.05, 0.3]); // biases I,F,G,O
    w.push(0.25f32); // initial hidden
    w.push(-0.125f32); // initial cell
    w.extend_from_slice(&[0.75f32, -0.5]); // head weights [out=2][h=1] row-major
    w.extend_from_slice(&[0.1f32, -0.05]); // head biases
    model.weights = w;
    model.config.num_layers = Some(1);
    model.config.hidden_size = Some(h);
    model.config.input_size = Some(1);
    model.config.in_channels = Some(1);
    model.config.out_channels = Some(2);

    let x = 0.7f64;
    let out = super::try_oracle_forward(&model, &[x], &PrecisionConfig::default()).unwrap();
    assert_eq!(out.len(), 2);

    // Independent hand computation in f64.
    let sig = |v: f64| 1.0 / (1.0 + (-v).exp());
    let ih_f = x;
    let hh = 0.25f64;
    let gates = [
        0.1 + ih_f * 0.5 + hh * -0.25, // I
        -0.2 + ih_f * 0.1 + hh * 0.2,  // F
        0.05 + ih_f * 0.3 + hh * -0.1, // G
        0.3 + ih_f * -0.2 + hh * 0.4,  // O
    ];
    let ig = sig(gates[0]);
    let fg = sig(gates[1]);
    let gg = gates[2].tanh();
    let og = sig(gates[3]);
    let cell = fg * (-0.125f64) + ig * gg;
    let hid = og * cell.tanh();
    let exp0 = 0.1f64 + hid * 0.75;
    let exp1 = -0.05f64 + hid * -0.5;
    let _ = ih;
    // f32 weight storage + FMA in the oracle vs separate mul/add here:
    // tolerate f32-level rounding, far tighter than any DSP divergence.
    assert!((out[0] - exp0).abs() < 1e-6, "ch0: {} vs {exp0}", out[0]);
    assert!((out[1] - exp1).abs() < 1e-6, "ch1: {} vs {exp1}", out[1]);
}

#[test]
fn lstm_multichannel_matches_independent_recurrence() {
    // Independent reimplementation of the LSTM equations (no shared code with
    // the oracle): verifies gate order (I,F,G,O), head layout and interleaving.
    let model = load_lstm_fixture("lstm_mc1x3.nam");
    let input = sweep_like(32);
    let cfg = PrecisionConfig::default();
    let actual = super::try_oracle_forward(&model, &input, &cfg).unwrap();

    let h = 2usize;
    let w = &model.weights;
    let gate_w = &w[..4 * h * (1 + h)];
    let bias = &w[4 * h * (1 + h)..4 * h * (1 + h) + 4 * h];
    let mut hidden = [
        w[4 * h * (1 + h) + 4 * h] as f64,
        w[4 * h * (1 + h) + 4 * h + 1] as f64,
    ];
    let mut cell = [
        w[4 * h * (1 + h) + 4 * h + 2] as f64,
        w[4 * h * (1 + h) + 4 * h + 3] as f64,
    ];
    let head_off = 4 * h * (1 + h) + 4 * h + 2 * h;
    let head_w = &w[head_off..head_off + 3 * h];
    let head_b = &w[head_off + 3 * h..head_off + 3 * h + 3];

    let sig = |v: f64| 1.0 / (1.0 + (-v).exp());
    let mut expected = Vec::with_capacity(input.len() * 3);
    for &x in &input {
        let mut new_cell = cell;
        let mut new_hidden = hidden;
        for j in 0..h {
            let mut pre = [0.0f64; 4];
            for (g, p) in pre.iter_mut().enumerate() {
                let base = g * h * (1 + h) + j * (1 + h);
                *p = bias[g * h + j] as f64 + x * gate_w[base] as f64;
                for k in 0..h {
                    *p += hidden[k] * gate_w[base + 1 + k] as f64;
                }
            }
            let ig = sig(pre[0]);
            let fg = sig(pre[1]);
            let gg = pre[2].tanh();
            let og = sig(pre[3]);
            new_cell[j] = fg * cell[j] + ig * gg;
            new_hidden[j] = og * new_cell[j].tanh();
        }
        cell = new_cell;
        hidden = new_hidden;
        for c in 0..3 {
            let mut y = head_b[c] as f64;
            for j in 0..h {
                y += hidden[j] * head_w[c * h + j] as f64;
            }
            expected.push(y);
        }
    }
    for (i, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!((a - b).abs() < 1e-10, "mismatch at {i}: {a} vs {b}");
    }
}

// ── LSTM oracle domain hardening (checked arithmetic, no panics) ────────────

fn lstm_model(
    num_layers: usize,
    hidden_size: usize,
    in_channels: usize,
    out_channels: usize,
    input_size: Option<usize>,
    weights: Vec<f32>,
) -> crate::loader::nam_json::model::NamModelData {
    let mut config = crate::loader::nam_json::model::NamConfig::new(vec![]);
    config.num_layers = Some(num_layers);
    config.hidden_size = Some(hidden_size);
    config.in_channels = Some(in_channels);
    config.out_channels = Some(out_channels);
    config.input_size = input_size;
    NamModelData::new(
        Some("0.5.0".to_string()),
        "LSTM".to_string(),
        config,
        weights,
        Some(48000.0),
        None,
        crate::loader::nam_json::WeightsLayout::Original,
    )
}

fn valid_tiny_lstm() -> NamModelData {
    // 1 layer, h=1, in=1, out=1: gates 4*1*(1+1)=8 + bias 4 + hidden 1 + cell 1 = 14
    // + head (1*1 + 1) = 16 weights.
    lstm_model(1, 1, 1, 1, Some(1), vec![0.01; 16])
}

#[test]
fn lstm_domain_accepts_tiny_valid_model() {
    let model = valid_tiny_lstm();
    assert!(validate_lstm_domain(&model).is_ok());
    let out = oracle_lstm_channels(&model, &[0.25, -0.5], &PrecisionConfig::default())
        .expect("tiny valid model must run");
    assert_eq!(out.len(), 2);
}

#[test]
fn lstm_domain_rejects_weight_count_mismatch() {
    let mut truncated = valid_tiny_lstm();
    truncated.weights.pop();
    assert!(validate_lstm_domain(&truncated).is_err());

    let mut extended = valid_tiny_lstm();
    extended.weights.push(0.0);
    assert!(validate_lstm_domain(&extended).is_err());
}

#[test]
fn lstm_domain_rejects_extreme_geometry_without_overflow() {
    // usize::MAX dimensions must fail closed, never wrap or allocate.
    for (layers, hidden, in_ch, out_ch, in_size) in [
        (usize::MAX, 1, 1, 1, Some(1)),
        (1, usize::MAX, 1, 1, Some(1)),
        (1, 1, usize::MAX, 1, Some(usize::MAX)),
        (1, 1, 1, usize::MAX, Some(1)),
        (2, usize::MAX / 2, 1, 1, Some(1)),
        (usize::MAX / 2, 2, 1, 1, Some(1)),
        (1, usize::MAX - 1, 3, 2, Some(3)),
    ] {
        let model = lstm_model(layers, hidden, in_ch, out_ch, in_size, Vec::new());
        assert!(
            validate_lstm_domain(&model).is_err(),
            "extreme geometry must be rejected: layers={layers} hidden={hidden} in={in_ch} out={out_ch}"
        );
    }
}

#[test]
fn lstm_domain_rejects_huge_weight_count_mismatch() {
    // Large-but-representable geometry: first-layer count does not fit the
    // (empty) weight stream; must fail as mismatch, not allocate or wrap.
    let model = lstm_model(2, 100_000, 3, 2, Some(3), Vec::new());
    assert!(validate_lstm_domain(&model).is_err());
}

#[test]
fn lstm_domain_rejects_boundary_overflow_in_head() {
    // out_channels * hidden_size alone must not fit alongside the layer block:
    // gate block is satisfiable only if checked math is used downstream.
    let model = lstm_model(1, usize::MAX / 2, 1, usize::MAX / 2, Some(1), Vec::new());
    assert!(validate_lstm_domain(&model).is_err());
}

#[test]
fn lstm_oracle_output_len_overflow_is_rejected_before_allocation() {
    // input length is attacker-controlled via the slice length; emulate a
    // near-overflow product via geometry instead: out_channels huge fails at
    // domain validation, so oracle_lstm_channels must also error (not panic).
    let model = lstm_model(1, 1, 1, usize::MAX, Some(1), Vec::new());
    assert!(oracle_lstm_channels(&model, &[0.5], &PrecisionConfig::default()).is_err());
}

#[test]
fn lstm_domain_rejects_zero_dims() {
    for (layers, hidden, in_ch, out_ch) in [(0, 1, 1, 1), (1, 0, 1, 1), (1, 1, 0, 1), (1, 1, 1, 0)]
    {
        let model = lstm_model(layers, hidden, in_ch, out_ch, None, Vec::new());
        assert!(validate_lstm_domain(&model).is_err());
    }
}

#[test]
fn lstm_oracle_rejects_misaligned_input() {
    // 2-channel input model: gate weights 4*1*(2+1)=12 + bias 4 + hidden 1 + cell 1
    // + head (1*1 + 1) = 20 weights.
    let model = lstm_model(1, 1, 2, 1, Some(2), vec![0.01; 20]);
    let err = oracle_lstm_channels(&model, &[0.1, 0.2, 0.3], &PrecisionConfig::default())
        .expect_err("input not a multiple of in_channels must be rejected");
    assert!(matches!(err, OracleError::UnsupportedTopology { .. }));
}
// ── try_compute_esr_f64 (fail-closed ESR) ───────────────────────────

#[test]
fn try_esr_identical_is_zero() {
    let x = [1.0, -2.5, 3.25, 0.0];
    assert_eq!(try_compute_esr_f64(&x, &x).unwrap(), 0.0);
}

#[test]
fn try_esr_known_value() {
    let reference = [1.0, 0.0];
    let test = [0.9, 0.0];
    let esr = try_compute_esr_f64(&reference, &test).unwrap();
    assert!((esr - 0.01).abs() < 1e-12, "expected 0.01, got {esr}");
}

#[test]
fn try_esr_rejects_prefix_truncation() {
    let reference = [1.0, 2.0, 3.0, 4.0];
    let test = [1.0, 2.0];
    assert_eq!(
        try_compute_esr_f64(&reference, &test),
        Err(EsrError::LengthMismatch {
            reference: 4,
            test: 2,
        })
    );
    assert_eq!(
        try_compute_esr_f64(&test, &reference),
        Err(EsrError::LengthMismatch {
            reference: 2,
            test: 4,
        })
    );
}

#[test]
fn try_esr_rejects_empty_inputs() {
    assert_eq!(try_compute_esr_f64(&[], &[]), Err(EsrError::Empty));
    assert_eq!(
        try_compute_esr_f64(&[1.0], &[]),
        Err(EsrError::LengthMismatch {
            reference: 1,
            test: 0,
        })
    );
    assert_eq!(
        try_compute_esr_f64(&[], &[1.0]),
        Err(EsrError::LengthMismatch {
            reference: 0,
            test: 1,
        })
    );
}

#[test]
fn try_esr_rejects_non_finite_samples() {
    let nan_ref = [1.0, f64::NAN, 3.0];
    let ok = [1.0, 2.0, 3.0];
    assert_eq!(
        try_compute_esr_f64(&nan_ref, &ok),
        Err(EsrError::NonFinite { index: 1 })
    );
    let inf_test = [1.0, 2.0, f64::INFINITY];
    assert_eq!(
        try_compute_esr_f64(&ok, &inf_test),
        Err(EsrError::NonFinite { index: 2 })
    );
    let neg_inf_ref = [f64::NEG_INFINITY, 1.0];
    assert_eq!(
        try_compute_esr_f64(&neg_inf_ref, &[0.5, 1.0]),
        Err(EsrError::NonFinite { index: 0 })
    );
}

#[test]
fn try_esr_zero_reference_semantics() {
    // Zero reference with zero noise is a perfect match; with non-zero noise it is infinite.
    assert_eq!(try_compute_esr_f64(&[0.0, 0.0], &[0.0, 0.0]).unwrap(), 0.0);
    assert_eq!(
        try_compute_esr_f64(&[0.0, 0.0], &[0.0, 1.0]).unwrap(),
        f64::INFINITY
    );
}

#[test]
fn try_esr_matches_legacy_on_wellformed_inputs() {
    let reference = [0.5, -1.25, 3.0, -0.125];
    let test = [0.25, -1.0, 2.5, 0.0];
    let legacy = compute_esr_f64(&reference, &test);
    let checked = try_compute_esr_f64(&reference, &test).expect("well-formed inputs");
    assert_eq!(legacy.to_bits(), checked.to_bits());
}

#[test]
fn esr_error_implements_standard_error_traits() {
    let error = EsrError::LengthMismatch {
        reference: 3,
        test: 2,
    };
    assert_eq!(
        error.to_string(),
        "ESR length mismatch: reference has 3 samples, test has 2"
    );
    let _: &dyn std::error::Error = &error;
}

// ── Linear geometry fail-closed ─────────────────────────────────────

fn linear_fixture(name: &str) -> crate::loader::nam_json::model::NamModelData {
    load_fixture(name)
}

#[test]
fn linear_mono_accepted_by_generic_path() {
    let model = linear_fixture("linear_test.nam");
    let input = [0.5, -0.25, 0.125, 0.75];
    let via_generic = try_oracle_forward(&model, &input, &PrecisionConfig::default())
        .expect("mono Linear must stay in the oracle domain");
    let direct = oracle_linear_forward(&model, &input, &PrecisionConfig::default());
    assert_eq!(via_generic, direct);
    assert!(via_generic.iter().all(|v| v.is_finite()));
}

#[test]
fn linear_1_to_n_rejected_by_generic_path() {
    let model = linear_fixture("linear_1x2.nam");
    let input = [0.5, -0.25, 0.125, 0.75];
    match try_oracle_forward(&model, &input, &PrecisionConfig::default()) {
        Err(OracleError::UnsupportedTopology { architecture, .. }) => {
            assert_eq!(architecture, "Linear")
        }
        other => panic!("expected UnsupportedTopology for 1->2 Linear, got {other:?}"),
    }
    assert!(matches!(
        super::oracle_domain(&model),
        Err(OracleError::UnsupportedTopology {
            architecture: "Linear",
            ..
        })
    ));
}

#[test]
fn linear_n_to_1_rejected_by_generic_path() {
    let model = linear_fixture("linear_2x1.nam");
    let input = [0.5, -0.25, 0.125, 0.75];
    match try_oracle_forward(&model, &input, &PrecisionConfig::default()) {
        Err(OracleError::UnsupportedTopology { architecture, .. }) => {
            assert_eq!(architecture, "Linear")
        }
        other => panic!("expected UnsupportedTopology for 2->1 Linear, got {other:?}"),
    }
}

#[test]
fn linear_n_to_n_rejected_by_generic_path_but_supported_multichannel() {
    let model = linear_fixture("linear_2x2_shared.nam");
    let input = vec![
        vec![0.5, -0.25, 0.125, 0.75],
        vec![0.25, 0.5, -0.125, 0.125],
    ];
    match try_oracle_forward(&model, &input.concat(), &PrecisionConfig::default()) {
        Err(OracleError::UnsupportedTopology { architecture, .. }) => {
            assert_eq!(architecture, "Linear")
        }
        other => panic!("expected UnsupportedTopology for 2->2 Linear, got {other:?}"),
    }
    let out = oracle_linear_multichannel(&model, &input);
    assert_eq!(out.len(), 2);
    assert!(out.iter().all(|ch| ch.len() == input[0].len()));
    assert!(out.iter().flatten().all(|v| v.is_finite()));
    let any_nonzero = out.iter().flatten().any(|&v| v != 0.0);
    assert!(
        any_nonzero,
        "non-zero input must not yield a silent zero vector"
    );
}

#[test]
#[should_panic(expected = "mono Linear models only")]
fn linear_forward_panics_on_multichannel() {
    let model = linear_fixture("linear_2x2_shared.nam");
    let input = [0.5, -0.25, 0.125, 0.75];
    let _ = oracle_linear_forward(&model, &input, &PrecisionConfig::default());
}

#[test]
fn try_esr_tiny_reference_is_not_reported_as_perfect() {
    // Measured: 1e-200 squared underflows f64; the error equals the full reference energy.
    let esr = try_compute_esr_f64(&[1e-200], &[0.0]).expect("finite inputs");
    assert!((esr - 1.0).abs() < 1e-12, "expected 1.0, got {esr}");
}

#[test]
fn try_esr_tiny_reference_keeps_relative_error() {
    let reference = [1e-200, -2e-200];
    let test = [0.9e-200, -1.8e-200];
    let esr = try_compute_esr_f64(&reference, &test).expect("finite inputs");
    assert!((esr - 0.01).abs() < 1e-12, "expected 0.01, got {esr}");
}

#[test]
fn try_esr_huge_values_stay_finite() {
    // Measured: squared differences of 2e200 overflow f64 on the direct path.
    let esr = try_compute_esr_f64(&[1e200, -1e200], &[-1e200, 1e200]).expect("finite inputs");
    assert!((esr - 4.0).abs() < 1e-12, "expected 4.0, got {esr}");
    let esr = try_compute_esr_f64(&[1e300], &[0.9e300]).expect("finite inputs");
    assert!((esr - 0.01).abs() < 1e-12, "expected 0.01, got {esr}");
}

#[test]
fn try_esr_zero_reference_with_tiny_test_is_infinite() {
    assert_eq!(
        try_compute_esr_f64(&[0.0, 0.0], &[0.0, 1e-200]).expect("finite inputs"),
        f64::INFINITY
    );
}

#[test]
fn try_esr_exact_ratio_across_magnitudes_never_nan_or_zero() {
    let expected = 0.0725 / 1.3125;
    for exp in (-250..=300).step_by(7) {
        let scale = 10f64.powi(exp);
        let reference = [scale, -0.5 * scale, 0.25 * scale];
        let test = [0.9 * scale, -0.5 * scale, 0.0];
        let esr = try_compute_esr_f64(&reference, &test).expect("finite inputs");
        assert!(
            esr.is_finite(),
            "scale 1e{exp}: ESR must be finite, got {esr}"
        );
        assert!(
            (esr - expected).abs() < 1e-9,
            "scale 1e{exp}: expected {expected}, got {esr}"
        );
    }
}

#[test]
fn legacy_esr_shares_extreme_range_numerics_and_prefix_contract() {
    let tiny = compute_esr_f64(&[1e-200], &[0.0]);
    assert!(
        (tiny - 1.0).abs() < 1e-12,
        "legacy ESR must not report 0.0 for 1e-200, got {tiny}"
    );
    assert_eq!(compute_esr_f64(&[], &[]), 0.0);
    assert_eq!(compute_esr_f64(&[1.0, 2.0, 3.0], &[1.0]), 0.0);
}

#[test]
fn linear_mono_matches_hand_expanded_fir_with_bias() {
    // Fixture kernel [0.125, 0.25, 0.5, 1.0] (receptive_field 4) and bias 0.1 (f32, widened).
    let model = linear_fixture("linear_test.nam");
    let input = [0.5, -0.25, 0.125, 0.75];
    let b = f64::from(0.1f32);
    let expected = [
        b + 0.125 * 0.5,
        b + 0.125 * -0.25 + 0.25 * 0.5,
        b + 0.125 * 0.125 + 0.25 * -0.25 + 0.5 * 0.5,
        b + 0.125 * 0.75 + 0.25 * 0.125 + 0.5 * -0.25 + 1.0 * 0.5,
    ];
    let out = oracle_linear_forward(&model, &input, &PrecisionConfig::default());
    assert_eq!(out.len(), expected.len());
    for (i, (o, e)) in out.iter().zip(expected.iter()).enumerate() {
        assert!((o - e).abs() < 1e-15, "sample {i}: expected {e}, got {o}");
    }
}

#[test]
fn linear_n_to_n_shared_kernel_matches_hand_values() {
    // Fixture: receptive_field 8, shared kernel w[0..8], bias w[8] (f32 widened).
    let model = linear_fixture("linear_2x2_shared.nam");
    let w: Vec<f64> = model.weights.iter().map(|&x| f64::from(x)).collect();
    let bias = w[8];
    let x0 = [0.5, -0.25, 0.125, 0.75];
    let x1 = [0.25, 0.5, -0.125, 0.125];
    let out = oracle_linear_multichannel(&model, &[x0.to_vec(), x1.to_vec()]);
    assert_eq!(out.len(), 2);

    let y00 = bias + w[0] * x0[0];
    let y10 = bias + w[0] * x1[0];
    assert!(
        (out[0][0] - y00).abs() < 1e-12,
        "ch0[0]: expected {y00}, got {}",
        out[0][0]
    );
    assert!(
        (out[1][0] - y10).abs() < 1e-12,
        "ch1[0]: expected {y10}, got {}",
        out[1][0]
    );

    for (ch, x) in [x0, x1].iter().enumerate() {
        for i in 0..x.len() {
            let mut acc = bias;
            for k in 0..8 {
                if i >= k {
                    acc += w[k] * x[i - k];
                }
            }
            assert!(
                (out[ch][i] - acc).abs() < 1e-12,
                "ch{ch}[{i}]: expected {acc}, got {}",
                out[ch][i]
            );
        }
    }
}
