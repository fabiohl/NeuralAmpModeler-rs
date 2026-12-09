// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Production-loader integration coverage for a WaveNet with a multichannel
//! LSTM `condition_dsp` (`wavenet_condition_lstm_valid.nam`).
//!
//! Validates the enabled geometry path: loading through `build_model`, block-size
//! invariance, reset/reuse determinism, finite output, and closeness to the f64
//! reference oracle. The f64 oracle comparison is the primary numerical gate;
//! the C++ render is exercised separately by the ignored
//! `cpp_parity::test_wavenet_condition_lstm_valid_vs_mismatch_cpp_probe`.

use std::fs;
use std::path::PathBuf;

use neural_amp_modeler_rs::loader::dispatcher::build_model;
use neural_amp_modeler_rs::loader::nam_json::{NamModelData, parse_nam_json};
use neural_amp_modeler_rs::models::NamModel;
use neural_amp_modeler_rs::testing::reference_oracle::{PrecisionConfig, oracle_forward};

fn valid_fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/models/wavenet_condition_lstm_valid.nam")
}

fn load_fixture() -> NamModelData {
    let path = valid_fixture();
    let json = fs::read_to_string(&path).expect("read wavenet_condition_lstm_valid.nam");
    parse_nam_json(&json).expect("parse wavenet_condition_lstm_valid.nam")
}

fn sweep(n: usize) -> Vec<f32> {
    (0..n).map(|i| 0.5 * (i as f32 * 0.07).sin()).collect()
}

#[test]
fn condition_lstm_valid_loads_via_public_loader() {
    let data = load_fixture();
    let model = build_model(&data).expect("valid LSTM condition_dsp must load");
    assert_eq!(model.num_input_channels(), 1);
    assert_eq!(model.num_output_channels(), 1);
}

#[test]
fn condition_lstm_valid_output_is_finite_and_block_invariant() {
    let input = sweep(512);

    let run = |block: usize| -> Vec<f32> {
        let data = load_fixture();
        let mut model = build_model(&data).expect("build");
        model.reset(48_000, 64).expect("reset");
        let mut out = vec![0.0f32; input.len()];
        let mut pos = 0;
        while pos < input.len() {
            let n = (input.len() - pos).min(block);
            model.process(&input[pos..pos + n], &mut out[pos..pos + n]);
            pos += n;
        }
        out
    };

    let reference = run(512);
    assert!(reference.iter().all(|s| s.is_finite()));
    assert!(reference.iter().any(|&s| s != 0.0));

    for block in [1usize, 7, 64, 128, 256] {
        let out = run(block);
        for (i, (a, b)) in out.iter().zip(reference.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "block={block} mismatch at sample {i}"
            );
        }
    }
}

#[test]
fn condition_lstm_valid_reset_restores_initial_state() {
    let input = sweep(256);
    let data = load_fixture();
    let mut model = build_model(&data).expect("build");

    let mut out_a = vec![0.0f32; input.len()];
    model.reset(48_000, 64).expect("reset #1");
    model.process(&input, &mut out_a);

    let mut out_b = vec![0.0f32; input.len()];
    model.reset(48_000, 64).expect("reset #2");
    model.process(&input, &mut out_b);

    assert_eq!(
        out_a, out_b,
        "reset must restore the initial condition_dsp and layer state"
    );
}

#[test]
fn condition_lstm_valid_matches_f64_oracle() {
    let input = sweep(256);
    let data = load_fixture();

    let oracle = oracle_forward(
        &data,
        &input.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        &PrecisionConfig::default(),
    );

    let mut model = build_model(&data).expect("build");
    // The f64 oracle starts from the file's initial recurrent state with no
    // prewarm, so disable the production prewarm for an apples-to-apples check.
    model.set_prewarm_on_reset(false);
    model.reset(48_000, 256).expect("reset");
    let mut out = vec![0.0f32; input.len()];
    model.process(&input, &mut out);

    let esr: f64 = {
        let num: f64 = out
            .iter()
            .zip(oracle.iter())
            .map(|(a, b)| (*a as f64 - b).powi(2))
            .sum();
        let den: f64 = oracle.iter().map(|b| b * b).sum();
        num / den
    };
    assert!(
        esr < 1e-6,
        "loader-built WaveNet+LSTM condition_dsp diverged from f64 oracle: ESR={esr:e}"
    );
}
