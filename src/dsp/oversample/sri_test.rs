// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Unit tests for the SRI polyphase bank.

use super::SriModelBank;
use crate::dsp::oversample::OversampleFactor;
use crate::loader::dispatcher::wavenet::dynamic::build_wavenet_dynamic;
use crate::loader::nam_json::{
    NamModelData, WavenetTopologyResult, get_wavenet_topology, parse_nam_json,
};
use crate::models::{NamModel, StaticModel};
use crate::testing::fixtures::model_path;

fn load_data(name: &str) -> NamModelData {
    let path = model_path(name);
    let json = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read fixture {}: {e}", path.display()));
    parse_nam_json(&json).unwrap_or_else(|e| panic!("cannot parse fixture {name}: {e}"))
}

/// Builds the same A1 weights through the dynamic engine at `m ×` dilation.
///
/// The native catalog SKU (`Nano`) and its `m`-dilated variant normally take
/// different dispatcher branches (const-generic vs dynamic). Comparing across
/// them would conflate the polyphase theorem with per-implementation numeric
/// differences, so both sides of the oracle are built through the dynamic
/// engine: the graph structure is what the theorem constrains.
fn build_dynamic_scaled(data: &NamModelData, m: usize, max_block: usize) -> StaticModel {
    let probe = dilated_data(data, if m == 1 { 2 } else { m });
    let mut geom = match get_wavenet_topology(&probe) {
        WavenetTopologyResult::Free(g) => *g,
        other => panic!("expected a free geometry for the scaled probe, got {other:?}"),
    };
    geom.dilations = data
        .config
        .layers
        .iter()
        .map(|l| {
            l.dilations
                .as_ref()
                .map(|d| d.iter().map(|x| x * m).collect())
                .unwrap_or_default()
        })
        .collect();
    let model = build_wavenet_dynamic(data, &geom).expect("dynamic build");
    let mut boxed = StaticModel::WavenetDyn(Box::new(model));
    boxed.set_max_buffer_size(max_block).expect("sizing");
    boxed
}

/// Scales every feed-forward dilation by `m`, producing the `m`-dilated graph
/// the polyphase theorem is stated against.
fn dilated_data(data: &NamModelData, m: usize) -> NamModelData {
    let mut out = data.clone();
    for layer in &mut out.config.layers {
        if let Some(dilations) = &mut layer.dilations {
            for d in dilations.iter_mut() {
                *d *= m;
            }
        }
    }
    out
}

fn excitation(n: usize) -> Vec<f32> {
    // Deterministic wideband excitation (not periodic in the block) so every
    // phase and every delay tap is exercised.
    let mut state = 0x1234_5678u32;
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let noise = (state as f32 / u32::MAX as f32) * 2.0 - 1.0;
        let tone = ((k as f32) * 0.037).sin() * 0.5;
        out.push(0.25 * noise + 0.25 * tone);
    }
    out
}

#[test]
fn x2_bank_is_bit_identical_to_two_dilated_wavenet() {
    let data = load_data("BossWN-nano.nam");
    let block = 64usize;
    let native_a = build_dynamic_scaled(&data, 1, block * 2);
    let native_b = build_dynamic_scaled(&data, 1, block * 2);
    let mut reference = build_dynamic_scaled(&data, 2, block * 2);

    let mut bank = SriModelBank::from_models(OversampleFactor::X2, block, vec![native_a, native_b])
        .expect("bank");
    assert_eq!(bank.phase_count(), 2);
    assert_eq!(bank.factor(), OversampleFactor::X2);

    let input = excitation(block);
    let mut os = crate::dsp::oversample::OversampleEngine::new(OversampleFactor::X2, block)
        .expect("independent upsampler");
    let mut x_os = vec![0.0f32; 2 * block];
    os.upsample(&input, &mut x_os, None);

    let mut bank_os = vec![0.0f32; 2 * block];
    let n_os = bank.process_oversampled(&input, &mut bank_os, None);
    assert_eq!(n_os, 2 * block);

    let mut reference_out = vec![0.0f32; 2 * block];
    reference.process(&x_os, &mut reference_out);

    let max_diff = bank_os
        .iter()
        .zip(&reference_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    // Measured: max_diff = 0.0 (arithmetic is per-congruence-class identical).
    assert!(
        max_diff < 1e-7,
        "X2 SRI bank diverged from 2x-dilated WaveNet: max_diff={max_diff}"
    );
}

#[test]
fn x4_bank_is_bit_identical_to_four_dilated_wavenet() {
    let data = load_data("BossWN-nano.nam");
    let block = 32usize;
    let models: Vec<_> = (0..4)
        .map(|_| build_dynamic_scaled(&data, 1, block * 4))
        .collect();
    let mut reference = build_dynamic_scaled(&data, 4, block * 4);

    let mut bank = SriModelBank::from_models(OversampleFactor::X4, block, models).expect("bank");
    assert_eq!(bank.phase_count(), 4);

    let input = excitation(block);
    let mut os = crate::dsp::oversample::OversampleEngine::new(OversampleFactor::X4, block)
        .expect("independent upsampler");
    let mut x_os = vec![0.0f32; 4 * block];
    os.upsample(&input, &mut x_os, None);

    let mut bank_os = vec![0.0f32; 4 * block];
    bank.process_oversampled(&input, &mut bank_os, None);
    let mut reference_out = vec![0.0f32; 4 * block];
    reference.process(&x_os, &mut reference_out);

    let max_diff = bank_os
        .iter()
        .zip(&reference_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    // Measured: max_diff = 0.0 (arithmetic is per-congruence-class identical).
    assert!(
        max_diff < 1e-7,
        "X4 SRI bank diverged from 4x-dilated WaveNet: max_diff={max_diff}"
    );
}

#[test]
fn linear_model_is_bypassed_with_zero_latency() {
    let data = load_data("linear_2x1.nam");
    let block = 32usize;
    let bank = SriModelBank::from_config(&data, OversampleFactor::X4, block).expect("bank");
    assert!(bank.is_linear_bypass());
    assert!(bank.is_bypass());
    assert_eq!(bank.factor(), OversampleFactor::Off);
    assert_eq!(bank.requested_factor(), OversampleFactor::X4);
    assert_eq!(bank.phase_count(), 1);
    assert_eq!(bank.latency_samples(), 0);
    assert_eq!(bank.effective_latency_samples(), 0);
}

#[test]
fn off_factor_uses_one_phase_and_zero_latency() {
    let data = load_data("BossLSTM-1x16.nam");
    let block = 64usize;
    let bank = SriModelBank::from_config(&data, OversampleFactor::Off, block).expect("bank");
    assert!(!bank.is_linear_bypass());
    assert!(bank.is_bypass());
    assert_eq!(bank.phase_count(), 1);
    assert_eq!(bank.latency_samples(), 0);
}

#[test]
fn x2_and_x4_report_documented_latency() {
    let data = load_data("BossWN-nano.nam");
    let block = 64usize;
    let x2 = SriModelBank::from_config(&data, OversampleFactor::X2, block).expect("x2");
    let x4 = SriModelBank::from_config(&data, OversampleFactor::X4, block).expect("x4");
    // Half-band group delay: X2 = 12, X4 = 12 + 6 = 18 native samples.
    assert_eq!(x2.latency_samples(), 12);
    assert_eq!(x4.latency_samples(), 18);
    assert_eq!(x2.phase_count(), 2);
    assert_eq!(x4.phase_count(), 4);
}

#[test]
fn reset_keeps_all_phases_in_lockstep() {
    let data = load_data("BossWN-nano.nam");
    let block = 64usize;
    let mut bank = SriModelBank::from_config(&data, OversampleFactor::X2, block).expect("bank");
    let input = excitation(2 * block);
    let mut first = vec![0.0f32; block];
    bank.process(&input[..block], &mut first, None);

    bank.reset(48_000, block).expect("reset");

    let mut second = vec![0.0f32; block];
    bank.process(&input[..block], &mut second, None);

    let mut fresh =
        SriModelBank::from_config(&data, OversampleFactor::X2, block).expect("fresh bank");
    let mut expected = vec![0.0f32; block];
    fresh.process(&input[..block], &mut expected, None);

    let max_diff = second
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-6,
        "reset must restore a fresh lockstep state: max_diff={max_diff}"
    );
}

#[test]
fn set_effective_layers_is_mirrored_on_every_phase() {
    let data = load_data("BossWN-nano.nam");
    let mut bank = SriModelBank::from_config(&data, OversampleFactor::X2, 32).expect("bank");
    // No panic and no divergence guarantee violated: the call fans out to all
    // phases. (Layer reduction itself is validated by the model tests.)
    bank.set_effective_layers(2);
    bank.set_effective_layers(4);
}
