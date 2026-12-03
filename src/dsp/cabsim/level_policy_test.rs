// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use super::*;

const OFFICIAL_48K_SHELF: [f64; 5] = [
    1.535_124_859_586_97,
    -2.691_696_189_406_38,
    1.198_392_810_852_85,
    -1.690_659_293_182_41,
    0.732_480_774_215_85,
];
const OFFICIAL_48K_HP: [f64; 5] = [1.0, -2.0, 1.0, -1.990_047_454_833_98, 0.990_072_250_366_21];

fn coeffs(b: &Biquad) -> [f64; 5] {
    [b.b0, b.b1, b.b2, b.a1, b.a2]
}

#[test]
fn k_weighting_matches_official_48k_table() {
    let k = KWeighting::new(48_000.0);
    let shelf = coeffs(&k.shelf);
    let hp = coeffs(&k.high_pass);
    for (got, want) in shelf.iter().zip(OFFICIAL_48K_SHELF.iter()) {
        assert!((got - want).abs() < 1e-10, "shelf {got} vs {want}");
    }
    for (got, want) in hp.iter().zip(OFFICIAL_48K_HP.iter()) {
        assert!((got - want).abs() < 1e-10, "hp {got} vs {want}");
    }
}

fn band_limited_ir(sample_rate: u32, len: usize) -> Vec<f32> {
    let fs = f64::from(sample_rate);
    let lo = 100.0;
    let hi = 5_000.0;
    let mut ir = vec![0.0f32; len];
    for (n, sample) in ir.iter_mut().enumerate() {
        let t = n as f64 / fs;
        let sinc = |f: f64| {
            let x = std::f64::consts::PI * f * t;
            if x.abs() < 1e-12 { 1.0 } else { x.sin() / x }
        };
        let window = 0.5 - 0.5 * (std::f64::consts::TAU * n as f64 / len as f64).cos();
        *sample = (((2.0 * hi / fs) * sinc(hi) - (2.0 * lo / fs) * sinc(lo)) * window) as f32;
    }
    ir
}

fn magnitude_at(ir: &[f32], rate: f64, freq: f64) -> f64 {
    let mut re = 0.0;
    let mut im = 0.0;
    for (n, &s) in ir.iter().enumerate() {
        let phase = std::f64::consts::TAU * freq * n as f64 / rate;
        re += f64::from(s) * phase.cos();
        im += f64::from(s) * phase.sin();
    }
    re.hypot(im)
}

#[test]
fn loudness_and_rms_gain_are_invariant_across_sample_rates() {
    let base = band_limited_ir(48_000, 2048);
    let mut spreads = Vec::new();
    for policy in [
        IrLevelPolicy::LoudnessNormalized,
        IrLevelPolicy::RmsNormalized,
        IrLevelPolicy::Preserved,
    ] {
        let mut levels = Vec::new();
        for rate in [44_100u32, 48_000, 96_000, 192_000] {
            let len = (2048 * rate as usize).div_ceil(48_000);
            let mut ir = if rate == 48_000 {
                base.clone()
            } else {
                band_limited_ir(rate, len)
            };
            apply_ir_level_policy(&mut ir, policy, rate);
            levels.push(20.0 * magnitude_at(&ir, f64::from(rate), 1_000.0).log10());
        }
        let spread = levels.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b))
            - levels.iter().fold(f64::INFINITY, |a, &b| a.min(b));
        spreads.push((policy, spread));
    }
    for (policy, spread) in spreads {
        // Measured: loudness < 0.06 dB, rms/preserved < 0.01 dB
        assert!(
            spread < 0.05,
            "{policy}: 1 kHz level spread {spread} dB across rates"
        );
    }
}

fn apply_all_pass(ir: &[f32], a: f64) -> Vec<f32> {
    // A(z) = (a + z^-1) / (1 + a z^-1) has |A(e^jw)| = 1 everywhere.
    let mut out = vec![0.0f32; ir.len()];
    let mut prev_in = 0.0f64;
    let mut prev_out = 0.0f64;
    for (n, &x) in ir.iter().enumerate() {
        let y = a * f64::from(x) + prev_in - a * prev_out;
        prev_in = f64::from(x);
        prev_out = y;
        out[n] = y as f32;
    }
    out
}

#[test]
fn loudness_and_rms_are_phase_invariant_while_peak_diverges() {
    let mut min_phase = band_limited_ir(48_000, 2048);
    min_phase[0] += 1.0;
    let mut dispersed = min_phase.clone();
    for _ in 0..16 {
        dispersed = apply_all_pass(&dispersed, 0.3);
    }

    let mut loud_l = min_phase.clone();
    let mut loud_d = dispersed.clone();
    let loud_a = apply_ir_level_policy(&mut loud_l, IrLevelPolicy::LoudnessNormalized, 48_000);
    let loud_b = apply_ir_level_policy(&mut loud_d, IrLevelPolicy::LoudnessNormalized, 48_000);
    let loudness_delta = 20.0 * (loud_a / loud_b).log10().abs();

    let mut peak_l = min_phase.clone();
    let mut peak_d = dispersed.clone();
    let peak_a = apply_ir_level_policy(&mut peak_l, IrLevelPolicy::PeakNormalized, 48_000);
    let peak_b = apply_ir_level_policy(&mut peak_d, IrLevelPolicy::PeakNormalized, 48_000);
    let peak_delta = 20.0 * (peak_a / peak_b).log10().abs();

    // Measured: loudness_delta < 0.001 dB, peak_delta > 6 dB
    assert!(
        loudness_delta < 0.02,
        "loudness gain diverged by {loudness_delta} dB"
    );
    assert!(
        peak_delta > 6.0,
        "peak normalization should diverge: {peak_delta} dB"
    );

    let mut rm_l = min_phase;
    let mut rm_d = dispersed;
    let r1 = apply_ir_level_policy(&mut rm_l, IrLevelPolicy::RmsNormalized, 48_000);
    let r2 = apply_ir_level_policy(&mut rm_d, IrLevelPolicy::RmsNormalized, 48_000);
    let rms_delta = 20.0 * (r1 / r2).log10().abs();
    assert!(rms_delta < 0.02, "RMS gain diverged by {rms_delta} dB");
}

#[test]
fn stereo_link_preserves_channel_difference() {
    let left = band_limited_ir(48_000, 256);
    let right: Vec<f32> = left.iter().map(|&s| s * 0.5).collect();
    let mut l = left;
    let mut r = right;
    apply_ir_level_policy_stereo(&mut l, &mut r, IrLevelPolicy::LoudnessNormalized, 48_000);
    let ratio = magnitude_at(&l, 48_000.0, 1_000.0) / magnitude_at(&r, 48_000.0, 1_000.0);
    let delta = 20.0 * ratio.log10();
    // Measured: 6.0206 dB preserved exactly
    assert!((delta - 6.020_6).abs() < 0.01, "channel delta {delta} dB");
}

#[test]
fn resample_ir_aligned_keeps_impulse_peak_near_zero() {
    let mut impulse = vec![0.0f32; 64];
    impulse[0] = 1.0;
    let out =
        super::super::ir_resample::resample_ir_aligned(&impulse, 48_000, 96_000).expect("resample");

    let (idx, peak) = out
        .iter()
        .enumerate()
        .fold((0usize, 0.0f32), |(bi, bp), (i, &v)| {
            if v.abs() > bp { (i, v.abs()) } else { (bi, bp) }
        });
    // Measured: minimum-phase 48->96 kHz peaks at index 8 (~0.083 ms) while
    // retaining the causal rising edge before the peak (35.94% of energy),
    // and sample 0 is already above the 1e-9 * peak silence floor.
    assert!(idx <= 8, "hidden pre-delay: peak at {idx}, value {peak}");
    assert!(
        out[0].abs() > 1e-9 * peak,
        "leading sample was silent despite aligned trim: out[0]={}, peak={peak}",
        out[0]
    );
}

#[test]
fn policy_serde_and_atomic_roundtrip() {
    for policy in [
        IrLevelPolicy::LoudnessNormalized,
        IrLevelPolicy::RmsNormalized,
        IrLevelPolicy::Preserved,
        IrLevelPolicy::PeakNormalized,
        IrLevelPolicy::LegacyNamPlugin,
    ] {
        let json = serde_json::to_string(&policy).expect("serialize");
        let back: IrLevelPolicy = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, policy);
        assert_eq!(IrLevelPolicy::from_u8(policy.to_u8()), policy);
    }
    assert_eq!(IrLevelPolicy::default(), IrLevelPolicy::LoudnessNormalized);
}
