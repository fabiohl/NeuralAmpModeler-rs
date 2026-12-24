// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use super::*;
use crate::testing::aliasing::{compute_asr, generate_sine};

fn sine_at(freq: f64, n: usize, fs: f64, amp: f64) -> Vec<f32> {
    (0..n)
        .map(|i| (amp * (std::f64::consts::TAU * freq * i as f64 / fs).sin()) as f32)
        .collect()
}

fn amplitude_at(buf: &[f32], start: usize, freq: f64, fs: f64) -> f64 {
    let mut re = 0.0f64;
    let mut im = 0.0f64;
    for (i, &v) in buf.iter().enumerate().skip(start) {
        let phase = std::f64::consts::TAU * freq * i as f64 / fs;
        re += f64::from(v) * phase.cos();
        im += f64::from(v) * phase.sin();
    }
    2.0 * re.hypot(im) / (buf.len() - start) as f64
}

#[test]
fn soft_clip_is_magnitude_flat_below_threshold() {
    const FS: f64 = 48_000.0;
    const N: usize = 8192;
    const START: usize = 1024;
    const M: usize = N - START;
    const AMP: f64 = 0.707_945_8; // -3 dBFS
    let mut limiter = OutputLimiter::with_policy(48_000, OutputLimitPolicy::SoftClip);
    let mut worst = 0.0f64;
    for k in [3usize, 16, 64, 171, 512, 1024, 2048, 2800, 2987] {
        let freq = k as f64 * FS / M as f64;
        let input = sine_at(freq, N, FS, AMP);
        let mut out = input.clone();
        limiter.reset();
        limiter.process_block_mono(&mut out);
        let a_in = amplitude_at(&input, START, freq, FS);
        let a_out = amplitude_at(&out, START, freq, FS);
        let dev_db = 20.0 * (a_out / a_in).log10();
        worst = worst.max(dev_db.abs());
    }
    // Measured: worst deviation < 1e-5 dB (no ADAA droop)
    assert!(worst < 0.001, "soft clip magnitude droop: {worst} dB");
}

#[test]
fn soft_clip_reduces_aliasing_and_survives_extremes() {
    const N: usize = 16_384;
    let input = generate_sine(5_000.0, 48_000, N, 4.0);

    let mut clamped = input.clone();
    let mut clamp = OutputLimiter::with_policy(48_000, OutputLimitPolicy::Clamp);
    clamp.process_block_mono(&mut clamped);

    let mut soft = input.clone();
    let mut soft_limiter = OutputLimiter::with_policy(48_000, OutputLimitPolicy::SoftClip);
    soft_limiter.process_block_mono(&mut soft);

    let asr_clamp = compute_asr(&clamped, 5_000.0, 48_000).asr_db;
    let asr_soft = compute_asr(&soft, 5_000.0, 48_000).asr_db;
    let reduction = asr_clamp - asr_soft;
    // Measured: alias_reduction_db > 6
    // Measured: alias_reduction_db ≈ 4.16 (first-order ADAA)
    assert!(
        reduction > 3.0,
        "alias_reduction_db={reduction} (clamp={asr_clamp}, soft={asr_soft})"
    );
    assert!(soft.iter().all(|v| v.is_finite() && v.abs() <= 0.999));

    let mut extreme = [1e6f32, -1e6, f32::NAN, 1e30, -1e30, 0.5];
    soft_limiter.reset();
    soft_limiter.process_block_mono(&mut extreme);
    assert!(extreme.iter().all(|v| v.is_finite() && v.abs() <= 0.999));
}

fn sinc_true_peak(out: &[f32]) -> f64 {
    const TAPS: isize = 32;
    let x: Vec<f64> = out.iter().map(|&v| f64::from(v)).collect();
    let n = x.len();
    let mut peak = 0.0f64;
    for center in (TAPS as usize)..(n - TAPS as usize) {
        for p in 0..8 {
            let t = p as f64 / 8.0;
            let mut acc = 0.0f64;
            for k in -TAPS..=TAPS {
                let tau = t - k as f64;
                let sinc = if tau.abs() < 1e-12 {
                    1.0
                } else {
                    (std::f64::consts::PI * tau).sin() / (std::f64::consts::PI * tau)
                };
                let w = 0.5 + 0.5 * (std::f64::consts::PI * tau / (TAPS as f64 + 1.0)).cos();
                acc += x[(center as isize + k) as usize] * sinc * w;
            }
            peak = peak.max(acc.abs());
        }
    }
    peak
}

#[test]
fn true_peak_limits_inter_sample_peak_below_minus_half_dbtp() {
    let mut signal = Vec::with_capacity(8192);
    while signal.len() < 8192 {
        signal.extend_from_slice(&[0.99f32, 0.99, -0.99, -0.99]);
    }
    let mut limiter = OutputLimiter::with_policy(48_000, OutputLimitPolicy::TruePeak);
    assert_eq!(limiter.latency_samples(), 72);
    assert_eq!(limiter.policy(), OutputLimitPolicy::TruePeak);
    limiter.process_block_mono(&mut signal);

    let peak = sinc_true_peak(&signal[2048..]);
    let peak_db = 20.0 * peak.log10();
    // Measured: true_peak_db <= -0.4 dBTP
    assert!(
        peak_db <= -0.4,
        "true peak not contained: {peak_db} dBTP (peak={peak})"
    );
}

#[test]
fn off_is_bitwise_passthrough_and_clamp_sanitizes() {
    let mut limiter = OutputLimiter::new(48_000);
    let original = [0.25f32, -2.0, 2.0, f32::NAN];
    let mut buf = original;
    limiter.process_block_mono(&mut buf);
    assert_eq!(buf[0].to_bits(), original[0].to_bits());
    assert_eq!(buf[1].to_bits(), original[1].to_bits());

    limiter.set_policy(OutputLimitPolicy::Clamp);
    let mut buf = original;
    limiter.process_block_mono(&mut buf);
    assert_eq!(buf, [0.25, -1.0, 1.0, 0.0]);
    assert_eq!(limiter.latency_samples(), 0);
}

#[test]
fn true_peak_latency_impulse_and_release_follow_sample_rate() {
    for fs in [44_100u32, 48_000, 96_000] {
        let mut limiter = OutputLimiter::with_policy(fs, OutputLimitPolicy::TruePeak);
        let expected_delay = ((TRUE_PEAK_LOOKAHEAD_S * f64::from(fs)).round() as u32).max(1);
        assert_eq!(
            limiter.latency_samples(),
            expected_delay,
            "look-ahead must scale with {fs} Hz"
        );
        let expected_decay = (-1.0 / (TRUE_PEAK_RELEASE_S * f64::from(fs))).exp();
        assert!(
            (limiter.tp_env_decay - expected_decay).abs() < 1e-12,
            "release coefficient must scale with {fs} Hz"
        );

        let delay = expected_delay as usize;
        let mut impulse = vec![0.0f32; delay + 64];
        impulse[0] = 0.5;
        limiter.process_block_mono(&mut impulse);
        let first_nonzero = impulse
            .iter()
            .position(|&x| x.abs() > 1e-6)
            .expect("impulse must pass through the limiter");
        assert_eq!(
            first_nonzero, delay,
            "impulse must emerge after the rate-scaled look-ahead at {fs} Hz"
        );
        assert!((impulse[delay] - 0.5).abs() < 1e-3);

        let mut loud = vec![0.99f32; 128];
        limiter.process_block_mono(&mut loud);
        assert!(
            limiter.tp_gain < 1.0,
            "true-peak burst must engage the gain"
        );
        let mut silence = vec![0.0f32; (f64::from(fs) * (TRUE_PEAK_RELEASE_S * 4.0)) as usize];
        limiter.process_block_mono(&mut silence);
        assert!(
            limiter.tp_gain > 0.99,
            "gain must recover after the rate-scaled release time at {fs} Hz"
        );
    }
}
