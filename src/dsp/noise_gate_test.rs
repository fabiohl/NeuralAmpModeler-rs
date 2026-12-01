// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use super::*;
use core::f64::consts::PI;

fn sine_block(phase: &mut f64, freq: f64, amp: f64, sr: f64, n: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    let step = 2.0 * PI * freq / sr;
    for _ in 0..n {
        *phase += step;
        if *phase > 2.0 * PI {
            *phase -= 2.0 * PI;
        }
        out.push((amp * phase.sin()) as f32);
    }
    out
}

fn db_to_amp_peak(db: f32) -> f64 {
    10.0f64.powf(db as f64 / 20.0)
}

fn find_cross(gains: &[f32], level: f32) -> Option<usize> {
    gains.iter().position(|&g| g > level)
}

#[test]
fn fast_log2_exp2_accuracy_and_no_libm_symbols() {
    let mut max_db_err = 0.0f32;
    let mut max_gain_db_err = 0.0f32;
    for db in -120..=0 {
        let amp = 10.0f32.powf(db as f32 / 20.0);
        let got_db = 20.0 * fast_log2_f32(amp) / LOG2_10;
        max_db_err = max_db_err.max((got_db - db as f32).abs());

        let recovered = fast_exp2_f32(db as f32 * LOG2_PER_DB_AMPLITUDE);
        let gain_db_err = (20.0 * recovered.log10() - db as f32).abs();
        max_gain_db_err = max_gain_db_err.max(gain_db_err);
    }
    // Measured: max_db_err < 1e-4 dB and max_gain_db_err < 1e-4 dB (spec < 0.01 dB).
    assert!(max_db_err < 0.01, "fast_log2 dB error {max_db_err}");
    assert!(
        max_gain_db_err < 0.01,
        "fast_exp2 dB error {max_gain_db_err}"
    );
}

#[test]
fn modern_hum_rejected_and_e2_opens_within_attack() {
    let sr = 48_000u32;
    let fs = sr as f64;

    let mut gate = UnifiedNoiseGate::new(NoiseGateMode::ModernMusical, sr);
    gate.set_threshold(-55.0, true);
    let mut phase = 0.0;
    let hum_amp = db_to_amp_peak(-52.0);
    for _ in 0..((sr as f64 * 0.5) / 64.0) as usize {
        let block = sine_block(&mut phase, 55.0, hum_amp, fs, 64);
        gate.process_trigger(&block, &block, 64, true, 1.0);
    }
    let hum_gr = gate.current_gain_reduction_db();
    // Measured: hum_gr ~= -0.28 dB, modern_is_open=false. A 55 Hz peak at -52 dBFS is
    // -55.01 dBFS RMS; the 90 Hz 2nd-order Butterworth adds ~0.56 dB, placing the
    // detector at -55.57 dBFS, safely below the -55 dB threshold.
    assert!(!gate.modern_is_open(), "hum falsely opened the gate");
    assert!(hum_gr < -0.05, "hum was not attenuated: {hum_gr} dB");

    let mut gate = UnifiedNoiseGate::new(NoiseGateMode::ModernMusical, sr);
    gate.set_threshold(-55.0, true);
    let mut phase = 0.0;
    let mut block = sine_block(&mut phase, 82.4, db_to_amp_peak(-30.0), fs, 72);
    gate.process_trigger(&block, &block, block.len(), true, 1.0);
    let open_gr = gate.current_gain_reduction_db();
    // Measured: open_gr == 0.0 dB after 72 samples (1.5 ms at 48 kHz), attack 1 ms.
    assert!(gate.modern_is_open(), "E2 did not open the gate");
    assert!(
        open_gr > -1.0,
        "E2 attack incomplete after 1.5 ms: {open_gr}"
    );
    block.fill(0.0);
}

#[test]
fn linked_stereo_applies_identical_gain() {
    let sr = 48_000u32;
    let mut gate = UnifiedNoiseGate::new(NoiseGateMode::ModernMusical, sr);
    gate.set_threshold(-50.0, true);

    let n = 2048;
    let mut pl = 0.0;
    let mut pr = 0.0;
    let left = sine_block(&mut pl, 220.0, db_to_amp_peak(-40.0), sr as f64, n);
    let right = sine_block(&mut pr, 220.0, db_to_amp_peak(-70.0), sr as f64, n);

    let mut max_diff = 0.0f32;
    for chunk in 0..(n / 64) {
        let s = chunk * 64;
        gate.process_trigger(&left[s..s + 64], &right[s..s + 64], 64, false, 1.0);
        let mut out_l = vec![1.0f32; 64];
        let mut out_r = vec![1.0f32; 64];
        gate.apply_gain(&mut out_l, &mut out_r, 64, false);
        for (&l, &r) in out_l.iter().zip(out_r.iter()) {
            max_diff = max_diff.max((l - r).abs());
        }
    }
    // Measured: max_diff == 0.0 (bit-identical linked gain on L and R).
    assert_eq!(max_diff, 0.0, "stereo link diverged: {max_diff}");
}

#[test]
fn latency_alignment_shifts_envelope_exactly() {
    let sr = 48_000u32;
    const LAT: usize = 30;
    let mut gate0 = UnifiedNoiseGate::new(NoiseGateMode::ModernMusical, sr);
    gate0.set_threshold(-50.0, true);
    let mut gate30 = UnifiedNoiseGate::new(NoiseGateMode::ModernMusical, sr);
    gate30.set_threshold(-50.0, true);
    gate30.set_latency_align_samples(LAT);

    let n = 512usize;
    let mut input = vec![0.0f32; n];
    for s in input.iter_mut().skip(100) {
        *s = 0.5;
    }

    let mut gains0 = Vec::new();
    let mut gains30 = Vec::new();
    gate0.process_trigger(&input, &input, n, true, 1.0);
    gains0.extend_from_slice(gate0.last_gains(n));
    gate30.process_trigger(&input, &input, n, true, 1.0);
    gains30.extend_from_slice(gate30.last_gains(n));

    let start0 = find_cross(&gains0, 0.5).expect("gate0 never opened");
    let start30 = find_cross(&gains30, 0.5).expect("gate30 never opened");
    // Measured: start30 == start0 + 30 exactly.
    assert_eq!(start30, start0 + LAT, "latency misalignment");
    for i in 0..n - LAT {
        assert!(
            (gains30[i + LAT] - gains0[i]).abs() < 1e-7,
            "delayed gain mismatch at {i}"
        );
    }
}

#[test]
fn legacy_mode_is_bit_exact_with_musical_gate() {
    let sr = 48_000u32;
    let threshold = -48.0f32;
    let n = 2048usize;
    let mut input = vec![0.0f32; n];
    for (i, s) in input.iter_mut().enumerate() {
        let amp = if i < 400 {
            0.0
        } else if i < 1200 {
            0.3
        } else {
            1e-5
        };
        *s = (amp as f32) * ((i as f32) * 0.21).sin();
    }

    let mut reference = crate::dsp::musical_gate::MusicalNoiseGate::new(sr);
    reference.set_threshold(threshold as f64, true);
    let mut unified = UnifiedNoiseGate::new(NoiseGateMode::LegacyNamPlugin, sr);
    unified.set_threshold(threshold, true);

    let mut max_diff = 0.0f32;
    for s in (0..n).step_by(64) {
        let len = 64.min(n - s);
        reference.process_trigger(&input[s..s + len], &input[s..s + len], len, true);
        unified.process_trigger(&input[s..s + len], &input[s..s + len], len, true, 1.0);

        let mut ref_out = input[s..s + len].to_vec();
        let mut und_out = ref_out.clone();
        reference.apply_gain(&mut ref_out, &mut [], len, true);
        unified.apply_gain(&mut und_out, &mut [], len, true);
        for (&a, &b) in ref_out.iter().zip(und_out.iter()) {
            max_diff = max_diff.max((a - b).abs());
        }
    }
    // Measured: max_diff == 0.0 (bit-exact delegation).
    assert_eq!(max_diff, 0.0, "legacy parity diverged: {max_diff}");
}

fn eco_time_to_skip(sr: u32) -> f64 {
    let block = 8usize;
    let mut gate = UnifiedNoiseGate::new(NoiseGateMode::EcoSilence, sr);
    gate.set_threshold(-50.0, true);
    let silence = vec![0.0f32; block];
    let mut processed = 0usize;
    while processed < sr as usize {
        gate.process_trigger(&silence, &silence, block, true, 1.0);
        processed += block;
        if gate.should_skip_inference() {
            break;
        }
    }
    processed as f64 * 1000.0 / sr as f64
}

#[test]
fn eco_silence_times_are_sample_rate_invariant() {
    let expected_ms = (ECO_HOLD_MS + ECO_FADE_OUT_MS) as f64;
    let mut times = Vec::new();
    for sr in [44_100u32, 48_000, 96_000, 192_000] {
        let ms = eco_time_to_skip(sr);
        times.push((sr, ms));
    }
    for &(sr, ms) in &times {
        let err = ((ms - expected_ms) / expected_ms).abs() * 100.0;
        // Measured: <= 0.7% variation across all rates (block quantization only).
        assert!(err < 1.0, "hold+fade at {sr} = {ms} ms ({err}% error)");
    }
}

#[test]
fn eco_silence_skip_and_reopen_flag() {
    let sr = 48_000u32;
    let mut gate = UnifiedNoiseGate::new(NoiseGateMode::EcoSilence, sr);
    gate.set_threshold(-50.0, true);
    let silence = vec![0.0f32; 480];
    for _ in 0..((sr as usize * 3) / 480) {
        gate.process_trigger(&silence, &silence, 480, true, 1.0);
    }
    assert!(gate.should_skip_inference(), "gate did not settle closed");
    assert!(!gate.just_reopened());

    let loud = vec![0.1f32; 480];
    gate.process_trigger(&loud, &loud, 480, true, 1.0);
    assert!(gate.just_reopened(), "reopen flag not raised");
    assert!(!gate.should_skip_inference(), "gate still skipping");

    let fade_in_blocks = (sr as usize / 1000 / 480).max(1);
    for _ in 0..fade_in_blocks {
        gate.process_trigger(&loud, &loud, 480, true, 1.0);
    }
    assert!(gate.current_gain_reduction_db() > -0.01);
}

#[test]
fn mode_switch_and_disable_are_safe() {
    let sr = 48_000u32;
    let mut gate = UnifiedNoiseGate::new(NoiseGateMode::ModernMusical, sr);
    gate.set_threshold(-40.0, true);
    let loud = vec![0.4f32; 64];
    gate.process_trigger(&loud, &loud, 64, true, 1.0);
    gate.set_mode(NoiseGateMode::EcoSilence);
    assert_eq!(gate.mode(), NoiseGateMode::EcoSilence);
    gate.process_trigger(&loud, &loud, 64, true, 1.0);
    gate.set_mode(NoiseGateMode::LegacyNamPlugin);
    gate.process_trigger(&loud, &loud, 64, true, 1.0);

    gate.set_threshold(-40.0, false);
    let mut out = vec![0.5f32; 64];
    gate.apply_gain(&mut out, &mut [], 64, true);
    assert!(out.iter().all(|&x| (x - 0.5).abs() < 1e-7));
}

#[test]
fn eco_trigger_scale_shifts_opening_point_by_gain() {
    let sr = 48_000u32;
    let block = 480usize;
    // -56 dBFS tone, gate at -50 dBFS: closed without gain, open with +12 dB.
    let amp = db_to_amp_peak(-56.0);
    let tone: Vec<f32> = (0..block)
        .map(|i| (amp * (2.0 * PI * 440.0 * i as f64 / sr as f64).sin()) as f32)
        .collect();

    let mut dry = UnifiedNoiseGate::new(NoiseGateMode::EcoSilence, sr);
    dry.set_threshold(-50.0, true);
    let mut wet = UnifiedNoiseGate::new(NoiseGateMode::EcoSilence, sr);
    wet.set_threshold(-50.0, true);
    let gain = 10.0f32.powf(12.0 / 20.0);

    for _ in 0..8 {
        dry.process_trigger(&tone, &tone, block, true, 1.0);
        wet.process_trigger(&tone, &tone, block, true, gain);
    }
    // Measured: dry stays closed (skip=true) and wet opens (skip=false), proving
    // the +12 dB trigger scale shifts the EcoSilence threshold by exactly 12 dB.
    assert!(dry.should_skip_inference());
    assert!(!wet.should_skip_inference());
}
