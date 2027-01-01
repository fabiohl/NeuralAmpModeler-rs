// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use super::super::level_policy::IrLevelPolicy;
use super::super::loader::CabSimLoadedIr;
use super::*;

fn energy(samples: &[f32]) -> f64 {
    samples
        .iter()
        .map(|&s| {
            let v = f64::from(s);
            v * v
        })
        .sum()
}

fn peak_index_and_abs(samples: &[f32]) -> (usize, f64) {
    samples
        .iter()
        .enumerate()
        .fold((0usize, 0.0f64), |(bi, bp), (i, &v)| {
            let a = f64::from(v).abs();
            if a > bp { (i, a) } else { (bi, bp) }
        })
}

fn energy_centroid(samples: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (i, &s) in samples.iter().enumerate() {
        let e = f64::from(s) * f64::from(s);
        num += i as f64 * e;
        den += e;
    }
    if den > 1e-30 { num / den } else { 0.0 }
}

fn encode_mono_f32_wav(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_bytes = (samples.len() * 4) as u32;
    let riff_size = 36u32 + data_bytes;
    let byte_rate = sample_rate * 4;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&4u16.to_le_bytes()); // block align
    wav.extend_from_slice(&32u16.to_le_bytes()); // bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        wav.extend_from_slice(&s.to_le_bytes());
    }
    wav
}

#[test]
fn resample_ir_aligned_preserves_impulse_energy_and_peak_48_to_96_and_96_to_48() {
    for &(in_rate, out_rate) in &[(48_000u32, 96_000u32), (96_000u32, 48_000u32)] {
        let mut impulse = vec![0.0f32; TAPS_PER_PHASE];
        impulse[0] = 1.0;

        let (raw, input_gd) = resample_impl(&impulse, in_rate, out_rate).expect("raw resample");
        let aligned = resample_ir_aligned(&impulse, in_rate, out_rate).expect("aligned resample");

        let scale = f64::from(in_rate) / f64::from(out_rate);
        let raw_energy = energy(&raw);
        let aligned_unscaled_energy = energy(&aligned) / (scale * scale);
        let retained_ratio = aligned_unscaled_energy / raw_energy;

        // D1 trims only leading samples with |x| <= 1e-9 * max_abs, so virtually
        // all raw energy is retained (measured: > 0.999999 for both rate pairs).
        assert!(
            retained_ratio >= 0.999_9,
            "{in_rate}->{out_rate}: retained energy ratio {retained_ratio:.6} too low \
             (raw_len={}, aligned_len={}, raw_peak={:?}, aligned_peak={:?})",
            raw.len(),
            aligned.len(),
            peak_index_and_abs(&raw),
            peak_index_and_abs(&aligned),
        );

        let (raw_peak_idx, raw_peak_abs) = peak_index_and_abs(&raw);
        let (aligned_peak_idx, aligned_peak_abs) = peak_index_and_abs(&aligned);
        let expected_aligned_peak = raw_peak_abs * scale;
        assert!(
            (aligned_peak_abs - expected_aligned_peak).abs() <= 1e-5 * expected_aligned_peak,
            "{in_rate}->{out_rate}: peak truncated or rescaled unexpectedly \
             (raw idx={raw_peak_idx} val={raw_peak_abs}, aligned idx={aligned_peak_idx} val={aligned_peak_abs}, expected={expected_aligned_peak})"
        );
        assert!(
            aligned_peak_idx <= raw_peak_idx,
            "{in_rate}->{out_rate}: aligned peak moved later ({aligned_peak_idx} > {raw_peak_idx})"
        );

        // group_delay is expressed in input-rate samples; converting by
        // output_rate / input_rate aligns with the raw output energy centroid.
        let expected_out_centroid = input_gd * (f64::from(out_rate) / f64::from(in_rate));
        let raw_centroid = energy_centroid(&raw);
        let centroid_diff = (raw_centroid - expected_out_centroid).abs();
        // Measured: ~0.0378 output samples in 96->48 and ~0.0000 in 48->96.
        assert!(
            centroid_diff < 0.1,
            "{in_rate}->{out_rate}: converted centroid {expected_out_centroid:.6} vs raw centroid {raw_centroid:.6} (diff={centroid_diff:.6})"
        );
        assert!(
            raw_peak_idx as f64 <= expected_out_centroid + 0.5,
            "{in_rate}->{out_rate}: peak idx {raw_peak_idx} inconsistent with output centroid {expected_out_centroid:.6}"
        );
    }
}

#[test]
fn resample_ir_aligned_preserves_physical_dc_gain() {
    for &(in_rate, out_rate) in &[(48_000u32, 96_000u32), (96_000u32, 48_000u32)] {
        let mut impulse = vec![0.0f32; 128];
        impulse[0] = 1.0;

        let (raw, _) = resample_impl(&impulse, in_rate, out_rate).expect("raw resample");
        let aligned = resample_ir_aligned(&impulse, in_rate, out_rate).expect("aligned resample");
        let scale = f64::from(in_rate) / f64::from(out_rate);

        let raw_sum: f64 = raw.iter().map(|&s| f64::from(s)).sum();
        let aligned_sum: f64 = aligned.iter().map(|&s| f64::from(s)).sum();
        let expected_sum = raw_sum * scale;
        assert!(
            (aligned_sum - expected_sum).abs() <= 1e-4,
            "{in_rate}->{out_rate}: physical integral changed (aligned_sum={aligned_sum}, expected={expected_sum})"
        );
        // Measured: continuous-time integral ≈ 1.0 after input_rate/output_rate scaling.
        assert!(
            (aligned_sum - 1.0).abs() < 0.02,
            "{in_rate}->{out_rate}: DC integral drifted from 1.0: {aligned_sum}"
        );
    }
}

#[test]
fn resample_ir_aligned_caps_null_trim_at_probe_peak_for_predelay() {
    for &(in_rate, out_rate) in &[(48_000u32, 96_000u32), (96_000u32, 48_000u32)] {
        let delay_in = 32usize;
        let mut delayed = vec![0.0f32; 128];
        delayed[delay_in] = 1.0;

        let (raw, _) = resample_impl(&delayed, in_rate, out_rate).expect("raw resample");
        let aligned = resample_ir_aligned(&delayed, in_rate, out_rate).expect("aligned resample");
        let probe_peak = impulse_peak_delay(in_rate, out_rate).expect("probe peak");
        let trimmed = raw.len().saturating_sub(aligned.len());

        assert!(
            trimmed <= probe_peak,
            "{in_rate}->{out_rate}: trimmed {trimmed} samples exceeded probe_peak {probe_peak}"
        );

        let scale = f64::from(in_rate) / f64::from(out_rate);
        let retained_ratio = (energy(&aligned) / (scale * scale)) / energy(&raw);
        assert!(
            retained_ratio >= 0.999_9,
            "{in_rate}->{out_rate}: pre-delayed IR lost energy ({retained_ratio:.6})"
        );

        let (aligned_peak_idx, _) = peak_index_and_abs(&aligned);
        let expected_delay_out = delay_in * out_rate as usize / in_rate as usize;
        assert!(
            aligned_peak_idx >= expected_delay_out,
            "{in_rate}->{out_rate}: intentional pre-delay was stripped (peak at {aligned_peak_idx}, expected >= {expected_delay_out})"
        );
    }
}

#[test]
fn resample_ir_aligned_handles_bypass_and_silence() {
    let mut impulse = vec![0.0f32; 32];
    impulse[0] = 1.0;
    let bypass = resample_ir_aligned(&impulse, 48_000, 48_000).expect("bypass");
    assert!(!bypass.is_empty());
    assert!((f64::from(bypass[0]) - 1.0).abs() < 1e-6);

    let silence = vec![0.0f32; 64];
    let silent_out = resample_ir_aligned(&silence, 96_000, 48_000).expect("silence");
    assert_eq!(silent_out.len(), 64);
    assert!(silent_out.iter().all(|&s| s == 0.0));
}

#[test]
fn cab_sim_loaded_ir_preserves_aligned_impulse_energy_and_peak() {
    for &(in_rate, out_rate) in &[(48_000u32, 96_000u32), (96_000u32, 48_000u32)] {
        let mut impulse = vec![0.0f32; TAPS_PER_PHASE];
        impulse[0] = 1.0;
        let wav = encode_mono_f32_wav(&impulse, in_rate);

        let loaded = CabSimLoadedIr::load_from_memory(&wav, out_rate, IrLevelPolicy::Preserved)
            .expect("load_from_memory");
        let (raw, _) = resample_impl(&impulse, in_rate, out_rate).expect("raw resample");
        let scale = f64::from(in_rate) / f64::from(out_rate);

        let retained_ratio = (energy(&loaded.samples_l) / (scale * scale)) / energy(&raw);
        // Measured: > 0.999999 retained through CabSimLoadedIr.
        assert!(
            retained_ratio >= 0.999_9,
            "{in_rate}->{out_rate}: CabSimLoadedIr retained only {retained_ratio:.6} of raw energy"
        );

        let (_, raw_peak) = peak_index_and_abs(&raw);
        let (_, loaded_peak) = peak_index_and_abs(&loaded.samples_l);
        assert!(
            (loaded_peak - raw_peak * scale).abs() <= 1e-5 * raw_peak * scale,
            "{in_rate}->{out_rate}: CabSimLoadedIr peak mismatch ({loaded_peak} vs {})",
            raw_peak * scale
        );
    }
}

#[test]
fn output_frame_capacity_bounds_worst_case_parser_ir() {
    use super::super::ir_parse::MAX_IR_LENGTH;
    let upsampled = output_frame_capacity(MAX_IR_LENGTH, 4_000, 384_000).expect("4k to 384k");
    assert_eq!(upsampled, 18_432_000 + 256);
    let downsampled = output_frame_capacity(MAX_IR_LENGTH, 384_000, 4_000).expect("384k to 4k");
    assert_eq!(downsampled, 2_000 + 256);
    assert_eq!(output_frame_capacity(1, 48_000, 48_000).expect("unit"), 257);
}

#[test]
fn output_frame_capacity_rejects_zero_rates_and_overflow_without_allocating() {
    assert!(output_frame_capacity(8, 0, 48_000).is_err());
    assert!(output_frame_capacity(8, 48_000, 0).is_err());
    assert!(output_frame_capacity(usize::MAX, 4_000, 384_000).is_err());
    assert!(validate_channel_output_capacity(&[8, usize::MAX], 4_000, 384_000).is_err());
    assert!(validate_channel_output_capacity(&[8, 8], 4_000, 384_000).is_ok());
}

#[test]
fn resample_rejects_zero_rates_without_panicking() {
    let input = [0.25f32; 8];
    assert!(resample(&input, 0, 48_000).is_err());
    assert!(resample(&input, 48_000, 0).is_err());
    assert!(resample_ir_aligned(&input, 0, 48_000).is_err());
    assert!(resample_ir_aligned(&input, 48_000, 0).is_err());
}

#[test]
fn stereo_resample_preserves_equal_length_and_lr_delay() {
    let mut left = vec![0.0f32; 64];
    let mut right = vec![0.0f32; 64];
    left[0] = 1.0;
    right[12] = 1.0;
    let (out_l, out_r) =
        resample_ir_stereo_aligned(&left, &right, 48_000, 96_000).expect("stereo resample");
    assert_eq!(out_l.len(), out_r.len());
    let peak_idx = |buf: &[f32]| -> usize {
        buf.iter()
            .enumerate()
            .fold((0usize, 0.0f32), |(bi, bp), (i, &v)| {
                if v.abs() > bp { (i, v.abs()) } else { (bi, bp) }
            })
            .0
    };
    let pl = peak_idx(&out_l);
    let pr = peak_idx(&out_r);
    let delta = pr as isize - pl as isize;
    // 12 samples at 48 kHz -> ~24 samples at 96 kHz
    assert!(
        (delta - 24).abs() <= 1,
        "expected ~24-sample L-R delay at 96 kHz, got pl={pl}, pr={pr}, delta={delta}"
    );
}

#[test]
fn resample_rejects_extreme_finite_overflow() {
    let input = vec![f32::MAX; 16];
    let err = resample_ir_aligned(&input, 96_000, 48_000).expect_err("overflow must fail closed");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
}
