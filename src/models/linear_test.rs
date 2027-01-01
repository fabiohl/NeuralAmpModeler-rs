// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use super::*;
use crate::math::common::Avx2Math;
use std::assert_matches;

// ── select_partition_size ──

#[test]
fn test_select_partition_size_power_of_two_n() {
    // N=256 is power of two, half=128, + threshold → 128
    assert_eq!(select_partition_size(256), 128);
    // N=512 → largest power ≤ 512 = 512 → ≥ N → half=256 < 512
    assert_eq!(select_partition_size(512), 256);
    // N=1024 → 512
    assert_eq!(select_partition_size(1024), 512);
}

#[test]
fn test_select_partition_size_non_power_of_two_n() {
    // N=300, max_p=150 → largest power of 2 ≤ 150 = 128
    assert_eq!(select_partition_size(300), 128);
    // N=999, max_p=499 → largest power of 2 ≤ 499 = 256
    assert_eq!(select_partition_size(999), 256);
    // N=2047, max_p=1023 → largest power of 2 ≤ 1023 = 512
    assert_eq!(select_partition_size(2047), 512);
}

// ── Mode resolution ──

#[test]
fn test_direct_explicit_always_direct() {
    let model = LinearModel::new(vec![1.0; 1024], 0.0, LinearImplementation::Direct).unwrap();
    assert_matches!(model.mode, LinearMode::Direct);
}

#[test]
fn test_auto_direct_below_threshold() {
    let model = LinearModel::new(vec![1.0; 128], 0.0, LinearImplementation::Auto).unwrap();
    assert_matches!(model.mode, LinearMode::Direct);
}

#[test]
fn test_auto_fft_above_threshold() {
    let model = LinearModel::new(vec![1.0; 512], 0.0, LinearImplementation::Auto).unwrap();
    assert_matches!(model.mode, LinearMode::Fft(_));
}

#[test]
fn test_fft_explicit_above_threshold() {
    let model = LinearModel::new(vec![1.0; 512], 0.0, LinearImplementation::Fft).unwrap();
    assert_matches!(model.mode, LinearMode::Fft(_));
}

#[test]
fn test_fft_explicit_below_threshold_fallback() {
    let model = LinearModel::new(vec![1.0; 128], 0.0, LinearImplementation::Fft).unwrap();
    assert_matches!(model.mode, LinearMode::Direct);
}

// ── FFT process_sample correctness ──

#[test]
fn test_fft_process_basic_no_tail() {
    // P=N: FFT state has zero tail partitions, equivalent to Direct
    let ir: Vec<f32> = (0..256).map(|i| (i as f32) * 0.01).collect();
    let mut model = LinearModel::new(ir.clone(), 0.1, LinearImplementation::Direct).unwrap();
    model.prewarm(0);

    let mut model_fft = LinearModel::new(ir, 0.1, LinearImplementation::Fft).unwrap();
    model_fft.prewarm(0);

    let inputs = [0.5, -0.3, 0.8, -0.1, 0.2];
    for &x in &inputs {
        // SAFETY: `model` was built by `LinearModel::new`, so its `weights` are
        // 64-byte-aligned (`AlignedVec`) and hold `receptive_field` elements; `Avx2Math`
        // matches the CPU ISA required by `process_sample`.
        let direct = unsafe { model.process_sample::<Avx2Math>(x) };
        // SAFETY: `model_fft` was built by `LinearModel::new`, so its `weights` are
        // 64-byte-aligned (`AlignedVec`) and hold `receptive_field` elements; `Avx2Math`
        // matches the CPU ISA required by `process_sample`.
        let fft = unsafe { model_fft.process_sample::<Avx2Math>(x) };
        assert!(
            (direct - fft).abs() < 1e-5,
            "direct={direct} fft={fft} mismatch at input={x}"
        );
    }
}

#[test]
fn test_fft_process_with_tail() {
    // P=4, N=8: 2 partitions (head + 1 tail)
    let ir: Vec<f32> = (0..8).map(|i| (i as f32) * 0.1).collect();
    let mut direct = LinearModel::new(ir.clone(), 0.0, LinearImplementation::Direct).unwrap();
    direct.prewarm(0);

    let mut fft = LinearModel::new(ir, 0.0, LinearImplementation::Fft).unwrap();
    fft.prewarm(0);

    // Feed 100 samples; compare Direct vs FFT output sample by sample
    let mut max_diff = 0.0f32;
    for i in 0..100 {
        let x = (i as f32 * 0.7).sin();
        // SAFETY: `direct` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
        // weights sized to `receptive_field`); `Avx2Math` matches the CPU ISA.
        let d = unsafe { direct.process_sample::<Avx2Math>(x) };
        // SAFETY: `fft` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
        // weights sized to `receptive_field`); `Avx2Math` matches the CPU ISA.
        let f = unsafe { fft.process_sample::<Avx2Math>(x) };
        let diff = (d - f).abs();
        if diff > max_diff {
            max_diff = diff;
        }
    }
    assert!(
        max_diff < 1e-4,
        "max diff between Direct and FFT = {max_diff}"
    );
}

#[test]
fn test_fft_long_tail_many_partitions() {
    // P=256 but N=2048 (> 256 so actually P would be 1024 from select_partition_size)
    // Let's use explicit Fft with a small P to force many partitions
    // We'll bypass new() and construct manually for this edge case
    let ir = vec![1.0f32; 2048];
    let fft_state =
        LinearFftState::new(256, &ir).expect("construction should succeed for test-sized buffers");
    let mut aligned =
        AlignedVec::from_vec(ir.clone()).expect("allocation should succeed for test-sized buffers");
    aligned.reverse();
    let history = MirroredBuffer::<f32>::new(2048).unwrap();
    let limit = history.size();

    let mut model = LinearModel {
        weights: aligned,
        bias: 0.0,
        history,
        write_pos: limit,
        receptive_field: 2048,
        double_limit: limit.saturating_mul(2),
        prewarm_on_reset: true,
        prewarm_pending: 0,
        implementation: LinearImplementation::Fft,
        mode: LinearMode::Fft(Box::new(fft_state)),
        in_channels: 1,
        out_channels: 1,
        biases: vec![0.0],
        multichannel: None,
    };
    model.prewarm(0);

    // Verify processing does not panic over 2000 samples
    for i in 0..2000 {
        let x = (i as f32 * 0.3).sin();
        // SAFETY: `model` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
        // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
        unsafe { model.process_sample::<Avx2Math>(x) };
    }
}

#[test]
fn test_fft_reset_restores_behavior() {
    let ir = vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
    let mut model = LinearModel::new(ir, 0.2, LinearImplementation::Fft).unwrap();
    model.prewarm(0);

    // SAFETY: `model` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
    // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
    let out1 = unsafe { model.process_sample::<Avx2Math>(0.7) };
    // SAFETY: `model` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
    // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
    let out2 = unsafe { model.process_sample::<Avx2Math>(-0.3) };
    // SAFETY: `model` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
    // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
    let out3 = unsafe { model.process_sample::<Avx2Math>(0.4) };

    model.reset(0, 0);

    // SAFETY: `model` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
    // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
    let out1b = unsafe { model.process_sample::<Avx2Math>(0.7) };
    // SAFETY: `model` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
    // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
    let out2b = unsafe { model.process_sample::<Avx2Math>(-0.3) };
    // SAFETY: `model` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
    // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
    let out3b = unsafe { model.process_sample::<Avx2Math>(0.4) };

    assert!(
        (out1 - out1b).abs() < F32_EQUIVALENCE_TOLERANCE,
        "reset mismatch: {out1} vs {out1b}"
    );
    assert!(
        (out2 - out2b).abs() < F32_EQUIVALENCE_TOLERANCE,
        "reset mismatch: {out2} vs {out2b}"
    );
    assert!(
        (out3 - out3b).abs() < F32_EQUIVALENCE_TOLERANCE,
        "reset mismatch: {out3} vs {out3b}"
    );
}

#[test]
fn test_fft_process_block() {
    let ir = vec![1.0f32; 512];
    let mut model = LinearModel::new(ir, 0.0, LinearImplementation::Fft).unwrap();
    model.prewarm(0);

    let input: Vec<f32> = (0..128).map(|i| (i as f32 * 0.2).sin()).collect();
    let mut output = vec![0.0f32; 128];
    // SAFETY: `input`/`output` were allocated in this test with equal lengths;
    // `dispatch_simd!` guarantees an ISA-matching backend and `weights` is 64-byte aligned.
    unsafe { model.process(&input, &mut output) };

    // Verify no NaN, no infinity
    for &v in &output {
        assert!(v.is_finite(), "output contains non-finite value: {v}");
    }
}

#[test]
fn test_direct_process_block_still_works() {
    let mut model = LinearModel::new(vec![0.5, 0.5], 0.0, LinearImplementation::Direct).unwrap();
    model.prewarm(0);

    let input = [0.1f32; 64];
    let mut output = [0.0f32; 64];
    // SAFETY: `input`/`output` were allocated in this test with equal lengths;
    // `dispatch_simd!` guarantees an ISA-matching backend and `weights` is 64-byte aligned.
    unsafe { model.process(&input, &mut output) };

    for &v in &output {
        assert!(v.is_finite());
    }
}

// ── Existing tests kept ──

#[test]
fn test_linear_unit_weight() {
    let model = LinearModel::new(vec![1.0], 0.0, LinearImplementation::default()).unwrap();
    assert_eq!(model.receptive_field, 1);
    assert_eq!(model.weights.len(), 1);
}

#[test]
fn test_linear_known_output() {
    let weights = vec![0.2, 0.3, 0.5];
    let bias = 0.1;
    let mut model = LinearModel::new(weights, bias, LinearImplementation::default()).unwrap();

    model.prewarm(0);

    // After prewarm, history is all zeros. Stored weights are reversed: [0.5, 0.3, 0.2]
    // Feed [1.0]: window (oldest→newest) = [0, 0, 1.0]
    //   dot = 0.5*0 + 0.3*0 + 0.2*1.0 = 0.2 + bias=0.1 = 0.3
    // SAFETY: `model` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
    // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
    let out0 = unsafe { model.process_sample::<Avx2Math>(1.0) };
    let expected0 = 0.5 * 0.0 + 0.3 * 0.0 + 0.2 * 1.0 + 0.1;
    assert!(
        (out0 - expected0).abs() < F32_EQUIVALENCE_TOLERANCE,
        "out0={out0}, expected={expected0}"
    );

    // Feed [2.0]: window (oldest→newest) = [0, 1.0, 2.0]
    //   dot = 0.5*0 + 0.3*1.0 + 0.2*2.0 = 0.7 + bias=0.1 = 0.8
    // SAFETY: `model` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
    // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
    let out1 = unsafe { model.process_sample::<Avx2Math>(2.0) };
    let expected1 = 0.5 * 0.0 + 0.3 * 1.0 + 0.2 * 2.0 + 0.1;
    assert!(
        (out1 - expected1).abs() < F32_EQUIVALENCE_TOLERANCE,
        "out1={out1}, expected={expected1}"
    );

    // Feed [3.0]: window (oldest→newest) = [1.0, 2.0, 3.0]
    //   dot = 0.5*1.0 + 0.3*2.0 + 0.2*3.0 = 0.5+0.6+0.6 = 1.7 + bias=0.1 = 1.8
    // SAFETY: `model` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
    // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
    let out2 = unsafe { model.process_sample::<Avx2Math>(3.0) };
    let expected2 = 0.5 * 1.0 + 0.3 * 2.0 + 0.2 * 3.0 + 0.1;
    assert!(
        (out2 - expected2).abs() < F32_EQUIVALENCE_TOLERANCE,
        "out2={out2}, expected={expected2}"
    );
}

#[test]
fn test_linear_zero_output() {
    let mut model =
        LinearModel::new(vec![0.0, 0.0, 0.0], 0.0, LinearImplementation::default()).unwrap();
    model.prewarm(0);
    // SAFETY: `model` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
    // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
    let out = unsafe { model.process_sample::<Avx2Math>(5.0) };
    assert!((out - 0.0).abs() < F32_EQUIVALENCE_TOLERANCE);
}

#[test]
fn test_linear_process_block() {
    let mut model = LinearModel::new(vec![1.0], 0.0, LinearImplementation::default()).unwrap();
    model.prewarm(0);

    let input = [0.1, 0.2, 0.3];
    let mut output = [0.0f32; 3];
    // SAFETY: `input`/`output` were allocated in this test with equal lengths;
    // `dispatch_simd!` guarantees an ISA-matching backend and `weights` is 64-byte aligned.
    unsafe { model.process(&input, &mut output) };

    // With weight=1 (reversed), bias=0: output = input
    for i in 0..3 {
        assert!(
            (output[i] - input[i]).abs() < F32_EQUIVALENCE_TOLERANCE,
            "output[{i}]={}, expected={}",
            output[i],
            input[i]
        );
    }
}

#[test]
fn test_linear_reset() {
    let mut model = LinearModel::new(vec![0.5, 0.5], 0.0, LinearImplementation::default()).unwrap();
    model.prewarm(0);

    // SAFETY: `model` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
    // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
    let out1 = unsafe { model.process_sample::<Avx2Math>(1.0) };
    model.reset(0, 0);

    // SAFETY: `model` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
    // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
    let out2 = unsafe { model.process_sample::<Avx2Math>(1.0) };
    assert!(
        (out1 - out2).abs() < F32_EQUIVALENCE_TOLERANCE,
        "reset should reproduce the same output: {out1} != {out2}"
    );
}

#[test]
fn test_linear_prewarm_samples_matches_receptive_field() {
    for (rf, imp) in [
        (16, LinearImplementation::Direct),
        (320, LinearImplementation::Fft),
        (512, LinearImplementation::Auto),
    ] {
        let model = LinearModel::new(vec![1.0; rf], 0.0, imp).unwrap();
        assert_eq!(model.prewarm_samples(), rf);
    }
}

// ── Numerical equivalence: Direct vs FFT (f32 precision tolerance) ──

/// f32 FFT precision tolerance for Direct vs FFT equivalence.
const F32_EQUIVALENCE_TOLERANCE: f32 = 1e-4;

/// Helper: returns the maximum absolute difference between Direct and FFT
/// outputs over `num_samples` of a sinusoidal input.
fn max_diff_direct_vs_fft(ir: &[f32], bias: f32, num_samples: usize, freq: f32) -> f32 {
    let mut direct = LinearModel::new(ir.to_vec(), bias, LinearImplementation::Direct).unwrap();
    let mut fft = LinearModel::new(ir.to_vec(), bias, LinearImplementation::Fft).unwrap();
    direct.prewarm(0);
    fft.prewarm(0);

    let mut max_diff = 0.0f32;
    for i in 0..num_samples {
        let x = (i as f32 * freq).sin();
        // SAFETY: `direct` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
        // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
        let d = unsafe { direct.process_sample::<Avx2Math>(x) };
        // SAFETY: `fft` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
        // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
        let f = unsafe { fft.process_sample::<Avx2Math>(x) };
        assert!(
            d.is_finite() && f.is_finite(),
            "non-finite sample at i={i}: direct={d}, fft={f}"
        );
        let diff = (d - f).abs();
        if diff > max_diff {
            max_diff = diff;
        }
    }
    max_diff
}

#[test]
fn test_equivalence_ir_256_sin() {
    let ir: Vec<f32> = (0..256).map(|i| (i as f32 * 0.03).sin()).collect();
    let diff = max_diff_direct_vs_fft(&ir, 0.2, 1024, 0.13);
    assert!(diff < F32_EQUIVALENCE_TOLERANCE, "max diff = {diff}");
}

#[test]
fn test_equivalence_ir_512_sin() {
    let ir: Vec<f32> = (0..512).map(|i| (i as f32 * 0.02).sin()).collect();
    let diff = max_diff_direct_vs_fft(&ir, -0.1, 2048, 0.07);
    assert!(diff < F32_EQUIVALENCE_TOLERANCE, "max diff = {diff}");
}

#[test]
fn test_equivalence_ir_1024_sin() {
    let ir: Vec<f32> = (0..1024).map(|i| (i as f32 * 0.015).sin()).collect();
    let diff = max_diff_direct_vs_fft(&ir, 0.5, 4096, 0.05);
    assert!(diff < F32_EQUIVALENCE_TOLERANCE, "max diff = {diff}");
}

#[test]
fn test_equivalence_ir_2048_sin() {
    let ir: Vec<f32> = (0..2048).map(|i| (i as f32 * 0.01).sin()).collect();
    let diff = max_diff_direct_vs_fft(&ir, 0.0, 4096, 0.03);
    assert!(diff < F32_EQUIVALENCE_TOLERANCE, "max diff = {diff}");
}

#[test]
fn test_equivalence_ir_512_constant_input() {
    let ir: Vec<f32> = (0..512).map(|i| (i as f32) * 0.005).collect();
    let mut direct = LinearModel::new(ir.clone(), 0.3, LinearImplementation::Direct).unwrap();
    let mut fft = LinearModel::new(ir, 0.3, LinearImplementation::Fft).unwrap();
    direct.prewarm(0);
    fft.prewarm(0);

    for i in 0..1024 {
        let x = 0.75;
        // SAFETY: `direct` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
        // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
        let d = unsafe { direct.process_sample::<Avx2Math>(x) };
        // SAFETY: `fft` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
        // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
        let f = unsafe { fft.process_sample::<Avx2Math>(x) };
        let abs_diff = (d - f).abs();
        let scale = d.abs().max(f.abs()).max(1.0);
        assert!(
            abs_diff / scale < F32_EQUIVALENCE_TOLERANCE,
            "mismatch at sample {i}: d={d} f={f} diff={abs_diff}"
        );
    }
}

#[test]
fn test_equivalence_ir_256_impulse() {
    let mut ir = vec![0.0f32; 256];
    ir[0] = 1.0;
    ir[128] = 0.5;
    let mut direct = LinearModel::new(ir.clone(), 0.0, LinearImplementation::Direct).unwrap();
    let mut fft = LinearModel::new(ir, 0.0, LinearImplementation::Fft).unwrap();
    direct.prewarm(0);
    fft.prewarm(0);

    // Impulse at t=0
    // SAFETY: `direct` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
    // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
    let d0 = unsafe { direct.process_sample::<Avx2Math>(1.0) };
    // SAFETY: `fft` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
    // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
    let f0 = unsafe { fft.process_sample::<Avx2Math>(1.0) };
    assert!(
        (d0 - f0).abs() < F32_EQUIVALENCE_TOLERANCE,
        "impulse mismatch at t=0: d={d0} f={f0}"
    );

    // Silence for many samples — both should decay identically
    for i in 1..512 {
        // SAFETY: `direct` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
        // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
        let d = unsafe { direct.process_sample::<Avx2Math>(0.0) };
        // SAFETY: `fft` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
        // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
        let f = unsafe { fft.process_sample::<Avx2Math>(0.0) };
        assert!(
            (d - f).abs() < F32_EQUIVALENCE_TOLERANCE,
            "silence mismatch at sample {i}: d={d} f={f}"
        );
    }
}

#[test]
fn test_equivalence_block_boundary_crossing() {
    // IR 512 → P=256, one tail partition. Cross 3 block boundaries.
    let ir: Vec<f32> = (0..512).map(|i| (i as f32) * 0.01).collect();
    let mut direct = LinearModel::new(ir.clone(), 0.1, LinearImplementation::Direct).unwrap();
    let mut fft = LinearModel::new(ir, 0.1, LinearImplementation::Fft).unwrap();
    direct.prewarm(0);
    fft.prewarm(0);

    // Run 3 * P + 1 samples to ensure block boundaries are exercised
    let total = 3 * 256 + 1;
    for i in 0..total {
        let x = (i as f32 * 0.2).sin();
        // SAFETY: `direct` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
        // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
        let d = unsafe { direct.process_sample::<Avx2Math>(x) };
        // SAFETY: `fft` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
        // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
        let f = unsafe { fft.process_sample::<Avx2Math>(x) };
        assert!(
            (d - f).abs() < F32_EQUIVALENCE_TOLERANCE,
            "block boundary mismatch at sample {i}: d={d} f={f}"
        );
    }
}

#[test]
fn test_equivalence_ir_512_random() {
    let mut seed: u32 = 42;
    let ir: Vec<f32> = (0..512)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 16) as f32 / 32768.0) * 0.5
        })
        .collect();
    let mut direct = LinearModel::new(ir.clone(), -0.25, LinearImplementation::Direct).unwrap();
    let mut fft = LinearModel::new(ir, -0.25, LinearImplementation::Fft).unwrap();
    direct.prewarm(0);
    fft.prewarm(0);

    seed = 12345;
    for i in 0..1536 {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let x = ((seed >> 16) as f32 / 32768.0) * 0.8;
        // SAFETY: `direct` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
        // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
        let d = unsafe { direct.process_sample::<Avx2Math>(x) };
        // SAFETY: `fft` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
        // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
        let f = unsafe { fft.process_sample::<Avx2Math>(x) };
        assert!(
            (d - f).abs() < F32_EQUIVALENCE_TOLERANCE,
            "random mismatch at sample {i}: d={d} f={f}"
        );
    }
}

#[test]
fn test_equivalence_multi_partition_manual() {
    // N=1024, manually set P=128 to get ceil((1024-128)/128) = 7 partitions
    let ir = vec![0.0f32; 1024];
    let mut direct_model = LinearModel::new(ir.clone(), 0.0, LinearImplementation::Direct).unwrap();
    direct_model.prewarm(0);

    let fft_state =
        LinearFftState::new(128, &ir).expect("construction should succeed for test-sized buffers");
    let mut aligned =
        AlignedVec::from_vec(ir.clone()).expect("allocation should succeed for test-sized buffers");
    aligned.reverse();
    let history = MirroredBuffer::<f32>::new(1024).unwrap();
    let limit = history.size();

    let mut fft_model = LinearModel {
        weights: aligned,
        bias: 0.0,
        history,
        write_pos: limit,
        receptive_field: 1024,
        double_limit: limit.saturating_mul(2),
        prewarm_on_reset: true,
        prewarm_pending: 0,
        implementation: LinearImplementation::Fft,
        mode: LinearMode::Fft(Box::new(fft_state)),
        in_channels: 1,
        out_channels: 1,
        biases: vec![0.0],
        multichannel: None,
    };
    fft_model.prewarm(0);

    // Fill IR with nonzero values for meaningful comparison
    let nonzero_ir: Vec<f32> = (0..1024).map(|i| (i as f32 * 0.01).sin()).collect();
    let mut direct2 =
        LinearModel::new(nonzero_ir.clone(), 0.1, LinearImplementation::Direct).unwrap();
    direct2.prewarm(0);

    let fft_state2 = LinearFftState::new(128, &nonzero_ir)
        .expect("construction should succeed for test-sized buffers");
    let mut aligned2 = AlignedVec::from_vec(nonzero_ir.clone())
        .expect("allocation should succeed for test-sized buffers");
    aligned2.reverse();
    let history2 = MirroredBuffer::<f32>::new(1024).unwrap();
    let limit2 = history2.size();
    let mut fft_model2 = LinearModel {
        weights: aligned2,
        bias: 0.1,
        history: history2,
        write_pos: limit2,
        receptive_field: 1024,
        double_limit: limit2.saturating_mul(2),
        prewarm_on_reset: true,
        prewarm_pending: 0,
        implementation: LinearImplementation::Fft,
        mode: LinearMode::Fft(Box::new(fft_state2)),
        in_channels: 1,
        out_channels: 1,
        biases: vec![0.1],
        multichannel: None,
    };
    fft_model2.prewarm(0);

    // Run enough samples to exercise all 7 partitions (8 blocks × P)
    let total = 8 * 128;
    for i in 0..total {
        let x = (i as f32 * 0.15).sin();
        // SAFETY: `direct2` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
        // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
        let d = unsafe { direct2.process_sample::<Avx2Math>(x) };
        // SAFETY: `fft_model2` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
        // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
        let f = unsafe { fft_model2.process_sample::<Avx2Math>(x) };
        assert!(
            (d - f).abs() < F32_EQUIVALENCE_TOLERANCE,
            "multi-partition mismatch at sample {i}: d={d} f={f}"
        );
    }
}

#[test]
fn test_equivalence_after_reset() {
    let ir: Vec<f32> = (0..512).map(|i| (i as f32 * 0.02).sin()).collect();
    let mut direct = LinearModel::new(ir.clone(), 0.0, LinearImplementation::Direct).unwrap();
    let mut fft = LinearModel::new(ir, 0.0, LinearImplementation::Fft).unwrap();
    direct.prewarm(0);
    fft.prewarm(0);

    // Feed some signal
    for i in 0..256 {
        let x = (i as f32 * 0.1).sin();
        // SAFETY: `direct`/`fft` were built by `LinearModel::new` (64-byte-aligned
        // `AlignedVec` weights sized to `receptive_field`, prewarmed history); `Avx2Math`
        // matches the CPU ISA required by `process_sample`.
        unsafe {
            direct.process_sample::<Avx2Math>(x);
            fft.process_sample::<Avx2Math>(x);
        }
    }

    // Reset both
    direct.reset(0, 0);
    fft.reset(0, 0);

    // After reset, outputs must match sample-by-sample
    for i in 0..512 {
        let x = (i as f32 * 0.2).sin();
        // SAFETY: `direct` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
        // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
        let d = unsafe { direct.process_sample::<Avx2Math>(x) };
        // SAFETY: `fft` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
        // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
        let f = unsafe { fft.process_sample::<Avx2Math>(x) };
        assert!(
            (d - f).abs() < F32_EQUIVALENCE_TOLERANCE,
            "post-reset mismatch at sample {i}: d={d} f={f}"
        );
    }
}

#[test]
fn test_equivalence_ir_8192_long_run() {
    // Large IR: 8192 taps → P=4096, one tail partition of 4096 samples
    let ir: Vec<f32> = (0..8192).map(|i| (i as f32 * 0.005).sin()).collect();
    let mut direct = LinearModel::new(ir.clone(), 0.0, LinearImplementation::Direct).unwrap();
    let mut fft = LinearModel::new(ir, 0.0, LinearImplementation::Fft).unwrap();
    direct.prewarm(0);
    fft.prewarm(0);

    // Enough samples to cross one FFT block boundary (P=4096)
    let total = 4096 + 256;
    let mut max_diff = 0.0f32;
    for i in 0..total {
        let x = (i as f32 * 0.05).sin();
        // SAFETY: `direct` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
        // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
        let d = unsafe { direct.process_sample::<Avx2Math>(x) };
        // SAFETY: `fft` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
        // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
        let f = unsafe { fft.process_sample::<Avx2Math>(x) };
        assert!(
            d.is_finite() && f.is_finite(),
            "non-finite sample at i={i}: direct={d}, fft={f}"
        );
        let diff = (d - f).abs();
        if diff > max_diff {
            max_diff = diff;
        }
    }
    assert!(
        max_diff < F32_EQUIVALENCE_TOLERANCE,
        "max diff = {max_diff}"
    );
}

#[test]
fn test_equivalence_ir_256_flipped_polarity() {
    // Test with negative weights to exercise sign handling
    let ir: Vec<f32> = (0..256).map(|i| -((i as f32) * 0.02).sin()).collect();
    let diff = max_diff_direct_vs_fft(&ir, -0.5, 1024, 0.17);
    assert!(diff < F32_EQUIVALENCE_TOLERANCE, "max diff = {diff}");
}

#[test]
fn test_equivalence_ir_512_extended_tail() {
    // Extended run over many blocks to verify no drift
    let ir: Vec<f32> = (0..512).map(|i| (i as f32 * 0.01).cos()).collect();
    let mut direct = LinearModel::new(ir.clone(), 0.0, LinearImplementation::Direct).unwrap();
    let mut fft = LinearModel::new(ir, 0.0, LinearImplementation::Fft).unwrap();
    direct.prewarm(0);
    fft.prewarm(0);

    // 16 blocks × P=256 = 4096 samples
    let total = 16 * 256;
    let mut max_diff = 0.0f32;
    for i in 0..total {
        let x = (i as f32 * 0.09).sin();
        // SAFETY: `direct` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
        // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
        let d = unsafe { direct.process_sample::<Avx2Math>(x) };
        // SAFETY: `fft` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
        // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the CPU ISA.
        let f = unsafe { fft.process_sample::<Avx2Math>(x) };
        assert!(
            d.is_finite() && f.is_finite(),
            "non-finite sample at i={i}: direct={d}, fft={f}"
        );
        let diff = (d - f).abs();
        if diff > max_diff {
            max_diff = diff;
        }
    }
    assert!(
        max_diff < F32_EQUIVALENCE_TOLERANCE,
        "max diff = {max_diff} across 16 blocks"
    );
}

/// Verifies that with `prewarm_on_reset = false`, `NamModel::reset` must
/// still zero the FIR history and FFT tail. After feeding energy, resetting and
/// processing silence must yield only the bias — no residual FIR energy.
#[test]
fn test_reset_cleans_state_with_prewarm_disabled() {
    for implementation in [
        LinearImplementation::Direct,
        LinearImplementation::Fft,
        LinearImplementation::Auto,
    ] {
        let ir: Vec<f32> = (0..512).map(|i| (i as f32 * 0.01).sin() + 0.1).collect();
        let bias = 0.05f32;
        let mut model = LinearModel::new(ir, bias, implementation).unwrap();
        model.prewarm(0);

        // Feed DC/energy so the FIR history and (for FFT) the tail are dirty.
        for i in 0..2048 {
            let x = 1.0f32 - (i as f32 * 0.01);
            // SAFETY: `model` was built by `LinearModel::new` (64-byte-aligned `AlignedVec`
            // weights sized to `receptive_field`, prewarmed history); `Avx2Math` matches the
            // CPU ISA required by `process_sample`.
            unsafe {
                model.process_sample::<Avx2Math>(x);
            }
        }

        model.set_prewarm_on_reset(false);
        NamModel::reset(&mut model, 48000, 512).unwrap();

        // Processing silence after reset must produce exactly the bias:
        // any residual FIR energy would show up as deviation.
        let zeros = [0.0f32; 256];
        let mut out = [0.0f32; 256];
        NamModel::process(&mut model, &zeros, &mut out);
        for (i, &s) in out.iter().enumerate() {
            assert!(
                (s - bias).abs() < 1e-4,
                "residual energy after reset with prewarm disabled: \
                 sample {i} = {s}, expected bias {bias} (mode {implementation:?})"
            );
        }
    }
}

// ── Multichannel tests ──

fn make_synthetic_test_input(num_samples: usize) -> Vec<f32> {
    (0..num_samples)
        .map(|i| 0.2 * (0.013 * i as f32).sin() + 0.05 * (0.071 * i as f32).cos())
        .collect()
}

fn make_synthetic_test_weights(receptive_field: usize) -> Vec<f32> {
    (0..receptive_field)
        .map(|i| (-0.001 * i as f32).exp() * (0.037 * (i as f32 + 1.0)).sin() * 0.01)
        .collect()
}

#[test]
#[ignore = "long: teste pesado (> 2.0s em debug)"]
fn test_multichannel_channel_mappings() {
    for implementation in [LinearImplementation::Direct, LinearImplementation::Fft] {
        for (in_ch, out_ch) in [(1, 1), (2, 2), (1, 3), (3, 1)] {
            for taps in [3, 1536] {
                for has_bias in [false, true] {
                    let paths = in_ch.max(out_ch);
                    let num_kernels = if in_ch == out_ch { 1 } else { paths };
                    let mut weights = Vec::new();

                    for k in 0..num_kernels {
                        let mut kernel = make_synthetic_test_weights(taps);
                        let scale = if k % 2 == 0 {
                            k as f32 + 1.0
                        } else {
                            -(k as f32) - 1.0
                        };
                        for v in &mut kernel {
                            *v *= scale;
                        }
                        weights.extend_from_slice(&kernel);
                    }

                    let num_biases = if in_ch == out_ch { 1 } else { out_ch };
                    let biases: Vec<f32> = if has_bias {
                        (0..num_biases)
                            .map(|ch| 0.125 * (ch as f32 + 1.0))
                            .collect()
                    } else {
                        vec![0.0; num_biases]
                    };

                    let topo = LinearTopology {
                        in_channels: in_ch,
                        out_channels: out_ch,
                        receptive_field: taps,
                        has_bias,
                        implementation,
                    };

                    let mut model =
                        LinearModel::new_with_topology(topo, weights.clone(), biases.clone())
                            .unwrap();
                    model.set_prewarm_on_reset(false);
                    model.reset(48000, 127);

                    let frames = 4096;
                    let mut inputs: Vec<Vec<f32>> = (0..in_ch)
                        .map(|_| make_synthetic_test_input(frames))
                        .collect();
                    for (ch, inp_ch) in inputs.iter_mut().enumerate().take(in_ch) {
                        for (i, val) in inp_ch.iter_mut().enumerate().take(frames) {
                            *val *= if ch == 0 && in_ch > 1 && i < 512 {
                                0.0
                            } else {
                                ch as f32 + 1.0
                            };
                        }
                    }

                    // Compute ground-truth reference using mono LinearModel on each path
                    let mut expected: Vec<Vec<f32>> = vec![vec![0.0f32; frames]; out_ch];
                    if has_bias {
                        for ch in 0..out_ch {
                            let b = biases[if in_ch == out_ch { 0 } else { ch }];
                            expected[ch].fill(b);
                        }
                    }

                    for path in 0..paths {
                        let k = if num_kernels == 1 { 0 } else { path };
                        let kernel = weights[k * taps..(k + 1) * taps].to_vec();
                        let mut ref_mono =
                            LinearModel::new(kernel, 0.0, LinearImplementation::Direct).unwrap();
                        ref_mono.set_prewarm_on_reset(false);
                        ref_mono.reset(48000, 127);

                        let in_c = if in_ch == 1 { 0 } else { path };
                        let out_c = if out_ch == 1 { 0 } else { path };

                        let mut ref_out = vec![0.0f32; frames];
                        // SAFETY: Valid buffer sizes for test
                        unsafe { ref_mono.process(&inputs[in_c], &mut ref_out) };

                        for i in 0..frames {
                            expected[out_c][i] += ref_out[i];
                        }
                    }

                    // Process through model using irregular block sizes
                    let mut actual: Vec<Vec<f32>> = vec![vec![0.0f32; frames]; out_ch];
                    let mut in_slices: Vec<&[f32]> = Vec::with_capacity(in_ch);

                    let mut offset = 0;
                    while offset < frames {
                        let chunk = ((offset % 127) + 1).min(frames - offset);
                        in_slices.clear();
                        for inp in inputs.iter().take(in_ch) {
                            in_slices.push(&inp[offset..offset + chunk]);
                        }
                        let mut out_ptrs = [core::ptr::null_mut::<f32>(); 16];
                        for ch in 0..out_ch {
                            out_ptrs[ch] = actual[ch][offset..offset + chunk].as_mut_ptr();
                        }
                        let mut in_ptrs = [core::ptr::null::<f32>(); 16];
                        for ch in 0..in_ch {
                            in_ptrs[ch] = in_slices[ch].as_ptr();
                        }
                        // SAFETY: Valid raw pointers for test
                        unsafe {
                            model.process_raw(in_ptrs.as_ptr(), out_ptrs.as_ptr(), chunk);
                        }
                        offset += chunk;
                    }

                    for ch in 0..out_ch {
                        let mut max_diff = 0.0f32;
                        for i in 0..frames {
                            assert!(
                                actual[ch][i].is_finite() && expected[ch][i].is_finite(),
                                "Non-finite sample for {in_ch}->{out_ch}, taps={taps}, bias={has_bias}, impl={implementation:?}, ch={ch}, i={i}: actual={}, expected={}",
                                actual[ch][i],
                                expected[ch][i]
                            );
                            let diff = (actual[ch][i] - expected[ch][i]).abs();
                            if diff > max_diff {
                                max_diff = diff;
                            }
                        }
                        assert!(
                            max_diff < 5e-5,
                            "Mismatch for {in_ch}->{out_ch}, taps={taps}, bias={has_bias}, impl={implementation:?}, ch={ch}: max_diff={max_diff}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn test_multichannel_in_place() {
    for implementation in [LinearImplementation::Direct, LinearImplementation::Fft] {
        for (in_ch, out_ch) in [(1, 2), (2, 1), (2, 2)] {
            let taps = 1536;
            let frames = 4096;
            let num_kernels = if in_ch == out_ch {
                1
            } else {
                in_ch.max(out_ch)
            };
            let mut weights = vec![0.0f32; num_kernels * taps];
            weights[0] = 0.5;
            weights[500] = 0.25;
            if num_kernels >= 2 {
                weights[taps] = -0.25;
                weights[taps + 900] = 0.125;
            }

            let topo = LinearTopology {
                in_channels: in_ch,
                out_channels: out_ch,
                receptive_field: taps,
                has_bias: false,
                implementation,
            };

            let mut model_oop =
                LinearModel::new_with_topology(topo, weights.clone(), vec![0.0; out_ch]).unwrap();
            let mut model_ip =
                LinearModel::new_with_topology(topo, weights.clone(), vec![0.0; out_ch]).unwrap();
            model_oop.set_prewarm_on_reset(false);
            model_oop.reset(48000, 64);
            model_ip.set_prewarm_on_reset(false);
            model_ip.reset(48000, 64);

            let max_ch = in_ch.max(out_ch);
            let mut buffers: Vec<Vec<f32>> = (0..max_ch)
                .map(|ch| {
                    let mut sig = make_synthetic_test_input(frames);
                    for v in &mut sig {
                        *v *= ch as f32 + 1.0;
                    }
                    sig
                })
                .collect();

            let orig_buffers = buffers.clone();
            let mut out_oop: Vec<Vec<f32>> = vec![vec![0.0f32; frames]; out_ch];

            // Run out-of-place block by block (64 samples)
            for offset in (0..frames).step_by(64) {
                let count = 64.min(frames - offset);
                let in_refs: Vec<&[f32]> = (0..in_ch)
                    .map(|ch| &orig_buffers[ch][offset..offset + count])
                    .collect();
                let mut out_ptrs = [core::ptr::null_mut::<f32>(); 16];
                for ch in 0..out_ch {
                    out_ptrs[ch] = out_oop[ch][offset..offset + count].as_mut_ptr();
                }
                let mut in_ptrs = [core::ptr::null::<f32>(); 16];
                for ch in 0..in_ch {
                    in_ptrs[ch] = in_refs[ch].as_ptr();
                }
                // SAFETY: Valid raw pointers for out-of-place test
                unsafe {
                    model_oop.process_raw(in_ptrs.as_ptr(), out_ptrs.as_ptr(), count);
                }
            }

            // Run in-place block by block on `buffers`
            for offset in (0..frames).step_by(64) {
                let count = 64.min(frames - offset);
                let mut ptrs = [core::ptr::null_mut::<f32>(); 16];
                for ch in 0..max_ch {
                    ptrs[ch] = buffers[ch][offset..offset + count].as_mut_ptr();
                }
                // SAFETY: Valid raw pointers for in-place test
                unsafe {
                    model_ip.process_raw(ptrs.as_ptr() as *const *const f32, ptrs.as_ptr(), count);
                }
            }

            for ch in 0..out_ch {
                for i in 0..frames {
                    let actual = buffers[ch][i];
                    let expected = out_oop[ch][i];
                    assert!(
                        (actual - expected).abs() < 1e-6,
                        "In-place mismatch for {in_ch}->{out_ch}, impl={implementation:?}, ch={ch}, sample={i}: actual={actual}, expected={expected}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_multichannel_many_to_one_summation_order() {
    // Verifies that for N->1, summation order is strictly:
    // bias[0] + ch_0 + ch_1 + ... + ch_{N-1}
    let in_ch = 3;
    let out_ch = 1;
    let taps = 4;
    let topo = LinearTopology {
        in_channels: in_ch,
        out_channels: out_ch,
        receptive_field: taps,
        has_bias: true,
        implementation: LinearImplementation::Direct,
    };
    let mut weights = vec![0.0f32; in_ch * taps];
    weights[0] = 1e7;
    weights[taps] = -1e7;
    weights[2 * taps] = 1e-4;
    let bias = 0.5f32;

    let mut model = LinearModel::new_with_topology(topo, weights, vec![bias]).unwrap();
    model.set_prewarm_on_reset(false);
    model.reset(48000, 16);

    let input0 = [1.0f32; 16];
    let input1 = [1.0f32; 16];
    let input2 = [1.0f32; 16];
    let mut output = [0.0f32; 16];

    let in_slices = [&input0[..], &input1[..], &input2[..]];
    let mut out_slices = [&mut output[..]];
    model
        .process_multichannel(&in_slices, &mut out_slices)
        .expect("geometry matches");

    let mut expected_sample = bias;
    expected_sample += 1e7;
    expected_sample += -1e7;
    expected_sample += 1e-4;

    for sample in &output {
        assert_eq!(
            *sample, expected_sample,
            "Summation order mismatch: got {}, expected {}",
            *sample, expected_sample
        );
    }
}

#[test]
fn test_multichannel_reset_clears_all_channels() {
    for implementation in [LinearImplementation::Direct, LinearImplementation::Fft] {
        for (in_ch, out_ch) in [(1, 2), (2, 1), (2, 2)] {
            let taps = 512;
            let paths = in_ch.max(out_ch);
            let num_kernels = if in_ch == out_ch { 1 } else { paths };
            let weights = vec![1.0f32; num_kernels * taps];
            let biases = vec![0.1f32; out_ch];

            let topo = LinearTopology {
                in_channels: in_ch,
                out_channels: out_ch,
                receptive_field: taps,
                has_bias: true,
                implementation,
            };

            let mut model = LinearModel::new_with_topology(topo, weights, biases.clone()).unwrap();
            model.set_prewarm_on_reset(false);
            model.reset(48000, 128);

            // Feed nonzero signal
            let sig = vec![1.0f32; 256];
            let in_slices: Vec<&[f32]> = (0..in_ch).map(|_| &sig[..]).collect();
            let mut out_buf: Vec<Vec<f32>> = vec![vec![0.0f32; 256]; out_ch];
            let mut out_slices: Vec<&mut [f32]> = out_buf.iter_mut().map(|b| &mut b[..]).collect();
            model
                .process_multichannel(&in_slices, &mut out_slices)
                .expect("geometry matches");

            // Reset
            model.reset(48000, 128);

            // Feed silence
            let silence = vec![0.0f32; 128];
            let silence_in: Vec<&[f32]> = (0..in_ch).map(|_| &silence[..]).collect();
            let mut post_buf: Vec<Vec<f32>> = vec![vec![0.0f32; 128]; out_ch];
            let mut post_slices: Vec<&mut [f32]> =
                post_buf.iter_mut().map(|b| &mut b[..]).collect();
            model
                .process_multichannel(&silence_in, &mut post_slices)
                .expect("geometry matches");

            // Output must be purely the bias on each channel
            for ch in 0..out_ch {
                let b = biases[ch];
                for (i, &val) in post_buf[ch].iter().enumerate() {
                    assert!(
                        (val - b).abs() < 1e-4,
                        "Post-reset residual on {in_ch}->{out_ch}, impl={implementation:?}, ch={ch}, sample={i}: got {val}, expected {b}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_static_model_multichannel_dispatch() {
    let topo = LinearTopology {
        in_channels: 2,
        out_channels: 2,
        receptive_field: 64,
        has_bias: false,
        implementation: LinearImplementation::Direct,
    };
    let weights = vec![0.5f32; 64];
    let biases = vec![0.0f32; 2];
    let mut model = LinearModel::new_with_topology(topo, weights, biases).unwrap();
    model.set_prewarm_on_reset(false);
    model.reset(48000, 32);
    let mut static_model = crate::models::StaticModel::Linear(Box::new(model));

    assert_eq!(static_model.in_channels(), 2);
    assert_eq!(static_model.num_output_channels(), 2);
    assert_eq!(static_model.channels(), 2);

    let ch0 = [1.0f32; 32];
    let ch1 = [2.0f32; 32];
    let mut out0 = [0.0f32; 32];
    let mut out1 = [0.0f32; 32];

    static_model
        .process_multichannel(&[&ch0[..], &ch1[..]], &mut [&mut out0[..], &mut out1[..]])
        .expect("geometry matches");
    assert_eq!(out0[0], 0.5);
    assert_eq!(out1[0], 1.0);

    // Reset before in-place test so history does not accumulate
    static_model.reset(48000, 32).unwrap();

    // Test in-place
    let mut in_out0 = [1.0f32; 32];
    let mut in_out1 = [2.0f32; 32];
    static_model
        .process_multichannel_in_place(&mut [&mut in_out0[..], &mut in_out1[..]])
        .expect("geometry matches");
    assert_eq!(in_out0[0], 0.5);
    assert_eq!(in_out1[0], 1.0);
}

// ── Safe-boundary rejection (AI-17 / T-1.2) ──

fn mono_topo(receptive_field: usize, has_bias: bool) -> LinearTopology {
    LinearTopology {
        in_channels: 1,
        out_channels: 1,
        receptive_field,
        has_bias,
        implementation: LinearImplementation::Direct,
    }
}

#[test]
fn test_new_with_topology_rejects_weights_shorter_than_receptive_field() {
    let err = LinearModel::new_with_topology(mono_topo(8, false), Vec::new(), vec![0.0])
        .err()
        .expect("empty weights with receptive_field=8 must be rejected");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);

    let err = LinearModel::new_with_topology(mono_topo(8, false), vec![0.0; 7], vec![0.0])
        .err()
        .expect("short weights must be rejected");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);

    let model = LinearModel::new_with_topology(mono_topo(8, false), vec![0.0; 8], vec![0.0])
        .expect("exact weight count is valid");
    assert!(model.validate_state());
}

#[test]
fn test_new_with_topology_rejects_zero_receptive_field() {
    let err = LinearModel::new_with_topology(mono_topo(0, false), Vec::new(), vec![0.0])
        .err()
        .expect("receptive_field=0 must be rejected");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
}

#[test]
fn test_new_with_topology_rejects_declared_bias_without_values() {
    let err = LinearModel::new_with_topology(mono_topo(4, true), vec![0.0; 4], Vec::new())
        .err()
        .expect("has_bias=true with no bias value must be rejected");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
}

#[test]
fn test_new_with_topology_rejects_invalid_multichannel_geometry() {
    let topo = LinearTopology {
        in_channels: 2,
        out_channels: 2,
        receptive_field: 4,
        has_bias: false,
        implementation: LinearImplementation::Direct,
    };
    let err = LinearModel::new_with_topology(topo, vec![0.0; 3], vec![0.0; 2])
        .err()
        .expect("N->N needs one full kernel of receptive_field taps");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);

    let topo = LinearTopology {
        in_channels: 0,
        out_channels: 1,
        receptive_field: 4,
        has_bias: false,
        implementation: LinearImplementation::Direct,
    };
    let err = LinearModel::new_with_topology(topo, vec![0.0; 4], vec![0.0])
        .err()
        .expect("zero input channels must be rejected");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
}

#[test]
fn test_mutated_weights_yield_defined_silence() {
    let mut model =
        LinearModel::new_with_topology(mono_topo(8, false), vec![0.5; 8], vec![0.0]).unwrap();
    // Simulate a safe consumer replacing the public weight buffer with a
    // shorter one: the kernel must not read past it.
    model.weights = AlignedVec::new(0, 0.0f32).unwrap();
    assert!(!model.validate_state());

    let input = [1.0f32; 16];
    let mut output = [1.0f32; 16];
    NamModel::process(&mut model, &input, &mut output);
    assert!(output.iter().all(|&s| s == 0.0));
}

#[test]
fn test_mutated_receptive_field_yields_defined_silence() {
    let mut model =
        LinearModel::new_with_topology(mono_topo(8, false), vec![0.5; 8], vec![0.0]).unwrap();
    model.receptive_field = 9;
    assert!(!model.validate_state());

    let input = [1.0f32; 16];
    let mut output = [1.0f32; 16];
    NamModel::process(&mut model, &input, &mut output);
    assert!(output.iter().all(|&s| s == 0.0));
}

#[test]
fn test_mutated_write_pos_yields_defined_silence() {
    let mut model = LinearModel::new(vec![0.5; 8], 0.0, LinearImplementation::Direct).unwrap();
    model.write_pos = 0; // below the receptive field: no complete history window
    assert!(!model.validate_state());

    let input = [1.0f32; 16];
    let mut output = [1.0f32; 16];
    NamModel::process(&mut model, &input, &mut output);
    assert!(output.iter().all(|&s| s == 0.0));
}

#[test]
fn test_fft_sample_counter_at_p_yields_defined_silence() {
    let mut model = LinearModel::new(vec![0.1f32; 256], 0.0, LinearImplementation::Fft).unwrap();
    let p = match &mut model.mode {
        LinearMode::Fft(state) => {
            state.sample_counter = state.p;
            state.p
        }
        LinearMode::Direct => panic!("Fft implementation must select the FFT path"),
    };
    assert!(p > 0);
    assert!(!model.validate_state());

    let input = [1.0f32; 32];
    let mut output = [1.0f32; 32];
    NamModel::process(&mut model, &input, &mut output);
    assert!(output.iter().all(|&s| s == 0.0));
}

#[test]
fn test_multichannel_channel_mismatch_yields_defined_silence() {
    let topo = LinearTopology {
        in_channels: 1,
        out_channels: 4,
        receptive_field: 4,
        has_bias: false,
        implementation: LinearImplementation::Direct,
    };
    let mut model = LinearModel::new_with_topology(topo, vec![0.5f32; 16], vec![0.0; 4]).unwrap();
    assert!(model.multichannel.is_some());

    // Safe mutation of the declared output count: the engine still expects 4
    // planes, but the safe wrapper will supply only 1.
    model.out_channels = 1;
    assert!(!model.validate_multichannel_state());

    let input = [0.0f32; 8];
    let mut output = [1.0f32; 8];
    let inputs: [&[f32]; 1] = [&input];
    let mut outputs: [&mut [f32]; 1] = [&mut output];
    let frames = NamModel::process_multichannel(&mut model, &inputs, &mut outputs).unwrap();
    assert_eq!(frames, 8);
    assert!(output.iter().all(|&s| s == 0.0));
}

// ── Direct multichannel constructor boundary ──

fn multichannel_topo(
    in_channels: usize,
    out_channels: usize,
    receptive_field: usize,
    implementation: LinearImplementation,
) -> LinearTopology {
    LinearTopology {
        in_channels,
        out_channels,
        receptive_field,
        has_bias: false,
        implementation,
    }
}

#[test]
fn test_multichannel_ctor_rejects_short_kernel_buffer() {
    for implementation in [LinearImplementation::Direct, LinearImplementation::Fft] {
        for (in_ch, out_ch, kernels) in [(1, 2, 2), (2, 1, 2), (2, 2, 1)] {
            let topo = multichannel_topo(in_ch, out_ch, 512, implementation);
            let err = LinearMultichannel::new(topo, &[], &[])
                .err()
                .expect("empty kernel buffer must be rejected, not sliced");
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);

            let short = vec![0.0f32; 512 * kernels - 1];
            let err = LinearMultichannel::new(topo, &short, &[])
                .err()
                .expect("buffer shorter than num_kernels * receptive_field must be rejected");
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        }
    }
}

#[test]
fn test_multichannel_ctor_rejects_zero_receptive_field() {
    for (in_ch, out_ch) in [(1, 2), (2, 1), (2, 2)] {
        let topo = multichannel_topo(in_ch, out_ch, 0, LinearImplementation::Direct);
        let err = LinearMultichannel::new(topo, &[], &[])
            .err()
            .expect("receptive_field=0 must be rejected");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }
}

#[test]
fn test_multichannel_ctor_rejects_overflowing_kernel_span() {
    let topo = multichannel_topo(1, 2, usize::MAX / 2 + 1, LinearImplementation::Direct);
    let err = LinearMultichannel::new(topo, &[0.0f32; 4], &[])
        .err()
        .expect("receptive_field * kernels overflowing usize must be rejected");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);

    let topo = multichannel_topo(2, 2, usize::MAX, LinearImplementation::Direct);
    let err = LinearMultichannel::new(topo, &[0.0f32; 4], &[])
        .err()
        .expect("N->N span of usize::MAX taps must be rejected before allocation");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
}

#[test]
fn test_multichannel_ctor_rejects_channels_above_limit() {
    let channels = crate::loader::nam_json::MAX_LINEAR_CHANNELS + 1;
    let topo = multichannel_topo(channels, channels, 4, LinearImplementation::Direct);
    let err = LinearMultichannel::new(topo, &[0.0f32; 4], &[])
        .err()
        .expect("channel count above MAX_LINEAR_CHANNELS must be rejected");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
}

#[test]
fn test_multichannel_ctor_rejects_mono_and_zero_channels() {
    for (in_ch, out_ch) in [(1, 1), (0, 1), (1, 0), (0, 0)] {
        let topo = multichannel_topo(in_ch, out_ch, 4, LinearImplementation::Direct);
        let err = LinearMultichannel::new(topo, &[0.0f32; 4], &[])
            .err()
            .expect("non-multichannel or zero-channel geometry must be rejected");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }
}

#[test]
fn test_multichannel_ctor_accepts_valid_geometries() {
    for implementation in [LinearImplementation::Direct, LinearImplementation::Fft] {
        for (in_ch, out_ch, kernels) in [(1, 2, 2), (2, 1, 2), (2, 2, 1)] {
            let taps = 512;
            let weights = vec![0.1f32; kernels * taps];
            let topo = multichannel_topo(in_ch, out_ch, taps, implementation);
            let engine = LinearMultichannel::new(topo, &weights, &[0.0, 0.0])
                .expect("valid multichannel geometry with exact kernel span must be accepted");
            assert_eq!(engine.in_channels(), in_ch);
            assert_eq!(engine.out_channels(), out_ch);
            assert!(engine.is_sound());
        }
    }
}

fn multichannel_reference(
    in_ch: usize,
    out_ch: usize,
    rf: usize,
    weights: &[f32],
    biases: &[f32],
    inputs: &[Vec<f32>],
) -> Vec<Vec<f32>> {
    let frames = inputs[0].len();
    (0..out_ch)
        .map(|o| {
            let bias = if biases.is_empty() {
                0.0
            } else {
                biases[o.min(biases.len() - 1)]
            };
            (0..frames)
                .map(|n| {
                    let mut acc = bias;
                    let contributions: Vec<(usize, usize)> = match (in_ch, out_ch) {
                        (1, _) => vec![(0, o)],
                        (_, 1) => (0..in_ch).map(|i| (i, i)).collect(),
                        _ => vec![(o, 0)],
                    };
                    for (input, kernel) in contributions {
                        for t in 0..rf.min(n + 1) {
                            acc += weights[kernel * rf + t] * inputs[input][n - t];
                        }
                    }
                    acc
                })
                .collect()
        })
        .collect()
}

#[test]
fn test_multichannel_bias_layouts_match_reference() {
    let rf = 512;
    let frames = 1400;
    for implementation in [LinearImplementation::Direct, LinearImplementation::Fft] {
        for (in_ch, out_ch, biases) in [
            (1, 2, vec![]),
            (1, 2, vec![0.25f32, -0.5]),
            (2, 1, vec![0.125f32]),
            (2, 2, vec![-0.75f32]),
            (2, 2, vec![]),
        ] {
            let kernels = if in_ch == out_ch {
                1
            } else {
                in_ch.max(out_ch)
            };
            let weights: Vec<f32> = (0..kernels * rf)
                .map(|idx| {
                    let (k, t) = (idx / rf, idx % rf);
                    0.001 * (k as f32 + 1.0) * ((t % 7) as f32 - 3.0)
                })
                .collect();
            let inputs: Vec<Vec<f32>> = (0..in_ch)
                .map(|c| {
                    (0..frames)
                        .map(|n| 0.5 * (0.017 * n as f32 + c as f32).sin())
                        .collect()
                })
                .collect();
            let expected = multichannel_reference(in_ch, out_ch, rf, &weights, &biases, &inputs);

            let topo = LinearTopology {
                in_channels: in_ch,
                out_channels: out_ch,
                receptive_field: rf,
                has_bias: !biases.is_empty(),
                implementation,
            };
            let mut model =
                LinearModel::new_with_topology(topo, weights.clone(), biases.clone()).unwrap();
            model.set_prewarm_on_reset(false);
            assert!(model.multichannel.is_some());

            let mut outputs: Vec<Vec<f32>> = vec![vec![0.0f32; frames]; out_ch];
            let in_refs: Vec<&[f32]> = inputs.iter().map(Vec::as_slice).collect();
            let mut out_refs: Vec<&mut [f32]> = outputs.iter_mut().map(Vec::as_mut_slice).collect();
            let processed =
                NamModel::process_multichannel(&mut model, &in_refs, &mut out_refs).unwrap();
            assert_eq!(processed, frames);

            for (o, (got, want)) in outputs.iter().zip(&expected).enumerate() {
                for (n, (g, w)) in got.iter().zip(want).enumerate() {
                    assert!(
                        (g - w).abs() < 1e-4,
                        "{implementation:?} {in_ch}->{out_ch} bias={biases:?}: \
                         out[{o}][{n}]={g} expected {w}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_multichannel_direct_bias_fallbacks_are_preserved() {
    let n_to_n = multichannel_topo(2, 2, 4, LinearImplementation::Direct);
    match LinearMultichannel::new(n_to_n, &[0.0; 4], &[0.5]).unwrap() {
        LinearMultichannel::ManyToManyShared(m) => assert_eq!(m.biases, vec![0.5, 0.5]),
        _ => panic!("N->N geometry must select the shared-kernel engine"),
    }
    match LinearMultichannel::new(n_to_n, &[0.0; 4], &[]).unwrap() {
        LinearMultichannel::ManyToManyShared(m) => assert_eq!(m.biases, vec![0.0, 0.0]),
        _ => panic!("N->N geometry must select the shared-kernel engine"),
    }

    let one_to_n = multichannel_topo(1, 2, 4, LinearImplementation::Direct);
    match LinearMultichannel::new(one_to_n, &[0.0; 8], &[0.1, 0.2, 0.3]).unwrap() {
        LinearMultichannel::OneToMany(m) => assert_eq!(m.biases, vec![0.1, 0.2]),
        _ => panic!("1->N geometry must select the one-to-many engine"),
    }
    match LinearMultichannel::new(one_to_n, &[0.0; 8], &[0.5]).unwrap() {
        LinearMultichannel::OneToMany(m) => assert_eq!(m.biases, vec![0.5, 0.5]),
        _ => panic!("1->N geometry must select the one-to-many engine"),
    }
}

#[test]
fn test_linear_prewarm_clears_dirty_state_direct_and_fft_with_bias() {
    // Mirrors NAMCore PR #352 `test_prewarm_clears_convolution_state`:
    // Direct (RF=17) and FFT (RF=320), with bias, 1->1, 2->2, 1->2, 2->1,
    // dirty history, then `prewarm()` / `reset()` / `prewarm_reset()`,
    // verifying exact analytical impulse response + bias on the first block.
    for (rf, imp) in [
        (17usize, LinearImplementation::Direct),
        (320usize, LinearImplementation::Fft),
    ] {
        for (in_ch, out_ch) in [(1usize, 1usize), (2, 2), (1, 2), (2, 1)] {
            let paths = in_ch.max(out_ch);
            let kernels = if in_ch == out_ch { 1 } else { paths };
            let mut weights = vec![0.0f32; rf * kernels];
            for k in 0..kernels {
                weights[k * rf] = 0.25 * (k + 1) as f32;
                weights[k * rf + rf / 2] = -0.125 * (k + 1) as f32;
                weights[k * rf + rf - 1] = 0.5 * (k + 1) as f32;
            }
            let bias_count = if in_ch == out_ch { 1 } else { out_ch };
            let biases: Vec<f32> = (0..bias_count).map(|c| 0.0625 * (c + 1) as f32).collect();
            let topo = multichannel_topo(in_ch, out_ch, rf, imp);
            let mut model = LinearModel::new_with_topology(topo, weights.clone(), biases.clone())
                .expect("linear model");
            assert_eq!(model.prewarm_samples(), rf);

            // Dirty the state across multiple blocks (exceeding FFT partition size).
            let dirty_len = rf + 513;
            let dirty_in: Vec<Vec<f32>> = (0..in_ch)
                .map(|ch| vec![(ch + 1) as f32 * 0.7; dirty_len])
                .collect();
            let mut dirty_out: Vec<Vec<f32>> =
                (0..out_ch).map(|_| vec![0.0f32; dirty_len]).collect();
            let in_ptrs: Vec<*const f32> = dirty_in.iter().map(|v| v.as_ptr()).collect();
            let out_ptrs: Vec<*mut f32> = dirty_out.iter_mut().map(|v| v.as_mut_ptr()).collect();
            // SAFETY: pointers are valid for `dirty_len` frames.
            unsafe { model.process_raw(in_ptrs.as_ptr(), out_ptrs.as_ptr(), dirty_len) };

            // Clear via `NamModel::prewarm(0)` (must clear directly, regardless of arg).
            NamModel::prewarm(&mut model, 0);

            let probe_len = rf + 64;
            let mut probe_in: Vec<Vec<f32>> = (0..in_ch).map(|_| vec![0.0f32; probe_len]).collect();
            for (ch, ch_in) in probe_in.iter_mut().enumerate() {
                ch_in[0] = (ch + 1) as f32;
            }
            let mut probe_out: Vec<Vec<f32>> =
                (0..out_ch).map(|_| vec![0.0f32; probe_len]).collect();
            let p_in_ptrs: Vec<*const f32> = probe_in.iter().map(|v| v.as_ptr()).collect();
            let p_out_ptrs: Vec<*mut f32> = probe_out.iter_mut().map(|v| v.as_mut_ptr()).collect();
            // SAFETY: pointers are valid for `probe_len` frames.
            unsafe { model.process_raw(p_in_ptrs.as_ptr(), p_out_ptrs.as_ptr(), probe_len) };

            for ch in 0..out_ch {
                let expected_bias = if in_ch == out_ch {
                    biases[0]
                } else {
                    biases[ch]
                };
                for (i, &got) in probe_out[ch].iter().enumerate() {
                    let mut expected = expected_bias;
                    for path in 0..paths {
                        let path_out = if out_ch == 1 { 0 } else { path };
                        if path_out == ch && i < rf {
                            let gain = if in_ch == 1 { 1.0 } else { (path + 1) as f32 };
                            let k_idx = if kernels == 1 { 0 } else { path };
                            expected += gain * weights[k_idx * rf + i];
                        }
                    }
                    assert!(
                        (got - expected).abs() < 1e-5,
                        "imp={imp:?} {in_ch}->{out_ch} ch={ch} sample={i}: got={got}, expected={expected}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_direct_small_rf_chunked_bit_exact_and_wrap_around() {
    for rf in 1..=7 {
        let weights: Vec<f32> = (0..rf)
            .map(|k| ((k as f32 + 1.0) * 0.173) * if k % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let bias = -0.125;
        let mut block_model =
            LinearModel::new(weights.clone(), bias, LinearImplementation::Direct).unwrap();
        let mut ref_model = LinearModel::new(weights, bias, LinearImplementation::Direct).unwrap();
        block_model.prewarm(0);
        ref_model.prewarm(0);

        let hist_size = block_model.history.size();
        // First exercise `write_pos == rf` (< hist_size) with a block spanning
        // past `hist_size` and `double_limit` so mirror aliasing cannot clobber
        // the `rf - 1` prior history taps before they are read.
        let full_span_len = hist_size * 2 + 13;
        let full_span_in: Vec<f32> = (0..full_span_len)
            .map(|i| ((i * 3 % 31) as f32 - 15.0) * 0.04)
            .collect();
        let mut full_span_out = vec![0.0f32; full_span_len];
        // SAFETY: buffers match in length and freshly prewarmed model state is valid.
        unsafe { block_model.process(&full_span_in, &mut full_span_out) };
        for (i, &s) in full_span_in.iter().enumerate() {
            // SAFETY: reference model is prewarmed and Avx2Math matches host baseline.
            let r = unsafe { ref_model.process_sample::<Avx2Math>(s) };
            assert_eq!(
                full_span_out[i].to_bits(),
                r.to_bits(),
                "rf={rf} full-span idx={i}: block={} ref={r}",
                full_span_out[i]
            );
        }

        // Advance both models to within 7 samples of `double_limit`, then cross
        // the mirror seam mid-block and run a multi-wrap block (`hist_size + 73`).
        let warmup_len = (block_model.double_limit - block_model.write_pos).saturating_sub(7);
        let warmup_in: Vec<f32> = (0..warmup_len)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.03)
            .collect();
        let mut warmup_out = vec![0.0f32; warmup_len];
        // SAFETY: buffers match in length and model state was validated/prewarmed.
        unsafe { block_model.process(&warmup_in, &mut warmup_out) };
        let mut ref_warmup_out = Vec::with_capacity(warmup_len);
        for &s in &warmup_in {
            // SAFETY: reference model is prewarmed and Avx2Math matches host baseline.
            ref_warmup_out.push(unsafe { ref_model.process_sample::<Avx2Math>(s) });
        }
        assert_eq!(
            warmup_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref_warmup_out
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "rf={rf} warmup mismatch"
        );

        for len in [0usize, 1, 19, 64, hist_size + 73] {
            let input: Vec<f32> = (0..len)
                .map(|i| ((i * 7 % 41) as f32 - 20.0) * 0.025)
                .collect();
            let mut block_out = vec![0.0f32; len];
            // SAFETY: buffers match in length and model state is valid across wraps.
            unsafe { block_model.process(&input, &mut block_out) };
            let mut ref_out = Vec::with_capacity(len);
            for &s in &input {
                // SAFETY: reference model is prewarmed and Avx2Math matches host baseline.
                ref_out.push(unsafe { ref_model.process_sample::<Avx2Math>(s) });
            }
            for (i, (&b, &r)) in block_out.iter().zip(&ref_out).enumerate() {
                assert_eq!(
                    b.to_bits(),
                    r.to_bits(),
                    "rf={rf} len={len} idx={i}: block={b} ref={r}"
                );
            }
            assert_eq!(
                block_model.write_pos, ref_model.write_pos,
                "rf={rf} len={len}"
            );
        }
    }
}

#[test]
fn t6_2_linear_partial_overlap_spans_and_wide_forward_fail_closed() {
    let taps = 16;
    let weights: Vec<f32> = (0..taps).map(|i| (i as f32 + 1.0) * 0.05).collect();
    let frames = 320;
    let src: Vec<f32> = (0..frames).map(|i| (i as f32 * 0.13).sin() * 0.5).collect();

    let mut ref_model =
        LinearModel::new(weights.clone(), 0.1, LinearImplementation::Direct).unwrap();
    let mut expected = vec![0.0f32; frames];
    // SAFETY: `ref_model` owns 64-byte-aligned weights and slices are disjoint.
    unsafe { ref_model.process(&src, &mut expected) };

    // Backward overlap (out < in) and forward overlap (0 < out - in <= 256).
    for shift in [-1isize, -64, 1, 64, 256] {
        let mut model =
            LinearModel::new(weights.clone(), 0.1, LinearImplementation::Direct).unwrap();
        let pad = shift.unsigned_abs();
        let mut buf = vec![0.0f32; frames + pad];
        let (in_off, out_off) = if shift < 0 { (pad, 0) } else { (0, pad) };
        buf[in_off..in_off + frames].copy_from_slice(&src);
        let base = buf.as_mut_ptr();
        // SAFETY: both spans stay inside `buf` and cover `frames` samples.
        // SAFETY: `in_off + frames <= buf.len()` so `in_ptr` covers `frames` readable samples.
        let in_ptr: *const f32 = unsafe { base.add(in_off) };
        // SAFETY: `out_off + frames <= buf.len()` so `out_ptr` covers `frames` writable samples.
        let out_ptr: *mut f32 = unsafe { base.add(out_off) };
        let in_ptrs = [in_ptr];
        let out_ptrs = [out_ptr];
        // SAFETY: both spans remain inside `buf` and `|shift| <= 256` (supported overlap).
        unsafe { model.process_raw(in_ptrs.as_ptr(), out_ptrs.as_ptr(), frames) };

        for i in 0..frames {
            let actual = buf[out_off + i];
            assert!(actual.is_finite(), "shift={shift} idx={i}");
            assert_eq!(
                actual.to_bits(),
                expected[i].to_bits(),
                "shift={shift} idx={i}: actual={actual} expected={}",
                expected[i]
            );
        }
    }

    // Forward overlap > 256 frames fails closed by silencing output planes.
    let mut model = LinearModel::new(weights, 0.1, LinearImplementation::Direct).unwrap();
    let pad = 257usize;
    let mut buf = vec![0.0f32; frames + pad];
    buf[..frames].copy_from_slice(&src);
    let base = buf.as_mut_ptr();
    let in_ptrs = [base as *const f32];
    // SAFETY: `pad + frames <= buf.len()`.
    let out_ptrs = [unsafe { base.add(pad) }];
    // SAFETY: spans remain inside `buf`; wide forward overlap triggers fail-closed silencing.
    unsafe { model.process_raw(in_ptrs.as_ptr(), out_ptrs.as_ptr(), frames) };
    assert!(buf[pad..pad + frames].iter().all(|&s| s == 0.0));
}

#[test]
fn t6_2_linear_fft_rf512_soundness_sync_and_memory_bytes() {
    let rf = 512;
    let weights: Vec<f32> = (0..rf)
        .map(|i| ((i as f32 * 0.07).sin()) / (i as f32 + 1.0))
        .collect();
    let mut model_fft = LinearModel::new(weights.clone(), 0.0, LinearImplementation::Fft).unwrap();
    let mut model_dir =
        LinearModel::new(weights.clone(), 0.0, LinearImplementation::Direct).unwrap();
    assert!(matches!(model_fft.mode, LinearMode::Fft(_)));
    assert!(model_fft.memory_bytes() > model_dir.memory_bytes());

    let input: Vec<f32> = (0..640).map(|i| (i as f32 * 0.11).sin() * 0.4).collect();
    let mut out_fft = vec![f32::NAN; input.len()];
    let mut out_dir = vec![f32::NAN; input.len()];
    // SAFETY: models own 64-byte-aligned weights and output buffers are disjoint.
    unsafe {
        model_fft.process(&input, &mut out_fft);
        model_dir.process(&input, &mut out_dir);
    }
    let mut max_diff = 0.0f32;
    for (i, (&f, &d)) in out_fft.iter().zip(&out_dir).enumerate() {
        assert!(f.is_finite() && d.is_finite(), "non-finite at {i}");
        let diff = (f - d).abs();
        if diff > max_diff {
            max_diff = diff;
        }
    }
    assert!(max_diff < 1e-4, "FFT vs Direct max_diff={max_diff}");

    // Oversized FFT scratch must fail `is_sound_internal` (RfftPlanner asserts exact len).
    if let LinearMode::Fft(ref mut state) = model_fft.mode {
        assert!(state.is_sound_internal());
        state.fft_re = AlignedVec::new(state.num_bins + 1, 0.0).unwrap();
        assert!(!state.is_sound_internal());
    }

    // Multichannel 1->2 FFT: memory_bytes accounts for FFT states and rejects desynced state.
    let topo_fft = LinearTopology {
        in_channels: 1,
        out_channels: 2,
        receptive_field: rf,
        has_bias: false,
        implementation: LinearImplementation::Fft,
    };
    let topo_dir = LinearTopology {
        implementation: LinearImplementation::Direct,
        ..topo_fft
    };
    let mut mc_weights = Vec::with_capacity(rf * 2);
    mc_weights.extend_from_slice(&weights);
    mc_weights.extend_from_slice(&weights);
    let mut mc_fft =
        LinearModel::new_with_topology(topo_fft, mc_weights.clone(), vec![0.0, 0.0]).unwrap();
    let mc_dir = LinearModel::new_with_topology(topo_dir, mc_weights, vec![0.0, 0.0]).unwrap();
    assert!(mc_fft.memory_bytes() > mc_dir.memory_bytes());
    assert!(mc_fft.validate_multichannel_state());
    if let Some(boxed_mc) = mc_fft.multichannel.as_deref_mut()
        && let crate::models::linear::multichannel::LinearMultichannel::OneToMany(o2m) = boxed_mc
        && let crate::models::linear::multichannel::MultichannelMode::Fft(states) = &mut o2m.mode
    {
        states[1].sample_counter = 1;
    }
    assert!(!mc_fft.validate_multichannel_state());
    let in_sig = [0.5f32; 8];
    let mut out_l = [1.0f32; 8];
    let mut out_r = [1.0f32; 8];
    let in_ptrs = [in_sig.as_ptr()];
    let out_ptrs = [out_l.as_mut_ptr(), out_r.as_mut_ptr()];
    // SAFETY: pointer arrays hold 1 input and 2 output planes of 8 samples each.
    unsafe { mc_fft.process_raw(in_ptrs.as_ptr(), out_ptrs.as_ptr(), 8) };
    assert!(out_l.iter().all(|&s| s == 0.0));
    assert!(out_r.iter().all(|&s| s == 0.0));
}
