// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Unit tests for SIMD activation functions.
//! Migrated from `fastmath_test.rs` for structural organization.
//!
//! Validates the precision of tanh/sigmoid approximations against
//! the standard library scalar references.
//!
//! Production path (AVX2 backend): Padé [5,4] rational approximant
//! (`simd_tanh_avx2` / `simd_tanh_dual_avx2`), max error ~2.32e-3. The AVX-512
//! equivalent `simd_tanh_avx512` is research opt-in (`avx512` feature) only.
//! The tanh tests below call `tanh::tanh` (the Padé dispatch).

use super::*;
use proptest::prelude::*;

// ══════════════════════════════════════════════════════════════════════════════
// Tanh
// ══════════════════════════════════════════════════════════════════════════════

#[test]
fn test_tanh_scalar_equivalences() {
    let test_vals: [f32; 9] = [-10.0, -5.0, -2.0, -1.0, 0.0, 1.0, 2.0, 5.0, 10.0];
    for &x in &test_vals {
        let expected = x.tanh();
        let actual = tanh::tanh(x);
        let error = (expected - actual).abs();
        assert!(
            error < 5e-3,
            "tanh({x}) = {actual}, expected {expected}, delta {error}"
        );
    }
}

#[test]
fn test_tanh_slice_dispatch_smoke() {
    let mut data: Vec<f32> = (-64..64).map(|i| i as f32 * 0.1).collect();
    let original = data.clone();
    tanh_slice(&mut data);
    for (i, (&a, &b)) in original.iter().zip(data.iter()).enumerate() {
        let expected = a.tanh();
        let error = (expected - b).abs();
        assert!(b.is_finite(), "tanh index {i}: NaN/Inf");
        assert!(
            error < 5e-3,
            "tanh[{i}] = {b}, expected {expected}, delta {error}"
        );
    }
}

// Proptest: validates scalar tanh precision against f32::tanh reference.
// 100k uniform inputs in [-10, 10].
proptest! {
    #![proptest_config(ProptestConfig {
        cases: std::env::var("PROPTEST_CASES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(if cfg!(debug_assertions) { 1_000 } else { 100_000 }),
        .. ProptestConfig::default()
    })]
    #[test]
    fn test_tanh_pade_proptest_100k(x in -10.0f32..10.0f32) {
        let expected = x.tanh();
        let actual = tanh::tanh(x);
        let error = (expected - actual).abs();
        prop_assert!(error < 5e-3, "tanh({x}) = {actual}, expected {expected}, delta {error}",);
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// Tanh – Piecewise Minimax (E8.T02)
// ══════════════════════════════════════════════════════════════════════════════

/// Validates tanh precision at segment boundaries and critical interior points.
/// Production path: Padé [5,4] with hardware division (max error ~2.32e-3).
#[test]
fn test_tanh_piecewise_boundaries() {
    let test_vals: [f32; 14] = [
        -3.5, -2.5, -2.001, -1.999, -1.001, -0.999, 0.0, 0.999, 1.001, 1.999, 2.001, 2.5, 3.5, 4.0,
    ];
    for &x in &test_vals {
        let expected = x.tanh();
        let actual = tanh::tanh(x);
        let error = (expected - actual).abs();
        assert!(
            error < 5e-3,
            "tanh({x}) = {actual}, expected {expected}, delta {error}"
        );
    }
}

/// Validates that the SIMD slice dispatch produces finite values and
/// that extreme inputs are properly saturated to [-1, 1].
#[test]
fn test_tanh_piecewise_saturation() {
    let mut data: Vec<f32> = vec![-100.0, -10.0, -4.0, -0.5, 0.0, 0.5, 4.0, 10.0, 100.0];
    let original = data.clone();
    tanh_slice(&mut data);
    for (i, (&a, &b)) in original.iter().zip(data.iter()).enumerate() {
        assert!(b.is_finite(), "tanh index {i}: NaN/Inf for input {a}");
        assert!(
            (-1.0..=1.0).contains(&b),
            "tanh[{i}] = {b} out of [-1, 1] for input {a}"
        );
        let expected = a.tanh();
        let error = (expected - b).abs();
        assert!(
            error < 5e-3,
            "tanh[{i}] = {b}, expected {expected}, delta {error} for input {a}"
        );
    }
}

// Proptest targeting the sub-intervals uniformly — 50k samples.
proptest! {
    #![proptest_config(ProptestConfig {
        cases: std::env::var("PROPTEST_CASES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(if cfg!(debug_assertions) { 1_000 } else { 100_000 }),
        .. ProptestConfig::default()
    })]
    #[test]
    fn test_tanh_piecewise_proptest_50k(x in -4.1f32..4.1f32) {
        let expected = x.tanh();
        let actual = tanh::tanh(x);
        let error = (expected - actual).abs();
        prop_assert!(
            error < 1e-2,
            "tanh({x}) = {actual}, expected {expected}, delta {error}",
        );
    }
}

/// Symmetry test: tanh is an odd function — validates that the
/// piecewise implementation preserves sign-odd behaviour.
#[test]
fn test_tanh_piecewise_odd_symmetry() {
    let test_vals: [f32; 10] = [0.0, 0.1, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0];
    for &x in &test_vals {
        assert_eq!(tanh::tanh(-x), -tanh::tanh(x), "tanh(-{x}) != -tanh({x})");
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// Tanh – Padé NR2 correctness tests
// ══════════════════════════════════════════════════════════════════════════════

/// Deterministic sweep of the Padé NR2 AVX2 path against `f64::tanh` over
/// the full audio domain `[-10, 10]`.  Maximum absolute error must be
/// `< 5e-3` per `docs/fastmath-approximations.md`.
#[test]
fn test_tanh_pade_nr2_sweep() {
    use crate::arch::simd::*;

    let sweep: Vec<f32> = (0..2001).map(|i| -10.0_f32 + i as f32 * 0.01_f32).collect();
    let mut max_error: f32 = 0.0_f32;

    for chunk in sweep.chunks_exact(8) {
        // SAFETY: `chunk` has exactly 8 elements from `chunks_exact(8)`, and `result` is an 8-element array, so the AVX2 load/store stay in bounds.
        unsafe {
            let x = _mm256_loadu_ps(chunk.as_ptr());
            let y = simd_tanh_pade_nr2_avx2(x);
            let mut result = [0.0_f32; 8];
            _mm256_storeu_ps(result.as_mut_ptr(), y);

            for (j, &input) in chunk.iter().enumerate() {
                let expected = (input as f64).tanh() as f32;
                let error = (expected - result[j]).abs();
                max_error = max_error.max(error);
                assert!(
                    error < 5e-3_f32,
                    "NR2 tanh({input}) = {}, f64::tanh = {expected}, delta {error}",
                    result[j],
                );
            }
        }
    }

    let remainder = sweep.chunks_exact(8).remainder();
    if !remainder.is_empty() {
        let mut batch = [0.0_f32; 8];
        for (j, &input) in remainder.iter().enumerate() {
            batch[j] = input;
        }
        for item in batch.iter_mut().skip(remainder.len()) {
            *item = 0.0_f32;
        }
        // SAFETY: `batch` is an 8-element array, so `_mm256_loadu_ps`/`_mm256_storeu_ps` stay in bounds.
        unsafe {
            let x = _mm256_loadu_ps(batch.as_ptr());
            let y = simd_tanh_pade_nr2_avx2(x);
            let mut result = [0.0_f32; 8];
            _mm256_storeu_ps(result.as_mut_ptr(), y);

            for j in 0..remainder.len() {
                let input = remainder[j];
                let expected = (input as f64).tanh() as f32;
                let error = (expected - result[j]).abs();
                max_error = max_error.max(error);
                assert!(
                    error < 5e-3_f32,
                    "NR2 tanh({input}) = {}, f64::tanh = {expected}, delta {error}",
                    result[j],
                );
            }
        }
    }

    eprintln!("NR2 AVX2 sweep max error: {max_error:.4e}");
}

// Proptest: validates the Padé NR2 AVX2 path against `f64::tanh` on 100k
// uniform random inputs in `[-10, 10]`.  Maximum absolute error must be
// `< 5e-3`.
proptest! {
    #![proptest_config(ProptestConfig {
        cases: std::env::var("PROPTEST_CASES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(if cfg!(debug_assertions) { 1_000 } else { 100_000 }),
        .. ProptestConfig::default()
    })]
    #[test]
    fn test_tanh_pade_nr2_proptest_100k(x in -10.0f32..10.0f32) {
        use crate::arch::simd::*;

        let expected = (x as f64).tanh() as f32;
        // SAFETY: `_mm256_set1_ps` broadcasts a scalar and `_mm256_storeu_ps` writes to the 8-element `result` array, so no out-of-bounds access occurs.
        let actual = unsafe {
            let vx = _mm256_set1_ps(x);
            let vy = simd_tanh_pade_nr2_avx2(vx);
            let mut result = [0.0_f32; 8];
            _mm256_storeu_ps(result.as_mut_ptr(), vy);
            result[0]
        };
        let error = (expected - actual).abs();
        prop_assert!(
            error < 5e-3_f32,
            "NR2 tanh({x}) = {actual}, f64::tanh = {expected}, delta {error}"
        );
    }
}

/// Deterministic sweep of the Padé NR2 AVX-512 path against `f64::tanh`
/// over the full audio domain `[-10, 10]`.  Only executes on hardware
/// with AVX-512F+VL+DQ support.
#[cfg(nam_avx512)]
#[test]
fn test_tanh_pade_nr2_sweep_avx512() {
    use crate::arch::simd::*;

    if !is_x86_feature_detected!("avx512f")
        || !is_x86_feature_detected!("avx512vl")
        || !is_x86_feature_detected!("avx512dq")
    {
        return;
    }

    let sweep: Vec<f32> = (0..2001).map(|i| -10.0_f32 + i as f32 * 0.01_f32).collect();
    let mut max_error: f32 = 0.0_f32;

    for chunk in sweep.chunks_exact(16) {
        // SAFETY: `chunk` has exactly 16 elements from `chunks_exact(16)`, and `result` is a 16-element array, so the AVX-512 load/store stay in bounds.
        unsafe {
            let x = _mm512_loadu_ps(chunk.as_ptr());
            let y = simd_tanh_pade_nr2_avx512(x);
            let mut result = [0.0_f32; 16];
            _mm512_storeu_ps(result.as_mut_ptr(), y);

            for (j, &input) in chunk.iter().enumerate() {
                let expected = (input as f64).tanh() as f32;
                let error = (expected - result[j]).abs();
                max_error = max_error.max(error);
                assert!(
                    error < 5e-3_f32,
                    "NR2 AVX-512 tanh({input}) = {}, f64::tanh = {expected}, delta {error}",
                    result[j],
                );
            }
        }
    }

    let remainder = sweep.chunks_exact(16).remainder();
    if !remainder.is_empty() {
        let mut batch = [0.0_f32; 16];
        for (j, &input) in remainder.iter().enumerate() {
            batch[j] = input;
        }
        for item in batch.iter_mut().skip(remainder.len()) {
            *item = 0.0_f32;
        }
        // SAFETY: `batch` is a 16-element array, so `_mm512_loadu_ps`/`_mm512_storeu_ps` stay in bounds.
        unsafe {
            let x = _mm512_loadu_ps(batch.as_ptr());
            let y = simd_tanh_pade_nr2_avx512(x);
            let mut result = [0.0_f32; 16];
            _mm512_storeu_ps(result.as_mut_ptr(), y);

            for j in 0..remainder.len() {
                let input = remainder[j];
                let expected = (input as f64).tanh() as f32;
                let error = (expected - result[j]).abs();
                max_error = max_error.max(error);
                assert!(
                    error < 5e-3_f32,
                    "NR2 AVX-512 tanh({input}) = {}, f64::tanh = {expected}, delta {error}",
                    result[j],
                );
            }
        }
    }

    eprintln!("NR2 AVX-512 sweep max error: {max_error:.4e}");
}

// Proptest: validates the Padé NR2 AVX-512 path against `f64::tanh` on
// 100k uniform random inputs in `[-10, 10]`.  Only executes on hardware
// with AVX-512F+VL+DQ support.
proptest! {
    #![proptest_config(ProptestConfig {
        cases: std::env::var("PROPTEST_CASES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(if cfg!(debug_assertions) { 1_000 } else { 100_000 }),
        .. ProptestConfig::default()
    })]
    #[cfg(nam_avx512)]
    #[test]
    fn test_tanh_pade_nr2_proptest_100k_avx512(x in -10.0f32..10.0f32) {
        use crate::arch::simd::*;

        if !is_x86_feature_detected!("avx512f")
            || !is_x86_feature_detected!("avx512vl")
            || !is_x86_feature_detected!("avx512dq")
        {
            return Ok(());
        }

        let expected = (x as f64).tanh() as f32;
        // SAFETY: `_mm512_set1_ps` broadcasts a scalar and `_mm512_storeu_ps` writes to the 16-element `result` array, so no out-of-bounds access occurs.
        let actual = unsafe {
            let vx = _mm512_set1_ps(x);
            let vy = simd_tanh_pade_nr2_avx512(vx);
            let mut result = [0.0_f32; 16];
            _mm512_storeu_ps(result.as_mut_ptr(), vy);
            result[0]
        };
        let error = (expected - actual).abs();
        prop_assert!(
            error < 5e-3_f32,
            "NR2 AVX-512 tanh({x}) = {actual}, f64::tanh = {expected}, delta {error}"
        );
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// Sigmoid
// ══════════════════════════════════════════════════════════════════════════════

#[test]
fn test_sigmoid_scalar_equivalences() {
    let test_vals: [f32; 9] = [-10.0, -5.0, -2.0, -1.0, 0.0, 1.0, 2.0, 5.0, 10.0];
    for &x in &test_vals {
        let expected = 1.0 / (1.0 + (-x).exp());
        let actual = sigmoid::sigmoid(x);
        let error = (expected - actual).abs();
        assert!(
            error < 5e-4,
            "sigmoid({x}) = {actual}, expected {expected}, delta {error}"
        );
    }
}

#[test]
fn test_sigmoid_slice_dispatch_smoke() {
    let mut data: Vec<f32> = (-64..64).map(|i| i as f32 * 0.1).collect();
    let original = data.clone();
    sigmoid_slice(&mut data);
    let std_sigmoid = |val: f32| -> f32 { 1.0 / (1.0 + (-val).exp()) };
    for (i, (&a, &b)) in original.iter().zip(data.iter()).enumerate() {
        let expected = std_sigmoid(a);
        let error = (expected - b).abs();
        assert!(b.is_finite(), "sigmoid index {i}: NaN/Inf");
        assert!(
            error < 5e-3,
            "sigmoid[{i}] = {b}, expected {expected}, delta {error}"
        );
    }
}

// Proptest: validates sigmoid scalar precision against reference.
// 100k uniform inputs in [-10, 10].
proptest! {
    #![proptest_config(ProptestConfig {
        cases: std::env::var("PROPTEST_CASES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(if cfg!(debug_assertions) { 1_000 } else { 100_000 }),
        .. ProptestConfig::default()
    })]
    #[test]
    fn test_sigmoid_pade_proptest_100k(x in -10.0f32..10.0f32) {
        let expected = 1.0 / (1.0 + (-x).exp());
        let actual = sigmoid::sigmoid(x);
        let error = (expected - actual).abs();
        prop_assert!(error < 5e-3, "sigmoid({x}) = {actual}, expected {expected}, delta {error}",);
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// Sigmoid direct minimax verification
// ══════════════════════════════════════════════════════════════════════════════
// Sigmoid now uses a direct degree-17 minimax polynomial (E8.T01),
// independent of the tanh(x/2) identity.  This test validates the
// direct approximation against the f32::exp reference.

#[test]
fn test_sigmoid_direct_minimax_boundary() {
    // Critical saturation points where the minimax polynomial is most challenged.
    let test_vals: [f32; 9] = [-8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0];
    for &x in &test_vals {
        let expected = 1.0 / (1.0 + (-x).exp());
        let actual = sigmoid::sigmoid(x);
        let error = (expected - actual).abs();
        assert!(
            error < 5e-4,
            "sigmoid({x}) = {actual}, expected {expected}, delta {error} (max allowed 5e-4)"
        );
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// ReLU
// ══════════════════════════════════════════════════════════════════════════════

#[test]
fn test_relu_scalar() {
    assert_eq!(relu::relu(5.0), 5.0);
    assert_eq!(relu::relu(-3.0), 0.0);
    assert_eq!(relu::relu(0.0), 0.0);
}

#[test]
fn test_relu_slice_dispatch_smoke() {
    let mut data = vec![1.0, -2.0, 3.0, -4.0, 0.0, -0.0, 5.0, -1.0];
    relu_slice(&mut data);
    assert_eq!(data, vec![1.0, 0.0, 3.0, 0.0, 0.0, 0.0, 5.0, 0.0]);
}

// ══════════════════════════════════════════════════════════════════════════════
// PReLU
// ══════════════════════════════════════════════════════════════════════════════

#[test]
fn test_prelu_scalar() {
    assert_eq!(prelu::prelu(5.0, 0.1), 5.0);
    assert_eq!(prelu::prelu(-3.0, 0.1), -0.3);
    assert_eq!(prelu::prelu(0.0, 0.5), 0.0);
}

#[test]
fn test_prelu_slice_dispatch_smoke() {
    let slopes = vec![0.1, 0.2, 0.3];
    let mut data: Vec<f32> = vec![1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0];
    prelu_slice(&mut data, &slopes);
    let expected = [1.0, -0.4, 3.0, -0.4, 5.0, -1.8, 7.0, -1.6, 9.0];
    for (idx, (&actual, &exp)) in data.iter().zip(expected.iter()).enumerate() {
        assert!(
            (actual - exp).abs() < 1e-6,
            "channel {idx}: expected {exp}, got {actual}"
        );
    }
}

#[test]
fn test_prelu_slice_simd_and_cyclic_tail_variants() {
    // Single slope across multiple 16-lane vectors + scalar tail
    let mut single_slope: Vec<f32> = (0..35)
        .map(|i| if i % 2 == 0 { i as f32 } else { -(i as f32) })
        .collect();
    let expected_single: Vec<f32> = single_slope
        .iter()
        .map(|&x| if x < 0.0 { x * 0.25 } else { x })
        .collect();
    prelu_slice(&mut single_slope, &[0.25]);
    for (idx, (&actual, &exp)) in single_slope.iter().zip(expected_single.iter()).enumerate() {
        assert!(
            (actual - exp).abs() < 1e-6,
            "single slope idx {idx}: expected {exp}, got {actual}"
        );
    }

    // Per-element slopes across multiple 16-lane vectors + scalar tail
    let slopes_full: Vec<f32> = (0..35).map(|i| 0.1 + 0.02 * (i as f32)).collect();
    let mut per_elem: Vec<f32> = (0..35)
        .map(|i| if i % 3 == 0 { 1.5 } else { -2.0 })
        .collect();
    let expected_full: Vec<f32> = per_elem
        .iter()
        .enumerate()
        .map(|(i, &x)| if x < 0.0 { x * slopes_full[i] } else { x })
        .collect();
    prelu_slice(&mut per_elem, &slopes_full);
    for (idx, (&actual, &exp)) in per_elem.iter().zip(expected_full.iter()).enumerate() {
        assert!(
            (actual - exp).abs() < 1e-6,
            "per-elem idx {idx}: expected {exp}, got {actual}"
        );
    }

    // Cyclic multi-channel slopes over >= 16 elements (starts >= 0.0, mixed signs)
    let cyclic_slopes = [0.1, 0.2, 0.3];
    let mut cyclic: Vec<f32> = (0..35)
        .map(|i| {
            if i % 2 == 0 {
                (i + 1) as f32
            } else {
                -((i + 1) as f32)
            }
        })
        .collect();
    let expected_cyclic: Vec<f32> = cyclic
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            if x < 0.0 {
                x * cyclic_slopes[i % cyclic_slopes.len()]
            } else {
                x
            }
        })
        .collect();
    prelu_slice(&mut cyclic, &cyclic_slopes);
    for (idx, (&actual, &exp)) in cyclic.iter().zip(expected_cyclic.iter()).enumerate() {
        assert!(
            (actual - exp).abs() < 1e-6,
            "cyclic idx {idx}: expected {exp}, got {actual}"
        );
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// Softsign
// ══════════════════════════════════════════════════════════════════════════════

#[test]
fn test_softsign_scalar() {
    assert_eq!(softsign::softsign(0.0), 0.0);
    assert!((softsign::softsign(2.0) - 2.0 / 3.0).abs() < 1e-6);
    assert!((softsign::softsign(-2.0) - (-2.0 / 3.0)).abs() < 1e-6);
}

#[test]
fn test_softsign_slice_dispatch_smoke() {
    let mut data: Vec<f32> = (-32..32).map(|i| i as f32 * 0.25).collect();
    let original = data.clone();
    softsign_slice(&mut data);
    for (i, (&a, &b)) in original.iter().zip(data.iter()).enumerate() {
        let expected = a / (1.0 + a.abs());
        let error = (expected - b).abs();
        assert!(b.is_finite(), "softsign index {i}: NaN/Inf");
        assert!(
            error < 1e-5,
            "softsign[{i}] = {b}, expected {expected}, delta {error}"
        );
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// SiLU
// ══════════════════════════════════════════════════════════════════════════════

#[test]
fn test_silu_scalar() {
    let x: f32 = 1.0;
    let expected = x / (1.0 + (-x).exp());
    let error = (silu::silu(x) - expected).abs();
    assert!(error < 5e-4, "silu(1.0) delta {error}");

    let x: f32 = -1.0;
    let expected = x / (1.0 + (-x).exp());
    let error = (silu::silu(x) - expected).abs();
    assert!(error < 5e-4, "silu(-1.0) delta {error}");
}

#[test]
fn test_silu_slice_dispatch_smoke() {
    let mut data: Vec<f32> = (-32..32).map(|i| i as f32 * 0.25).collect();
    let original = data.clone();
    silu_slice(&mut data);
    for (i, (&a, &b)) in original.iter().zip(data.iter()).enumerate() {
        let expected = a / (1.0 + (-a).exp());
        let error = (expected - b).abs();
        assert!(b.is_finite(), "silu index {i}: NaN/Inf");
        assert!(
            error < 5e-3,
            "silu[{i}] = {b}, expected {expected}, delta {error}"
        );
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// Fused
// ══════════════════════════════════════════════════════════════════════════════

#[test]
fn test_fused_sigmoid_relu_slice_dispatch_smoke() {
    let mut data: Vec<f32> = (-32..32).map(|i| i as f32 * 0.25).collect();
    let original = data.clone();
    // SAFETY: the match dispatches to the kernel matching `SIMD_MATH.instruction_set`, which was validated at detection time; `data` is a valid 64-element slice.
    unsafe {
        #[cfg_attr(nam_avx512, expect(deprecated))]
        match crate::math::common::SIMD_MATH.instruction_set {
            #[cfg(nam_avx512)]
            crate::math::common::InstructionSet::Avx512
            | crate::math::common::InstructionSet::Avx512VnniBf16 => {
                fused::fused_sigmoid_relu_slice_avx512(&mut data);
            }
            _ => {
                fused::fused_sigmoid_relu_slice_avx2(&mut data);
            }
        }
    }
    for (i, (&a, &b)) in original.iter().zip(data.iter()).enumerate() {
        let sig = 1.0 / (1.0 + (-a).exp());
        let expected = if sig > 0.0 { sig } else { 0.0 };
        let error = (expected - b).abs();
        assert!(b.is_finite(), "fused sigmoid+relu index {i}: NaN/Inf");
        assert!(
            error < 5e-3,
            "fused[{i}] = {b}, expected {expected}, delta {error}"
        );
    }
}

/// The scalar tail must apply the same FTZ policy as the SIMD body and keep
/// the sign of the flushed value (signed zero, not always `+0.0`).
#[test]
fn test_tanh_scalar_tail_flushes_subnormals_with_sign() {
    let _guard = set_thread_local_activation_precision(Some(ActivationPrecision::Fast));
    let positive = f32::from_bits(1);
    let negative = f32::from_bits(0x8000_0001);
    let mut data = vec![0.0_f32; 18];
    data[16] = positive;
    data[17] = negative;

    tanh_slice(&mut data);

    assert_eq!(data[16].to_bits(), 0.0_f32.to_bits());
    assert_eq!(data[17].to_bits(), (-0.0_f32).to_bits());
}
