// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Unit tests for [`super`] numeric helpers.

use super::*;

#[test]
fn max_abs_diff_basic() {
    assert_eq!(max_abs_diff(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]), 0.0);
    assert!((max_abs_diff(&[1.0, 2.0, 3.0], &[1.0, 2.5, 3.0]) - 0.5).abs() < 1e-12);
    assert_eq!(max_abs_diff(&[], &[]), 0.0);
    // Only the common prefix is compared.
    assert_eq!(max_abs_diff(&[1.0, 2.0], &[1.0]), 0.0);
    // NaN differences must propagate instead of being masked by f64::max.
    assert!(max_abs_diff(&[0.0, f32::NAN], &[0.0, 0.0]).is_nan());
    assert!(max_abs_diff(&[0.0, 1.0], &[0.0, f32::NAN]).is_nan());
}

#[test]
fn percentile_exact_matches_rank_convention() {
    let mut samples: Vec<u64> = (1..=100).collect();
    // rank = (100 * 0.5) - 1 = 49 -> sorted value 50.
    assert_eq!(percentile_exact(&mut samples, 0.5), 50);
    assert_eq!(percentile_exact_copy(&samples, 0.99), 99);
    assert_eq!(percentile_exact_copy(&samples, 1.0), 100);
    assert_eq!(percentile_exact_copy(&samples, 0.0), 1);
}

#[test]
fn percentile_exact_small_samples_follow_floor_rank_convention() {
    let cases: [(&[u64], f64, u64); 6] = [
        (&[1, 2], 0.5, 1),
        (&[1, 2, 3], 0.5, 1),
        (&[1, 2, 3], 0.9, 2),
        (&[1, 2, 3, 4], 0.5, 2),
        (&[1, 2, 3, 4, 5], 0.99, 4),
        (&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0.99, 9),
    ];
    for (samples, p, expected) in cases {
        assert_eq!(percentile_exact_copy(samples, p), expected, "p={p}");
    }
}

#[test]
fn percentile_exact_2048_samples_pins_documented_indices() {
    let samples: Vec<u64> = (1..=2048).collect();
    // Zero-based index floor(2048 * p) - 1: 1023, 1842, 2026, 2044.
    assert_eq!(percentile_exact_copy(&samples, 0.50), 1024);
    assert_eq!(percentile_exact_copy(&samples, 0.90), 1843);
    assert_eq!(percentile_exact_copy(&samples, 0.99), 2027);
    assert_eq!(percentile_exact_copy(&samples, 0.999), 2045);
    assert_eq!(percentile_exact_copy(&samples, 1.0), 2048);
}

#[test]
fn percentile_exact_is_order_independent_with_ties() {
    let mut reversed: Vec<u64> = (1..=2048).rev().collect();
    reversed.extend([2048u64; 4]);
    assert_eq!(percentile_exact(&mut reversed, 1.0), 2048);
    let mut ties = vec![5u64; 2048];
    assert_eq!(percentile_exact(&mut ties, 0.99), 5);
}

#[test]
fn percentile_exact_empty_and_clamped() {
    let mut empty: Vec<u64> = Vec::new();
    assert_eq!(percentile_exact(&mut empty, 0.5), 0);
    let mut one = vec![7u64];
    assert_eq!(percentile_exact(&mut one, 1.5), 7);
    assert_eq!(percentile_exact_copy(&[1, 2, 3], -0.5), 1);
}
