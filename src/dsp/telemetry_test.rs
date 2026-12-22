// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use super::*;

/// Exact percentiles resolve sub-bucket drift the log-linear bins hide.
/// Unit tests compile with `cfg(test)`, so this runs in every suite.
#[test]
fn test_exact_reservoir_resolves_sub_bucket_drift() {
    let hist = LatencyHistogram::new();
    let exact = ExactLatencyReservoir::<2048>::new();
    for value in [700u64, 750, 800, 950, 1050] {
        for _ in 0..400 {
            hist.record(value);
            exact.record(value);
        }
    }
    // The exact p50 tracks the true median sample (800 ns), while the
    // log-linear bin reports its exclusive upper edge: 800 ∈ [768, 832).
    assert_eq!(exact.percentile_exact(0.50), 800);
    assert_eq!(exact.percentile_exact(0.80), 950);
    assert_eq!(exact.percentile_exact(0.99), 1050);
    assert_eq!(hist.get_percentile(0.50), 832);
    assert!(
        hist.get_percentile(0.50) != exact.percentile_exact(0.50),
        "bucket edge must differ from the exact median for this mix"
    );
    assert_eq!(exact.len(), 2000);
    assert!(!exact.is_empty());
    exact.reset();
    assert!(exact.is_empty());
    assert_eq!(exact.percentile_exact(0.99), 0);
}

/// Ring overwrite keeps the newest `N` samples; empty reads zero.
#[test]
fn test_exact_reservoir_ring_overwrite_and_empty() {
    let exact = ExactLatencyReservoir::<8>::new();
    assert!(exact.is_empty());
    assert_eq!(exact.percentile_exact(0.50), 0);
    for value in 1u64..=10 {
        exact.record(value * 100);
    }
    assert_eq!(exact.len(), 8);
    // Newest 8 of 1..=10 (×100): 300..=1000.
    assert_eq!(exact.percentile_exact(0.0), 300);
    assert_eq!(exact.percentile_exact(1.0), 1000);
    assert_eq!(exact.percentile_exact(0.50), 600);
}

// ── Log-linear LatencyHistogram (U-01 / F-PR-07) ─────────────────────────

#[test]
fn test_loglinear_mapping_is_monotone_and_resolved() {
    // Values below the log region map to exact bins; beyond it, to the
    // 8-sub-bin scheme. The reported upper edge is never below the sample.
    for value in [0u64, 1, 7, 8, 15, 16, 255, 256, 3000, 1_000_000] {
        let upper = latency_bin_upper_edge(latency_bin_index(value));
        assert!(
            upper >= value,
            "upper edge {upper} must bound sample {value}"
        );
    }
    // A non-power-of-two sample resolves to a non-power-of-two edge.
    let hist = LatencyHistogram::new();
    for _ in 0..1000 {
        hist.record(3000);
    }
    assert_eq!(hist.get_percentile(0.50), 3072);
    assert_eq!(hist.get_percentile(1.0), 3072);
    assert_eq!(hist.get_exact_max(), 3000);
}

#[test]
fn test_loglinear_distinguishes_p50_from_p99() {
    let hist = LatencyHistogram::new();
    for _ in 0..980 {
        hist.record(1000); // 1 µs cluster (p50)
    }
    for _ in 0..20 {
        hist.record(5000); // 5 µs tail (p99)
    }
    let p50 = hist.get_percentile(0.50);
    let p99 = hist.get_percentile(0.99);
    assert!(p50 < p99, "p50 {p50} must be below p99 {p99}");
    assert_eq!(p50, 1024); // 1000 ∈ [896, 1024)
    assert_eq!(p99, 5120); // 5000 ∈ [4608, 5120)
    assert_eq!(hist.total_count(), 1000);
}

#[test]
fn test_loglinear_empty_invalid_and_reset() {
    let hist = LatencyHistogram::new();
    assert_eq!(hist.get_percentile(0.50), 0);
    assert_eq!(hist.get_percentile_opt(0.50), None);
    assert_eq!(hist.get_max(), 0);
    assert_eq!(hist.get_min(), 0);
    assert_eq!(hist.total_count(), 0);

    hist.record(1234);
    assert_eq!(hist.get_percentile(-0.1), 0);
    assert_eq!(hist.get_percentile(1.1), 0);
    assert_eq!(hist.get_percentile(f32::NAN), 0);
    assert_eq!(hist.get_percentile_opt(-0.1), None);
    assert_eq!(hist.get_percentile_opt(1.1), None);
    assert_eq!(hist.get_percentile_opt(f32::NAN), None);

    hist.reset();
    assert_eq!(hist.total_count(), 0);
    assert_eq!(hist.get_percentile(0.99), 0);
    assert_eq!(hist.get_exact_max(), 0);
    assert_eq!(hist.get_exact_min(), 0);
}

#[test]
fn test_loglinear_percentile_monotonic() {
    let hist = LatencyHistogram::new();
    for value in 1u64..=2048 {
        hist.record(value);
    }
    let mut last = 0u64;
    for p in [0.0f32, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0] {
        let v = hist.get_percentile(p);
        assert!(v >= last, "percentile p={p} regressed: {v} < {last}");
        last = v;
    }
}

/// The relaxed pre-check around `fetch_max`/`fetch_min` must keep the exact
/// bounds correct when samples arrive out of order and when `reset()` races a
/// record: a stale read only widens the RMW, never corrupts the bound.
#[test]
fn test_record_precheck_preserves_exact_bounds() {
    let hist = LatencyHistogram::new();
    for &value in &[500u64, 1200, 250, 900, 1750, 3, 4000, 700] {
        hist.record(value);
    }
    assert_eq!(hist.get_exact_max(), 4000);
    assert_eq!(hist.get_exact_min(), 3);
    assert_eq!(hist.get_mean(), 1162);

    // A record racing `reset()` must leave a valid bound, never a torn mix.
    for _ in 0..64 {
        let hist = std::sync::Arc::new(LatencyHistogram::new());
        let writer = std::sync::Arc::clone(&hist);
        let resetter = std::sync::Arc::clone(&hist);
        std::thread::scope(|s| {
            s.spawn(move || {
                for value in 1u64..=512 {
                    writer.record(value);
                }
            });
            s.spawn(move || {
                for _ in 0..8 {
                    resetter.reset();
                }
            });
        });
        assert!(hist.get_exact_max() <= 512);
        let min = hist.get_exact_min();
        assert!(min == 0 || min <= 512, "min bound out of range: {min}");
    }
}

mod loglinear_properties {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        /// The reported sub-bin edge never undershoots a sample and keeps
        /// the relative error within the documented 12.5 % bound.
        #[test]
        fn relative_error_within_twelfth(value in 1u64..=(1u64 << 31)) {
            let edge = latency_bin_upper_edge(latency_bin_index(value));
            prop_assert!(edge >= value, "edge {edge} < sample {value}");
            // edge <= value * 9 / 8  ⇔  8·edge <= 9·value (integer, overflow-safe via u128).
            prop_assert!(
                (edge as u128) * 8 <= (value as u128) * 9,
                "relative error > 12.5%: edge {edge} vs sample {value}"
            );
        }

        /// Reachable log-region bins are mapped monotonically: a larger
        /// index never reports a smaller upper edge (clamp bins `0..8` are
        /// exact and below the first log bin).
        #[test]
        fn edges_are_monotone(i in (3 * SUB_COUNT)..LATENCY_BIN_COUNT, j in (3 * SUB_COUNT)..LATENCY_BIN_COUNT) {
            let (lo, hi) = if i <= j { (i, j) } else { (j, i) };
            prop_assert!(latency_bin_upper_edge(lo) <= latency_bin_upper_edge(hi));
            prop_assert!(
                latency_bin_upper_edge(SUB_COUNT - 1) <= latency_bin_upper_edge(3 * SUB_COUNT)
            );
        }
    }
}
