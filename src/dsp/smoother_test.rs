// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use super::*;

#[test]
fn test_smoother_convergence() {
    let mut smoother = ParamSmoother::new(0.0, 48000.0, 20.0);
    smoother.set_target(1.0);

    // Should converge gradually
    let mut last_val = 0.0;
    for _ in 0..1000 {
        let current = smoother.tick();
        assert!(current >= last_val);
        last_val = current;
    }

    assert!(last_val > 0.5); // At 1000 samples @ 48k with 20Hz (~20ms), should already be pretty far along
}

#[test]
fn test_smoother_snap() {
    let mut smoother = ParamSmoother::new(0.0, 48000.0, 20.0);
    smoother.set_target(1.0);
    smoother.snap_to_target();
    assert_eq!(smoother.tick(), 1.0);
}

#[test]
fn test_smoother_convergence_high_gain() {
    // Verify that for target = 3.98 (≈ +12dB), the smoother converges within ≤ 2400 samples at 48kHz (50ms).
    // Note: The 45Hz cutoff perfectly illustrates the benefit of the relative threshold,
    // since with a fixed threshold (1e-6) convergence would take 2581 samples (exceeding 2400),
    // while the relative threshold allows convergence in 2347 samples.
    let mut smoother = ParamSmoother::new(0.0, 48000.0, 45.0);
    smoother.set_target(3.98);

    let mut samples = 0;
    for _ in 0..5000 {
        let current = smoother.tick();
        samples += 1;
        if current == 3.98 {
            break;
        }
    }
    assert!(
        samples <= 2400,
        "Convergence took {} samples (expected <= 2400)",
        samples
    );
}

#[test]
fn test_smoother_denormal_prevention() {
    // Verify that for target = 0.0 and initial = 1e-20, tick() returns exactly 0.0 after ≤ 10 iterations.
    let mut smoother = ParamSmoother::new(1e-20, 48000.0, 20.0);
    smoother.set_target(0.0);

    let mut converged = false;
    for _ in 0..10 {
        if smoother.tick() == 0.0 {
            converged = true;
            break;
        }
    }
    assert!(converged, "Did not converge to 0.0 in 10 iterations");
}

#[test]
fn test_smoother_relative_threshold() {
    // Verify that target = 0.001 still converges correctly (no premature snap).
    let mut smoother = ParamSmoother::new(0.0, 48000.0, 20.0);
    smoother.set_target(0.001);

    // The first tick should not hit 0.001 immediately (premature snap).
    let val1 = smoother.tick();
    assert!(val1 > 0.0);
    assert!(val1 < 0.001);

    // Should eventually converge
    let mut converged = false;
    for _ in 0..5000 {
        if smoother.tick() == 0.001 {
            converged = true;
            break;
        }
    }
    assert!(converged, "Should converge to 0.001");
}

#[test]
fn test_smoother_rejects_non_finite_and_recovers() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut s = ParamSmoother::new(bad, 48000.0, 20.0);
        assert_eq!(s.current_value(), 0.0);
        assert_eq!(s.target_value(), 0.0);
        assert!(s.tick().is_finite());

        let mut s_alpha = ParamSmoother::new(1.0, bad, 20.0);
        assert_eq!(s_alpha.alpha(), 1.0);
        s_alpha.set_target(0.5);
        assert_eq!(s_alpha.tick(), 0.5);

        let mut s_cutoff = ParamSmoother::new(1.0, 48000.0, bad);
        assert_eq!(s_cutoff.alpha(), 1.0);
        assert!(s_cutoff.tick().is_finite());

        s.set_target(0.75);
        s.set(0.25);
        s.set_target(bad);
        s.set(bad);
        assert_eq!(s.target_value(), 0.75);
        assert_eq!(s.current_value(), 0.25);
        let ticked = s.tick();
        assert!(ticked.is_finite());
        assert!(ticked > 0.25 && ticked <= 0.75);
    }

    // Even if current were corrupted directly (in-crate whitebox test), tick() recovers cleanly.
    let mut corrupted = ParamSmoother::new(1.0, 48000.0, 20.0);
    corrupted.current = f64::NAN;
    let recovered = corrupted.tick();
    assert_eq!(recovered, 1.0);
    assert!(corrupted.current_value().is_finite());
}

#[test]
fn test_smoother_settles_bit_exact_for_all_supported_block_sizes() {
    // Reproduces the historical ULP stall: 20 Hz ramps in f32 could stop one
    // or more ULPs short of the target, keeping the slow scalar path active
    // forever and perpetuating the double-calibration bug.
    for &sample_rate in &[48_000.0_f32, 96_000.0_f32] {
        for &target in &[3.981_071_7_f32, 0.501_187_2_f32] {
            for &block in &[32usize, 64, 128, 256] {
                let mut smoother = ParamSmoother::new(1.0, sample_rate, 20.0);
                smoother.set_target(target);
                // A 20 Hz one-pole needs ~13.8 time constants to converge to the
                // 1e-6 relative tolerance. At 96 kHz a 32-sample block advances
                // only ~3.4e-4 of the time constant per block, so the theoretical
                // bound is ~296 blocks (measured 297-299); 48 kHz settles in <165.
                let max_blocks = if sample_rate >= 96_000.0 { 400 } else { 200 };

                let mut settled_block = None;
                for block_idx in 0..max_blocks {
                    let mut buf = vec![1.0_f32; block];
                    smoother.apply_block_mono(&mut buf);
                    if smoother.is_settled() {
                        settled_block = Some(block_idx + 1);
                        break;
                    }
                }

                assert!(
                    settled_block.is_some(),
                    "smoother did not settle: fs={sample_rate}, target={target}, block={block}"
                );
                assert_eq!(
                    smoother.peek(),
                    smoother.target_value(),
                    "settled value must be bit-identical to target: fs={sample_rate}, target={target}, block={block}"
                );
                if let Some(n) = settled_block {
                    assert!(
                        n < max_blocks,
                        "took {n} blocks to settle: fs={sample_rate}, target={target}, block={block}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_apply_block_matches_f64_analytic_ramp() {
    // Long-horizon reference: the per-sample gain written by `apply_block_*`
    // must equal the closed-form f64 ramp until the exact snap.
    let sample_rate = 48_000.0_f64;
    let cutoff = 20.0_f64;
    let alpha = 1.0 - (-2.0 * std::f64::consts::PI * cutoff / sample_rate).exp();
    let target = 0.501_187_23_f64;
    let start = 1.0_f64;

    let mut smoother = ParamSmoother::new(start as f32, sample_rate as f32, cutoff as f32);
    smoother.set_target(target as f32);

    let block = 256usize;
    let mut buf = vec![1.0_f32; block];
    smoother.apply_block_mono(&mut buf);

    let mut max_abs_err = 0.0_f64;
    let mut current = start;
    for (i, &sample) in buf.iter().enumerate() {
        current = alpha * target + (1.0 - alpha) * current;
        if (current - target).abs() <= 1e-6 * target.abs().max(1.0) {
            current = target;
        }
        max_abs_err = max_abs_err.max((f64::from(sample) - current).abs());
        if current == target {
            assert!(
                buf[i..]
                    .iter()
                    .all(|&v| (f64::from(v) - target).abs() <= 1e-7),
                "post-snap samples must stay at target"
            );
            break;
        }
    }

    // Measured: max_abs_err <= 1.2e-7 (f32 rounding of the analytic f64 gain).
    assert!(
        max_abs_err <= 1.2e-7,
        "max_abs_err={max_abs_err:e} exceeds the f32 rounding bound"
    );
}

#[test]
fn test_apply_block_stereo_uses_single_linked_gain() {
    let mut smoother = ParamSmoother::new(1.0, 48_000.0, 20.0);
    smoother.set_target(0.5);

    let mut left = vec![1.0_f32; 128];
    let mut right = vec![-0.25_f32; 128];
    smoother.apply_block_stereo(&mut left, &mut right);

    for (l, r) in left.iter().zip(right.iter()) {
        assert_eq!(*l, -*r * 4.0, "both channels must receive the same gain");
    }
    assert!(smoother.is_settled() || smoother.peek() < 1.0);
}
