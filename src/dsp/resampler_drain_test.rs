// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Product tests for resampler output capacity guarantees and tail drainage (F02).

use super::*;

const DRAIN_RATE_PAIRS: &[(u32, u32)] = &[
    (48_000, 96_000),
    (48_000, 192_000),
    (96_000, 48_000),
    (44_100, 48_000),
];

fn make_stereo_signal(len: usize) -> (Vec<f32>, Vec<f32>) {
    let l: Vec<f32> = (0..len)
        .map(|i| ((i as f32 * 0.17).sin() + 0.3 * (i as f32 * 0.41).cos()) * 0.6)
        .collect();
    let r: Vec<f32> = (0..len)
        .map(|i| ((i as f32 * 0.23).cos() - 0.25 * (i as f32 * 0.37).sin()) * 0.6)
        .collect();
    (l, r)
}

fn assert_bit_identical(actual: &[f32], reference: &[f32], ctx: &str) {
    assert_eq!(
        actual.len(),
        reference.len(),
        "{ctx}: length mismatch (actual={}, reference={})",
        actual.len(),
        reference.len()
    );
    for (idx, (&a, &b)) in actual.iter().zip(reference.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{ctx}: bit mismatch at sample {idx}: actual={a} ({:#010x}) vs ref={b} ({:#010x})",
            a.to_bits(),
            b.to_bits()
        );
    }
}

fn reference_unbounded_stereo(
    in_rate: u32,
    out_rate: u32,
    in_l: &[f32],
    in_r: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let mut rs = NamResampler::new_simple_typed(in_rate, out_rate).expect("resampler");
    let max_out = in_l.len().saturating_mul(16).saturating_add(128);
    let mut out_l = vec![0.0f32; max_out];
    let mut out_r = vec![0.0f32; max_out];
    let progress = rs.process_input(in_l, in_r, &mut out_l, &mut out_r);
    assert_eq!(progress.samples_read, in_l.len());
    out_l.truncate(progress.samples_written);
    out_r.truncate(progress.samples_written);

    let mut tail_l = [0.0f32; 16];
    let mut tail_r = [0.0f32; 16];
    let tail = rs.process_input(&[], &[], &mut tail_l, &mut tail_r);
    assert_eq!(tail.samples_written, 0, "unbounded reference left tail");
    (out_l, out_r)
}

#[test]
fn test_resampler_cap1_stream_and_empty_drain_bit_identical() {
    let n_in = 64usize;
    let (in_l, in_r) = make_stereo_signal(n_in);

    for &(in_rate, out_rate) in DRAIN_RATE_PAIRS {
        let (ref_l, ref_r) = reference_unbounded_stereo(in_rate, out_rate, &in_l, &in_r);

        let mut rs = NamResampler::new_simple_typed(in_rate, out_rate).expect("resampler");
        let mut got_l = Vec::new();
        let mut got_r = Vec::new();
        let mut pos = 0usize;
        let max_iters = n_in * 16 + 128;
        let mut iters = 0usize;

        while pos < n_in {
            iters += 1;
            assert!(
                iters <= max_iters,
                "{in_rate}->{out_rate}: feed loop did not terminate"
            );
            let mut o_l = [0.0f32; 1];
            let mut o_r = [0.0f32; 1];
            let p = rs.process_input(&in_l[pos..], &in_r[pos..], &mut o_l, &mut o_r);
            assert!(p.samples_written <= 1);
            assert!(
                p.samples_read > 0 || p.samples_written > 0,
                "{in_rate}->{out_rate}: zero progress during feed"
            );
            got_l.extend_from_slice(&o_l[..p.samples_written]);
            got_r.extend_from_slice(&o_r[..p.samples_written]);
            pos += p.samples_read;
        }

        let mut drain_iters = 0usize;
        loop {
            drain_iters += 1;
            assert!(
                drain_iters <= 64,
                "{in_rate}->{out_rate}: drain loop did not terminate"
            );
            let mut o_l = [0.0f32; 1];
            let mut o_r = [0.0f32; 1];
            let p = rs.process_input(&[], &[], &mut o_l, &mut o_r);
            assert_eq!(p.samples_read, 0);
            if p.samples_written == 0 {
                break;
            }
            got_l.extend_from_slice(&o_l[..p.samples_written]);
            got_r.extend_from_slice(&o_r[..p.samples_written]);
        }

        // Repeated empty flush must stay at zero.
        let mut o_l = [0.0f32; 8];
        let mut o_r = [0.0f32; 8];
        assert_eq!(
            rs.process_input(&[], &[], &mut o_l, &mut o_r),
            ResamplerProgress::new(0, 0)
        );

        assert_bit_identical(&got_l, &ref_l, &format!("{in_rate}->{out_rate} L cap=1"));
        assert_bit_identical(&got_r, &ref_r, &format!("{in_rate}->{out_rate} R cap=1"));
    }
}

#[test]
fn test_resampler_min_output_samples_drains_pending_tail_and_resumes() {
    for &(in_rate, out_rate) in DRAIN_RATE_PAIRS {
        // Case 1: feed 1 input with output capacity 1, then drain in one call
        // sized strictly by `min_output_samples(0, in_rate, out_rate)`.
        let (in_l, in_r) = make_stereo_signal(1);
        let (ref_l, ref_r) = reference_unbounded_stereo(in_rate, out_rate, &in_l, &in_r);

        let mut rs = NamResampler::new_simple_typed(in_rate, out_rate).expect("resampler");
        let mut o1_l = [0.0f32; 1];
        let mut o1_r = [0.0f32; 1];
        let p1 = rs.process_input(&in_l, &in_r, &mut o1_l, &mut o1_r);
        assert_eq!(p1.samples_read, 1);
        assert_eq!(p1.samples_written, 1);

        let drain_cap = NamResampler::min_output_samples(0, in_rate, out_rate);
        let mut drain_l = vec![0.0f32; drain_cap];
        let mut drain_r = vec![0.0f32; drain_cap];
        let p_drain = rs.process_input(&[], &[], &mut drain_l, &mut drain_r);

        let mut leftover_l = [0.0f32; 16];
        let mut leftover_r = [0.0f32; 16];
        let p_leftover = rs.process_input(&[], &[], &mut leftover_l, &mut leftover_r);
        assert_eq!(
            p_leftover.samples_written, 0,
            "{in_rate}->{out_rate}: min_output_samples(0)={drain_cap} left {} undrained samples",
            p_leftover.samples_written
        );

        let mut combined_l = vec![o1_l[0]];
        let mut combined_r = vec![o1_r[0]];
        combined_l.extend_from_slice(&drain_l[..p_drain.samples_written]);
        combined_r.extend_from_slice(&drain_r[..p_drain.samples_written]);
        assert_bit_identical(
            &combined_l,
            &ref_l,
            &format!("{in_rate}->{out_rate} drain(0) L"),
        );
        assert_bit_identical(
            &combined_r,
            &ref_r,
            &format!("{in_rate}->{out_rate} drain(0) R"),
        );

        // Case 2: after feeding 1 input with capacity 1 (leaving pending tail),
        // feed `k` more inputs in a single call sized by `min_output_samples(k, ...)`.
        for &k in &[1usize, 17, 64] {
            let total_in = 1 + k;
            let (full_l, full_r) = make_stereo_signal(total_in);
            let (full_ref_l, full_ref_r) =
                reference_unbounded_stereo(in_rate, out_rate, &full_l, &full_r);

            let mut rs2 = NamResampler::new_simple_typed(in_rate, out_rate).expect("resampler");
            let mut head_l = [0.0f32; 1];
            let mut head_r = [0.0f32; 1];
            let p_head = rs2.process_input(&full_l[..1], &full_r[..1], &mut head_l, &mut head_r);
            assert_eq!(p_head.samples_read, 1);
            assert_eq!(p_head.samples_written, 1);

            let cap_k = NamResampler::min_output_samples(k, in_rate, out_rate);
            let mut tail_l = vec![0.0f32; cap_k];
            let mut tail_r = vec![0.0f32; cap_k];
            let p_tail = rs2.process_input(&full_l[1..], &full_r[1..], &mut tail_l, &mut tail_r);
            assert_eq!(
                p_tail.samples_read, k,
                "{in_rate}->{out_rate} k={k}: cap={cap_k} did not consume all inputs"
            );

            let mut rem_l = [0.0f32; 16];
            let mut rem_r = [0.0f32; 16];
            let p_rem = rs2.process_input(&[], &[], &mut rem_l, &mut rem_r);
            assert_eq!(
                p_rem.samples_written, 0,
                "{in_rate}->{out_rate} k={k}: cap={cap_k} left {} pending samples",
                p_rem.samples_written
            );

            let mut all_l = vec![head_l[0]];
            let mut all_r = vec![head_r[0]];
            all_l.extend_from_slice(&tail_l[..p_tail.samples_written]);
            all_r.extend_from_slice(&tail_r[..p_tail.samples_written]);
            assert_bit_identical(
                &all_l,
                &full_ref_l,
                &format!("{in_rate}->{out_rate} resume(k={k}) L"),
            );
            assert_bit_identical(
                &all_r,
                &full_ref_r,
                &format!("{in_rate}->{out_rate} resume(k={k}) R"),
            );
        }
    }
}

#[test]
fn test_resampler_drain_zero_output_cap_and_mono_parity() {
    let (in_l, _) = make_stereo_signal(32);
    for &(in_rate, out_rate) in DRAIN_RATE_PAIRS {
        let mut rs = NamResampler::new_simple_typed(in_rate, out_rate).expect("resampler");
        let mut empty_l: [f32; 0] = [];
        let mut empty_r: [f32; 0] = [];
        assert_eq!(
            rs.process_input_mono(&in_l, &mut empty_l, &mut empty_r),
            ResamplerProgress::new(0, 0)
        );

        let mut one_l = [0.0f32; 1];
        let mut one_r = [0.0f32; 1];
        let p = rs.process_input_mono(&in_l[..1], &mut one_l, &mut one_r);
        assert_eq!(p, ResamplerProgress::new(1, 1));
        assert_eq!(one_l[0].to_bits(), one_r[0].to_bits());

        let drain_cap = NamResampler::min_output_samples(0, in_rate, out_rate);
        let mut drain_l = vec![0.0f32; drain_cap];
        let mut drain_r = vec![0.0f32; drain_cap];
        let pd = rs.process_input_mono(&[], &mut drain_l, &mut drain_r);
        assert_eq!(pd.samples_read, 0);
        for i in 0..pd.samples_written {
            assert_eq!(drain_l[i].to_bits(), drain_r[i].to_bits());
        }

        let mut rem_l = [0.0f32; 16];
        let mut rem_r = [0.0f32; 16];
        assert_eq!(
            rs.process_input_mono(&[], &mut rem_l, &mut rem_r),
            ResamplerProgress::new(0, 0)
        );
    }
}
