// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Unit tests for the polyphase interleave/deinterleave kernels.

use super::{deinterleave_x2, deinterleave_x4, reinterleave_x2, reinterleave_x4};

fn ramp(n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|i| (i as f32) * scale - 0.5).collect()
}

#[test]
fn x2_roundtrip_is_exact() {
    for n in [1usize, 3, 4, 7, 8, 9, 16, 31, 64, 127] {
        let interleaved = ramp(2 * n, 0.125);
        let mut p0 = vec![0.0f32; n];
        let mut p1 = vec![0.0f32; n];
        deinterleave_x2(&interleaved, &mut p0, &mut p1);
        let mut back = vec![0.0f32; 2 * n];
        reinterleave_x2(&p0, &p1, &mut back);
        assert_eq!(back, interleaved, "x2 roundtrip mismatch at n={n}");
    }
}

#[test]
fn x2_matches_scalar_layout() {
    for n in [1usize, 4, 8, 17, 64] {
        let interleaved = ramp(2 * n, 0.5);
        let mut p0 = vec![0.0f32; n];
        let mut p1 = vec![0.0f32; n];
        deinterleave_x2(&interleaved, &mut p0, &mut p1);
        for k in 0..n {
            assert_eq!(p0[k], interleaved[2 * k]);
            assert_eq!(p1[k], interleaved[2 * k + 1]);
        }
    }
}

#[test]
fn x4_roundtrip_is_exact() {
    for n in [1usize, 2, 4, 5, 8, 9, 16, 33, 64] {
        let interleaved = ramp(4 * n, 0.0625);
        let mut p0 = vec![0.0f32; n];
        let mut p1 = vec![0.0f32; n];
        let mut p2 = vec![0.0f32; n];
        let mut p3 = vec![0.0f32; n];
        deinterleave_x4(&interleaved, &mut p0, &mut p1, &mut p2, &mut p3);
        let mut back = vec![0.0f32; 4 * n];
        reinterleave_x4(&p0, &p1, &p2, &p3, &mut back);
        assert_eq!(back, interleaved, "x4 roundtrip mismatch at n={n}");
    }
}

#[test]
fn x4_matches_scalar_layout() {
    for n in [1usize, 2, 8, 13, 64] {
        let interleaved = ramp(4 * n, 0.25);
        let mut p = [
            vec![0.0f32; n],
            vec![0.0f32; n],
            vec![0.0f32; n],
            vec![0.0f32; n],
        ];
        let [p0, p1, p2, p3] = &mut p;
        deinterleave_x4(&interleaved, p0, p1, p2, p3);
        for k in 0..n {
            for phase in 0..4 {
                assert_eq!(p[phase][k], interleaved[4 * k + phase]);
            }
        }
    }
}

#[test]
fn short_outputs_are_clamped_not_panicking() {
    let interleaved = ramp(16, 0.1);
    let mut p0 = vec![0.0f32; 3];
    let mut p1 = vec![0.0f32; 5];
    deinterleave_x2(&interleaved, &mut p0, &mut p1);
    assert_eq!(p0.len(), 3);
    assert_eq!(
        p0,
        vec![interleaved[0], interleaved[2], interleaved[4]],
        "x2 must not write past the shortest phase plane"
    );

    let mut q = [
        vec![0.0f32; 2],
        vec![0.0f32; 2],
        vec![0.0f32; 2],
        vec![0.0f32; 2],
    ];
    let [q0, q1, q2, q3] = &mut q;
    deinterleave_x4(&interleaved, q0, q1, q2, q3);
    for phase in 0..4 {
        assert_eq!(
            q[phase],
            vec![interleaved[phase], interleaved[4 + phase]],
            "x4 must not write past the shortest phase plane"
        );
    }
}
