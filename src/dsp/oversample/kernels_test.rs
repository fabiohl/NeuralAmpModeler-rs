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

/// Scalar reference for the `x4` deinterleave.
fn x4_scalar_layout(interleaved: &[f32], n: usize) -> [Vec<f32>; 4] {
    let mut planes = [
        vec![0.0f32; n],
        vec![0.0f32; n],
        vec![0.0f32; n],
        vec![0.0f32; n],
    ];
    for k in 0..n {
        for phase in 0..4 {
            planes[phase][k] = interleaved[4 * k + phase];
        }
    }
    planes
}

/// The vectorized `x4` body transposes 16 interleaved samples at a time, so
/// the scalar tail starts at the first frame count that is not a multiple of 4.
/// Every frame count in `0..=64` must reproduce the scalar layout bit for bit,
/// which pins both the vectorized body and the tail handover point.
#[test]
fn x4_matches_scalar_layout_for_every_tail_alignment() {
    for n in 0..=64usize {
        let interleaved = ramp(4 * n, 0.03125);
        let mut planes = [
            vec![0.0f32; n],
            vec![0.0f32; n],
            vec![0.0f32; n],
            vec![0.0f32; n],
        ];
        let [p0, p1, p2, p3] = &mut planes;
        deinterleave_x4(&interleaved, p0, p1, p2, p3);
        let expected = x4_scalar_layout(&interleaved, n);
        for phase in 0..4 {
            assert_eq!(
                planes[phase], expected[phase],
                "x4 phase {phase} mismatch at n={n}"
            );
        }
    }
}

/// The `x4` reinterleave is the exact inverse of the deinterleave: the
/// interleaved stream must be reproduced bit for bit, including for frame
/// counts that exercise the scalar tail.
#[test]
fn x4_reinterleave_is_bit_exact_inverse() {
    for n in 0..=64usize {
        let interleaved = ramp(4 * n, 0.03125);
        let expected = x4_scalar_layout(&interleaved, n);
        let mut back = vec![0.0f32; 4 * n];
        reinterleave_x4(
            &expected[0],
            &expected[1],
            &expected[2],
            &expected[3],
            &mut back,
        );
        assert_eq!(back, interleaved, "x4 reinterleave mismatch at n={n}");
    }
}

/// The vectorized body must be a pure permutation: the values it produces are
/// the same samples the scalar path would produce, so the bit pattern of every
/// sample must survive the roundtrip unchanged.
#[test]
fn x4_roundtrip_preserves_bit_patterns() {
    // Values whose bit patterns are distinct but numerically close, so an
    // accidental arithmetic step would change the bits without changing the
    // printed value.
    let special = [
        0.0f32,
        -0.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1.0,
        -1.0,
        f32::from_bits(0x7f80_0001),
        f32::from_bits(0xff80_0001),
    ];
    for n in 1..=16usize {
        let interleaved: Vec<f32> = (0..4 * n)
            .map(|i| special[i % special.len()] * (1.0 + i as f32))
            .collect();
        let mut planes = [
            vec![0.0f32; n],
            vec![0.0f32; n],
            vec![0.0f32; n],
            vec![0.0f32; n],
        ];
        let expected = x4_scalar_layout(&interleaved, n);
        {
            let [p0, p1, p2, p3] = &mut planes;
            deinterleave_x4(&interleaved, p0, p1, p2, p3);
        }
        for phase in 0..4 {
            let got_bits: Vec<u32> = planes[phase].iter().map(|v| v.to_bits()).collect();
            let want_bits: Vec<u32> = expected[phase].iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                got_bits, want_bits,
                "x4 phase {phase} bit mismatch at n={n}"
            );
        }
        let mut back = vec![0.0f32; 4 * n];
        reinterleave_x4(&planes[0], &planes[1], &planes[2], &planes[3], &mut back);
        let back_bits: Vec<u32> = back.iter().map(|v| v.to_bits()).collect();
        let want_bits: Vec<u32> = interleaved.iter().map(|v| v.to_bits()).collect();
        assert_eq!(back_bits, want_bits, "x4 roundtrip bits mismatch at n={n}");
    }
}

/// A phase plane shorter than the others must not be overrun: the `x4`
/// kernels clamp to the shortest plane, exactly like the `x2` pair.
#[test]
fn x4_clamps_to_the_shortest_plane() {
    let interleaved = ramp(4 * 16, 0.0625);
    let mut planes = [
        vec![0.0f32; 16],
        vec![0.0f32; 16],
        vec![0.0f32; 16],
        vec![0.0f32; 16],
    ];
    planes[2] = vec![0.0f32; 5];
    let [p0, p1, p2, p3] = &mut planes;
    deinterleave_x4(&interleaved, p0, p1, p2, p3);
    let expected = x4_scalar_layout(&interleaved, 5);
    assert_eq!(
        p0[..5],
        expected[0][..],
        "p0 must hold only the first 5 frames"
    );
    assert_eq!(
        p1[..5],
        expected[1][..],
        "p1 must hold only the first 5 frames"
    );
    assert_eq!(p2[..5], expected[2][..]);
    assert_eq!(p3[..5], expected[3][..]);
    // The untouched tail of the longer planes must be preserved.
    assert!(planes[0][5..].iter().all(|v| *v == 0.0));
    assert!(planes[1][5..].iter().all(|v| *v == 0.0));
    assert!(planes[3][5..].iter().all(|v| *v == 0.0));
}
