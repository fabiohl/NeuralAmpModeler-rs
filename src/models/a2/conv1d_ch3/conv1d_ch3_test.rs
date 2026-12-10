// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use crate::math::common::AlignedVec;
use crate::math::common::Avx2Math;
use crate::models::a2::A2_DILATIONS;
use crate::models::a2::conv1d_fallback::a2_conv1d_single_frame_fallback;
use crate::models::wavenet::conv1d_dyn::Conv1dDyn;

/// Output frame length required by `process_single_ch3_unrolled`: the legacy kernels
/// finalize with `_mm_storeu_ps`, storing a full XMM lane quad (4 floats) regardless of
/// `out_ch == 3` — 3 valid channels + 1 padding lane, matching the production contract
/// documented at `conv1d_ch3/simd.rs:31` (`CH_PAD = 4`).
const CH3_UNROLLED_OUT_LEN: usize = 4;

fn make_ch3_test_weights(kernel: usize, seed: u32) -> (AlignedVec<f32>, AlignedVec<f32>) {
    let in_ch = 3usize;
    let out_ch = 3usize;
    let num_blocks = 1; // out_ch.div_ceil(4) = 1 for CH=3
    let total_w = num_blocks * 4 * in_ch * kernel;
    let mut weights =
        AlignedVec::new(total_w, 0.0f32).expect("allocation should succeed for test-sized buffers");

    let mut state = seed;
    for i in 0..total_w {
        // Lane 3 stays 0 (CH=3 only has 3 output channels).
        if i % 4 == 3 {
            continue;
        }
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let v = ((state as f32) / (u32::MAX as f32)) * 0.5 - 0.25;
        weights[i] = v;
    }

    let mut bias =
        AlignedVec::new(out_ch, 0.0f32).expect("allocation should succeed for test-sized buffers");
    for i in 0..out_ch {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        bias[i] = ((state as f32) / (u32::MAX as f32)) * 0.2 - 0.1;
    }

    (weights, bias)
}

fn make_ch3_conv_dyn(
    weights: AlignedVec<f32>,
    bias: AlignedVec<f32>,
    do_bias: bool,
    dilation: usize,
    kernel: usize,
) -> Conv1dDyn {
    let in_ch = 3usize;
    let out_ch = 3usize;
    Conv1dDyn {
        weights,
        bias,
        do_bias,
        dilation,
        in_ch,
        out_ch,
        num_blocks: 1,
        interleave_width: 4,
        kernel,
    }
}

/// K=6 parity: unrolled CH=3 vs scalar fallback.
#[test]
fn test_ch3_unrolled_k6_parity() {
    let kernel = 6;
    let dilation = A2_DILATIONS[5]; // 101

    let (weights, bias) = make_ch3_test_weights(kernel, 42);

    let conv = make_ch3_conv_dyn(weights.clone(), bias.clone(), true, dilation, kernel);

    let buf_frames = kernel * dilation + 512;
    let layer_buffer = {
        let mut buf = vec![0.0f32; buf_frames * 3];
        let mut state = 99u32;
        for val in &mut buf {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *val = ((state as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
        }
        buf
    };

    let frame_idx = kernel * dilation + 64;

    let mut ch3_out = vec![0.0f32; CH3_UNROLLED_OUT_LEN];
    let mut scalar_out = vec![0.0f32; 3];

    // SAFETY: `layer_buffer` (buf_frames*3) covers `frame_idx`'s kernel*dilation lookback and
    // `ch3_out` has `CH3_UNROLLED_OUT_LEN` (4) elements for the full-XMM store; both outlive
    // the call.
    unsafe {
        conv.process_single_ch3_unrolled(&layer_buffer, &mut ch3_out, frame_idx, None);
    }

    a2_conv1d_single_frame_fallback(
        &weights,
        &bias,
        true,
        dilation,
        3,
        3,
        kernel,
        &layer_buffer,
        frame_idx,
        None,
        &mut scalar_out,
    );

    for c in 0..3 {
        let diff = (ch3_out[c] - scalar_out[c]).abs();
        assert!(
            diff < 1e-5,
            "K=6 channel {}: ch3_unrolled={}, scalar={}, diff={}",
            c,
            ch3_out[c],
            scalar_out[c],
            diff
        );
    }
}

/// K=15 parity: unrolled CH=3 vs scalar fallback.
#[test]
fn test_ch3_unrolled_k15_parity() {
    let kernel = 15;
    let dilation = A2_DILATIONS[15]; // 13

    let (weights, bias) = make_ch3_test_weights(kernel, 123);

    let conv = make_ch3_conv_dyn(weights.clone(), bias.clone(), true, dilation, kernel);

    let buf_frames = kernel * dilation + 512;
    let layer_buffer = {
        let mut buf = vec![0.0f32; buf_frames * 3];
        let mut state = 77u32;
        for val in &mut buf {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *val = ((state as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
        }
        buf
    };

    let frame_idx = kernel * dilation + 64;

    let mut ch3_out = vec![0.0f32; CH3_UNROLLED_OUT_LEN];
    let mut scalar_out = vec![0.0f32; 3];

    // SAFETY: `layer_buffer` (buf_frames*3) covers `frame_idx`'s kernel*dilation lookback and
    // `ch3_out` has `CH3_UNROLLED_OUT_LEN` (4) elements for the full-XMM store; both outlive
    // the call.
    unsafe {
        conv.process_single_ch3_unrolled(&layer_buffer, &mut ch3_out, frame_idx, None);
    }

    a2_conv1d_single_frame_fallback(
        &weights,
        &bias,
        true,
        dilation,
        3,
        3,
        kernel,
        &layer_buffer,
        frame_idx,
        None,
        &mut scalar_out,
    );

    for c in 0..3 {
        let diff = (ch3_out[c] - scalar_out[c]).abs();
        assert!(
            diff < 1e-5,
            "K=15 channel {}: ch3_unrolled={}, scalar={}, diff={}",
            c,
            ch3_out[c],
            scalar_out[c],
            diff
        );
    }
}

/// K=6 with mixin: unrolled CH=3 vs scalar fallback.
#[test]
fn test_ch3_unrolled_k6_with_mixin() {
    let kernel = 6;
    let dilation = A2_DILATIONS[3]; // 17

    let (weights, bias) = make_ch3_test_weights(kernel, 555);

    let conv = make_ch3_conv_dyn(weights.clone(), bias.clone(), true, dilation, kernel);

    let buf_frames = kernel * dilation + 512;
    let layer_buffer = {
        let mut buf = vec![0.0f32; buf_frames * 3];
        let mut state = 31u32;
        for val in &mut buf {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *val = ((state as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
        }
        buf
    };

    let mut state = 88u32;
    let mixin: Vec<f32> = (0..3)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state as f32) / (u32::MAX as f32)) * 2.0 - 1.0
        })
        .collect();

    let frame_idx = kernel * dilation + 64;

    let mut ch3_out = vec![0.0f32; CH3_UNROLLED_OUT_LEN];
    let mut scalar_out = vec![0.0f32; 3];

    // SAFETY: `layer_buffer` covers `frame_idx`'s kernel*dilation lookback, `ch3_out` has
    // `CH3_UNROLLED_OUT_LEN` (4) elements for the full-XMM store and `mixin` has 3 elements;
    // all outlive the call.
    unsafe {
        conv.process_single_ch3_unrolled(&layer_buffer, &mut ch3_out, frame_idx, Some(&mixin));
    }

    a2_conv1d_single_frame_fallback(
        &weights,
        &bias,
        true,
        dilation,
        3,
        3,
        kernel,
        &layer_buffer,
        frame_idx,
        Some(&mixin),
        &mut scalar_out,
    );

    for c in 0..3 {
        let diff = (ch3_out[c] - scalar_out[c]).abs();
        assert!(
            diff < 1e-5,
            "K=6+mixin channel {}: ch3_unrolled={}, scalar={}, diff={}",
            c,
            ch3_out[c],
            scalar_out[c],
            diff
        );
    }
}

/// K=15 with mixin: unrolled CH=3 vs scalar fallback.
#[test]
fn test_ch3_unrolled_k15_with_mixin() {
    let kernel = 15;
    let dilation = A2_DILATIONS[14]; // 1

    let (weights, bias) = make_ch3_test_weights(kernel, 777);

    let conv = make_ch3_conv_dyn(weights.clone(), bias.clone(), true, dilation, kernel);

    let buf_frames = kernel * dilation + 512;
    let layer_buffer = {
        let mut buf = vec![0.0f32; buf_frames * 3];
        let mut state = 13u32;
        for val in &mut buf {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *val = ((state as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
        }
        buf
    };

    let mut state = 99u32;
    let mixin: Vec<f32> = (0..3)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state as f32) / (u32::MAX as f32)) * 2.0 - 1.0
        })
        .collect();

    let frame_idx = kernel * dilation + 64;

    let mut ch3_out = vec![0.0f32; CH3_UNROLLED_OUT_LEN];
    let mut scalar_out = vec![0.0f32; 3];

    // SAFETY: `layer_buffer` covers `frame_idx`'s kernel*dilation lookback, `ch3_out` has
    // `CH3_UNROLLED_OUT_LEN` (4) elements for the full-XMM store and `mixin` has 3 elements;
    // all outlive the call.
    unsafe {
        conv.process_single_ch3_unrolled(&layer_buffer, &mut ch3_out, frame_idx, Some(&mixin));
    }

    a2_conv1d_single_frame_fallback(
        &weights,
        &bias,
        true,
        dilation,
        3,
        3,
        kernel,
        &layer_buffer,
        frame_idx,
        Some(&mixin),
        &mut scalar_out,
    );

    for c in 0..3 {
        let diff = (ch3_out[c] - scalar_out[c]).abs();
        assert!(
            diff < 1e-5,
            "K=15+mixin channel {}: ch3_unrolled={}, scalar={}, diff={}",
            c,
            ch3_out[c],
            scalar_out[c],
            diff
        );
    }
}

/// All K=6 dilations: unrolled CH=3 vs scalar fallback.
#[test]
fn test_ch3_unrolled_k6_all_dilations() {
    let kernel = 6;

    let dilation_set: Vec<usize> = A2_DILATIONS
        .iter()
        .filter(|&&d| {
            let idx = A2_DILATIONS.iter().position(|&x| x == d).unwrap();
            crate::models::a2::A2_KERNEL_SIZES[idx] == 6
        })
        .copied()
        .collect();

    let (weights, bias) = make_ch3_test_weights(kernel, 111);

    let buf_frames = 4096;
    let layer_buffer = {
        let mut buf = vec![0.0f32; buf_frames * 3];
        let mut state = 17u32;
        for val in &mut buf {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *val = ((state as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
        }
        buf
    };

    for &dilation in &dilation_set {
        let conv = make_ch3_conv_dyn(weights.clone(), bias.clone(), true, dilation, kernel);

        let frame_idx = 3500;

        let mut ch3_out = vec![0.0f32; CH3_UNROLLED_OUT_LEN];
        let mut scalar_out = vec![0.0f32; 3];

        // SAFETY: `layer_buffer` (4096*3) covers `frame_idx`'s kernel*dilation lookback and
        // `ch3_out` has `CH3_UNROLLED_OUT_LEN` (4) elements for the full-XMM store; both
        // outlive the call.
        unsafe {
            conv.process_single_ch3_unrolled(&layer_buffer, &mut ch3_out, frame_idx, None);
        }

        a2_conv1d_single_frame_fallback(
            &weights,
            &bias,
            true,
            dilation,
            3,
            3,
            kernel,
            &layer_buffer,
            frame_idx,
            None,
            &mut scalar_out,
        );

        for c in 0..3 {
            let diff = (ch3_out[c] - scalar_out[c]).abs();
            assert!(
                diff < 1e-5,
                "dilation={} channel {}: ch3_unrolled={}, scalar={}, diff={}",
                dilation,
                c,
                ch3_out[c],
                scalar_out[c],
                diff
            );
        }
    }
}

/// No bias: unrolled CH=3 vs scalar fallback.
#[test]
fn test_ch3_unrolled_k6_no_bias() {
    let kernel = 6;
    let dilation = A2_DILATIONS[7]; // 1

    let (weights, bias) = make_ch3_test_weights(kernel, 42);

    let conv = make_ch3_conv_dyn(weights.clone(), bias.clone(), false, dilation, kernel);

    let buf_frames = kernel * dilation + 512;
    let layer_buffer = {
        let mut buf = vec![0.0f32; buf_frames * 3];
        let mut state = 55u32;
        for val in &mut buf {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *val = ((state as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
        }
        buf
    };

    let frame_idx = kernel * dilation + 64;

    let mut ch3_out = vec![0.0f32; CH3_UNROLLED_OUT_LEN];
    let mut scalar_out = vec![0.0f32; 3];

    // SAFETY: `layer_buffer` (buf_frames*3) covers `frame_idx`'s kernel*dilation lookback and
    // `ch3_out` has `CH3_UNROLLED_OUT_LEN` (4) elements for the full-XMM store; both outlive
    // the call.
    unsafe {
        conv.process_single_ch3_unrolled(&layer_buffer, &mut ch3_out, frame_idx, None);
    }

    a2_conv1d_single_frame_fallback(
        &weights,
        &bias,
        false,
        dilation,
        3,
        3,
        kernel,
        &layer_buffer,
        frame_idx,
        None,
        &mut scalar_out,
    );

    for c in 0..3 {
        let diff = (ch3_out[c] - scalar_out[c]).abs();
        assert!(
            diff < 1e-5,
            "no_bias channel {}: ch3_unrolled={}, scalar={}, diff={}",
            c,
            ch3_out[c],
            scalar_out[c],
            diff
        );
    }
}

/// Consistency: independent runs produce identical results.
#[test]
fn test_ch3_unrolled_k6_deterministic() {
    let kernel = 6;
    let dilation = A2_DILATIONS[5];

    let (weights, bias) = make_ch3_test_weights(kernel, 123);

    let conv = make_ch3_conv_dyn(weights.clone(), bias.clone(), true, dilation, kernel);

    let buf_frames = kernel * dilation + 512;
    let layer_buffer = {
        let mut buf = vec![0.0f32; buf_frames * 3];
        let mut state = 44u32;
        for val in &mut buf {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *val = ((state as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
        }
        buf
    };

    let frame_idx = kernel * dilation + 64;

    let mut out1 = vec![0.0f32; CH3_UNROLLED_OUT_LEN];
    let mut out2 = vec![0.0f32; CH3_UNROLLED_OUT_LEN];

    // SAFETY: `out1`/`out2` each have `CH3_UNROLLED_OUT_LEN` (4) elements for the full-XMM
    // store and `layer_buffer` covers `frame_idx`'s kernel*dilation lookback; all outlive
    // the call.
    unsafe {
        conv.process_single_ch3_unrolled(&layer_buffer, &mut out1, frame_idx, None);
        conv.process_single_ch3_unrolled(&layer_buffer, &mut out2, frame_idx, None);
    }

    for c in 0..3 {
        assert_eq!(
            out1[c], out2[c],
            "deterministic failure: run1[{}]={} != run2[{}]={}",
            c, out1[c], c, out2[c]
        );
    }
}

/// Unrolled K=6 vs generic SIMD path: results must match within tolerance.
#[test]
fn test_ch3_unrolled_k6_vs_generic() {
    let kernel = 6;
    let dilation = A2_DILATIONS[5];

    let (weights, bias) = make_ch3_test_weights(kernel, 42);

    let conv = make_ch3_conv_dyn(weights.clone(), bias.clone(), true, dilation, kernel);

    let buf_frames = kernel * dilation + 512;
    let layer_buffer = {
        let mut buf = vec![0.0f32; buf_frames * 3];
        let mut state = 99u32;
        for val in &mut buf {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *val = ((state as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
        }
        buf
    };

    let frame_idx = kernel * dilation + 64;

    let mut ch3_out = vec![0.0f32; CH3_UNROLLED_OUT_LEN];
    let mut generic_out = vec![0.0f32; 3];

    // SAFETY: `ch3_out` has `CH3_UNROLLED_OUT_LEN` (4) elements for the full-XMM store,
    // `generic_out` has 3 elements (= out_ch, written lane-by-lane by the generic path) and
    // `layer_buffer` covers `frame_idx`'s kernel*dilation lookback; all outlive the call;
    // AVX2+FMA is guaranteed by `Avx2Math`.
    unsafe {
        conv.process_single_ch3_unrolled(&layer_buffer, &mut ch3_out, frame_idx, None);
        conv.process_single_frame::<Avx2Math>(&layer_buffer, &mut generic_out, frame_idx, None);
    }

    for c in 0..3 {
        let diff = (ch3_out[c] - generic_out[c]).abs();
        assert!(
            diff < 1e-5,
            "K=6 ch3 vs generic channel {}: ch3_unrolled={}, generic={}, diff={}",
            c,
            ch3_out[c],
            generic_out[c],
            diff
        );
    }
}

/// Unrolled K=15 vs generic SIMD path: results must match within tolerance.
#[test]
fn test_ch3_unrolled_k15_vs_generic() {
    let kernel = 15;
    let dilation = A2_DILATIONS[15];

    let (weights, bias) = make_ch3_test_weights(kernel, 123);

    let conv = make_ch3_conv_dyn(weights.clone(), bias.clone(), true, dilation, kernel);

    let buf_frames = kernel * dilation + 512;
    let layer_buffer = {
        let mut buf = vec![0.0f32; buf_frames * 3];
        let mut state = 77u32;
        for val in &mut buf {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *val = ((state as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
        }
        buf
    };

    let frame_idx = kernel * dilation + 64;

    let mut ch3_out = vec![0.0f32; CH3_UNROLLED_OUT_LEN];
    let mut generic_out = vec![0.0f32; 3];

    // SAFETY: `ch3_out` has `CH3_UNROLLED_OUT_LEN` (4) elements for the full-XMM store,
    // `generic_out` has 3 elements (= out_ch, written lane-by-lane by the generic path) and
    // `layer_buffer` covers `frame_idx`'s kernel*dilation lookback; all outlive the call;
    // AVX2+FMA is guaranteed by `Avx2Math`.
    unsafe {
        conv.process_single_ch3_unrolled(&layer_buffer, &mut ch3_out, frame_idx, None);
        conv.process_single_frame::<Avx2Math>(&layer_buffer, &mut generic_out, frame_idx, None);
    }

    for c in 0..3 {
        let diff = (ch3_out[c] - generic_out[c]).abs();
        assert!(
            diff < 1e-5,
            "K=15 ch3 vs generic channel {}: ch3_unrolled={}, generic={}, diff={}",
            c,
            ch3_out[c],
            generic_out[c],
            diff
        );
    }
}

// =============================================================================
// Tests for A2Conv1dCh3 (f32-native path) and layer_forward_ch3_block
// =============================================================================

use crate::models::a2::conv1d_ch3::{
    A2Conv1dCh3, conv1d_ch3_single_frame_ref, layer_forward_ch3_block,
    layer_forward_ch3_block_no_film, layer_forward_ch3_scalar_ref,
};
use crate::models::a2::film::{FiLMConfig, FiLMLayer, FilmBlock};

fn make_ch3_f32_weights(kernel: usize, seed: u32) -> (Vec<f32>, Vec<f32>) {
    let mut raw = vec![0.0f32; 3 * 3 * kernel];
    let mut bias = vec![0.0f32; 3];
    let mut state = seed;
    for v in raw.iter_mut() {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        *v = ((state as f32) / (u32::MAX as f32)) * 0.5 - 0.25;
    }
    for v in bias.iter_mut() {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        *v = ((state as f32) / (u32::MAX as f32)) * 0.2 - 0.1;
    }
    (raw, bias)
}

fn make_f32_layer_buffer(num_frames: usize, seed: u32) -> Vec<f32> {
    let mut buf = vec![0.0f32; num_frames * 3];
    let mut state = seed;
    for v in buf.iter_mut() {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        *v = ((state as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
    }
    buf
}

/// A2Conv1dCh3 K=6 vs scalar ref — pure f32, no f16 conversion.
#[test]
fn test_a2conv1dch3_k6_vs_scalar_ref() {
    let kernel = 6;
    let dilation = A2_DILATIONS[5];
    let (raw_w, bias) = make_ch3_f32_weights(kernel, 10);
    let conv = A2Conv1dCh3::new(&raw_w, 3, 3, kernel, dilation, &bias)
        .expect("construction should succeed for test-sized buffers");
    let buf_frames = kernel * dilation + 512;
    let layer_buffer = make_f32_layer_buffer(buf_frames, 99);
    let frame_idx = kernel * dilation + 64;

    let mut fast_out = [0.0f32; 4];
    let mut ref_out = [0.0f32; 4];
    // SAFETY: `layer_buffer` covers `frame_idx`'s kernel*dilation lookback, `fast_out` has 4 padded
    // lanes (>= out_ch 3); all outlive the call; AVX2+FMA is guaranteed by `#[target_feature]`.
    unsafe {
        super::conv1d_ch3_f32_dispatch(&conv, &layer_buffer, frame_idx, &mut fast_out);
    }
    conv1d_ch3_single_frame_ref(
        &conv.weights,
        &conv.bias,
        dilation,
        kernel,
        &layer_buffer,
        frame_idx,
        &mut ref_out,
    );
    for c in 0..3 {
        let d = (fast_out[c] - ref_out[c]).abs();
        assert!(
            d < 1e-6,
            "K=6 f32 ch[{}]: fast={} ref={} diff={}",
            c,
            fast_out[c],
            ref_out[c],
            d
        );
    }
}

/// A2Conv1dCh3 K=15 vs scalar ref.
#[test]
fn test_a2conv1dch3_k15_vs_scalar_ref() {
    let kernel = 15;
    let dilation = A2_DILATIONS[15];
    let (raw_w, bias) = make_ch3_f32_weights(kernel, 20);
    let conv = A2Conv1dCh3::new(&raw_w, 3, 3, kernel, dilation, &bias)
        .expect("construction should succeed for test-sized buffers");
    let buf_frames = kernel * dilation + 512;
    let layer_buffer = make_f32_layer_buffer(buf_frames, 77);
    let frame_idx = kernel * dilation + 64;

    let mut fast_out = [0.0f32; 4];
    let mut ref_out = [0.0f32; 4];
    // SAFETY: `layer_buffer` covers `frame_idx`'s kernel*dilation lookback, `fast_out` has 4 padded
    // lanes (>= out_ch 3); all outlive the call; AVX2+FMA is guaranteed by `#[target_feature]`.
    unsafe {
        super::conv1d_ch3_f32_dispatch(&conv, &layer_buffer, frame_idx, &mut fast_out);
    }
    conv1d_ch3_single_frame_ref(
        &conv.weights,
        &conv.bias,
        dilation,
        kernel,
        &layer_buffer,
        frame_idx,
        &mut ref_out,
    );
    for c in 0..3 {
        let d = (fast_out[c] - ref_out[c]).abs();
        assert!(
            d < 1e-6,
            "K=15 f32 ch[{}]: fast={} ref={} diff={}",
            c,
            fast_out[c],
            ref_out[c],
            d
        );
    }
}

/// A2Conv1dCh3 zero history → output equals bias only.
#[test]
fn test_a2conv1dch3_zero_history_gives_bias() {
    let kernel = 6;
    let dilation = 1;
    let raw_w = vec![0.0f32; 3 * 3 * kernel];
    let bias = vec![0.1f32, 0.2, 0.3];
    let conv = A2Conv1dCh3::new(&raw_w, 3, 3, kernel, dilation, &bias)
        .expect("construction should succeed for test-sized buffers");
    let layer_buffer = vec![0.0f32; (kernel + 4) * 3];
    let frame_idx = kernel;
    let mut out = [0.0f32; 4];
    // SAFETY: `layer_buffer` covers `frame_idx`'s kernel*dilation lookback, `out` has 4 padded
    // lanes (>= out_ch 3); all outlive the call; AVX2+FMA is guaranteed by `#[target_feature]`.
    unsafe {
        super::conv1d_ch3_f32_dispatch(&conv, &layer_buffer, frame_idx, &mut out);
    }
    for c in 0..3 {
        assert!(
            (out[c] - bias[c]).abs() < 1e-7,
            "bias ch[{}]: got {} expected {}",
            c,
            out[c],
            bias[c]
        );
    }
}

/// layer_forward_ch3_block K=6, 16 frames (even) — AVX2 pairs only, no tail.
#[test]
fn test_layer_fwd_ch3_k6_even_frames_parity() {
    const CH: usize = 3;
    let kernel = 6;
    let dilation = A2_DILATIONS[5];
    let num_frames = 16usize;
    let (raw_w, bias) = make_ch3_f32_weights(kernel, 30);
    let conv = A2Conv1dCh3::new(&raw_w, CH, CH, kernel, dilation, &bias)
        .expect("construction should succeed for test-sized buffers");
    let max_lookback = (kernel - 1) * dilation;
    let layer_buffer = make_f32_layer_buffer(max_lookback + num_frames + 8, 55);
    let frame_start = max_lookback;
    let mixin_w = [0.1f32, -0.2, 0.3];
    let l1x1_w: Vec<f32> = (0..CH * CH).map(|i| (i as f32 + 1.0) * 0.05).collect();
    let l1x1_b = [0.01f32, -0.01, 0.02];
    let input_cond: Vec<f32> = (0..num_frames)
        .map(|i| (i as f32 * 0.3).sin() * 0.5)
        .collect();
    let mut head_fast = vec![0.0f32; 256 * CH];
    let mut head_ref = vec![0.0f32; 256 * CH];
    let mut lin_fast = vec![0.0f32; num_frames * CH];
    let mut lin_ref = vec![0.0f32; num_frames * CH];
    let head_col = 8usize;
    let mut fb = FilmBlock::empty();
    // SAFETY: `layer_buffer`, `input_cond`, `head_fast` (256*CH), `lin_fast` (num_frames*CH),
    // `mixin_w`, `l1x1_w` and `l1x1_b` are sized to `layer_forward_ch3_block`'s contract and
    // outlive the call; AVX2+FMA is guaranteed by `#[target_feature]`.
    unsafe {
        layer_forward_ch3_block(
            &conv,
            &mixin_w,
            &l1x1_w,
            &l1x1_b,
            &mut fb,
            false,
            &layer_buffer,
            frame_start,
            num_frames,
            &input_cond,
            &mut head_fast,
            head_col,
            &mut lin_fast,
            true,
            false,
        );
    }
    layer_forward_ch3_scalar_ref(
        &conv.weights,
        &conv.bias,
        dilation,
        kernel,
        &mixin_w,
        &l1x1_w,
        &l1x1_b,
        &layer_buffer,
        frame_start,
        num_frames,
        &input_cond,
        &mut head_ref,
        head_col,
        &mut lin_ref,
        true,
        false,
    );
    for f in 0..num_frames {
        for c in 0..CH {
            let hd = (head_fast[(head_col + f) * CH + c] - head_ref[(head_col + f) * CH + c]).abs();
            assert!(
                hd < 1e-5,
                "head[f={} c={}]: fast={} ref={} diff={}",
                f,
                c,
                head_fast[(head_col + f) * CH + c],
                head_ref[(head_col + f) * CH + c],
                hd
            );
            let ld = (lin_fast[f * CH + c] - lin_ref[f * CH + c]).abs();
            assert!(
                ld < 1e-5,
                "lin[f={} c={}]: fast={} ref={} diff={}",
                f,
                c,
                lin_fast[f * CH + c],
                lin_ref[f * CH + c],
                ld
            );
        }
    }
}

/// layer_forward_ch3_block K=15, 17 frames (odd) — exercises scalar tail frame.
#[test]
fn test_layer_fwd_ch3_k15_odd_frames_parity() {
    const CH: usize = 3;
    let kernel = 15;
    let dilation = A2_DILATIONS[15];
    let num_frames = 17usize;
    let (raw_w, bias) = make_ch3_f32_weights(kernel, 40);
    let conv = A2Conv1dCh3::new(&raw_w, CH, CH, kernel, dilation, &bias)
        .expect("construction should succeed for test-sized buffers");
    let max_lookback = (kernel - 1) * dilation;
    let layer_buffer = make_f32_layer_buffer(max_lookback + num_frames + 8, 66);
    let frame_start = max_lookback;
    let mixin_w = [-0.1f32, 0.3, 0.2];
    let l1x1_w: Vec<f32> = (0..CH * CH).map(|i| (i as f32) * 0.1 - 0.4).collect();
    let l1x1_b = [0.05f32, 0.05, -0.05];
    let input_cond: Vec<f32> = (0..num_frames).map(|i| (i as f32).cos() * 0.4).collect();
    let mut head_fast = vec![0.0f32; 256 * CH];
    let mut head_ref = vec![0.0f32; 256 * CH];
    let mut lin_fast = vec![0.0f32; num_frames * CH];
    let mut lin_ref = vec![0.0f32; num_frames * CH];
    let head_col = 4usize;
    let mut fb = FilmBlock::empty();
    // SAFETY: `layer_buffer`, `input_cond`, `head_fast` (256*CH), `lin_fast` (num_frames*CH),
    // `mixin_w`, `l1x1_w` and `l1x1_b` are sized to `layer_forward_ch3_block`'s contract and
    // outlive the call; AVX2+FMA is guaranteed by `#[target_feature]`.
    unsafe {
        layer_forward_ch3_block(
            &conv,
            &mixin_w,
            &l1x1_w,
            &l1x1_b,
            &mut fb,
            false,
            &layer_buffer,
            frame_start,
            num_frames,
            &input_cond,
            &mut head_fast,
            head_col,
            &mut lin_fast,
            false,
            false,
        );
    }
    layer_forward_ch3_scalar_ref(
        &conv.weights,
        &conv.bias,
        dilation,
        kernel,
        &mixin_w,
        &l1x1_w,
        &l1x1_b,
        &layer_buffer,
        frame_start,
        num_frames,
        &input_cond,
        &mut head_ref,
        head_col,
        &mut lin_ref,
        false,
        false,
    );
    for f in 0..num_frames {
        for c in 0..CH {
            let hd = (head_fast[(head_col + f) * CH + c] - head_ref[(head_col + f) * CH + c]).abs();
            assert!(
                hd < 1e-5,
                "K15 head[f={} c={}]: fast={} ref={} diff={}",
                f,
                c,
                head_fast[(head_col + f) * CH + c],
                head_ref[(head_col + f) * CH + c],
                hd
            );
        }
    }
}

/// layer_forward_ch3_block is_last=true skips l1x1 (layer_in unchanged).
#[test]
fn test_layer_fwd_ch3_is_last_skips_l1x1() {
    const CH: usize = 3;
    let kernel = 6;
    let dilation = 1;
    let num_frames = 8;
    let (raw_w, bias) = make_ch3_f32_weights(kernel, 50);
    let conv = A2Conv1dCh3::new(&raw_w, CH, CH, kernel, dilation, &bias)
        .expect("construction should succeed for test-sized buffers");
    let max_lookback = (kernel - 1) * dilation;
    let layer_buffer = make_f32_layer_buffer(max_lookback + num_frames + 4, 11);
    let frame_start = max_lookback;
    let mixin_w = [0.1f32, 0.1, 0.1];
    let l1x1_w = vec![1.0f32; CH * CH];
    let l1x1_b = [0.5f32, 0.5, 0.5];
    let input_cond = vec![0.5f32; num_frames];
    let mut head = vec![0.0f32; 64 * CH];
    let mut lin = vec![99.0f32; num_frames * CH];
    let mut fb = FilmBlock::empty();
    // SAFETY: `layer_buffer`, `input_cond`, `head` (64*CH), `lin` (num_frames*CH), `mixin_w`,
    // `l1x1_w` and `l1x1_b` are sized to `layer_forward_ch3_block`'s contract and outlive the call;
    // AVX2+FMA is guaranteed by `#[target_feature]`.
    unsafe {
        layer_forward_ch3_block(
            &conv,
            &mixin_w,
            &l1x1_w,
            &l1x1_b,
            &mut fb,
            false,
            &layer_buffer,
            frame_start,
            num_frames,
            &input_cond,
            &mut head,
            0,
            &mut lin,
            true,
            true,
        );
    }
    for &v in &lin {
        assert!(
            (v - 99.0).abs() < 1e-7,
            "is_last=true: layer_in should be unchanged, got {}",
            v
        );
    }
}

/// layer_forward_ch3_block is_first=true assigns head (overwrites sentinel).
#[test]
fn test_layer_fwd_ch3_is_first_assigns_head() {
    const CH: usize = 3;
    let kernel = 6;
    let dilation = 1;
    let num_frames = 8;
    let (raw_w, bias) = make_ch3_f32_weights(kernel, 60);
    let conv = A2Conv1dCh3::new(&raw_w, CH, CH, kernel, dilation, &bias)
        .expect("construction should succeed for test-sized buffers");
    let max_lookback = (kernel - 1) * dilation;
    let layer_buffer = make_f32_layer_buffer(max_lookback + num_frames + 4, 22);
    let frame_start = max_lookback;
    let mixin_w = [0.2f32, -0.1, 0.3];
    let l1x1_w = vec![0.0f32; CH * CH];
    let l1x1_b = [0.0f32; CH];
    let input_cond = vec![0.5f32; num_frames];
    let mut head = vec![999.0f32; 64 * CH];
    let mut lin = vec![0.0f32; num_frames * CH];
    let mut fb = FilmBlock::empty();
    // SAFETY: `layer_buffer`, `input_cond`, `head` (64*CH), `lin` (num_frames*CH), `mixin_w`,
    // `l1x1_w` and `l1x1_b` are sized to `layer_forward_ch3_block`'s contract and outlive the call;
    // AVX2+FMA is guaranteed by `#[target_feature]`.
    unsafe {
        layer_forward_ch3_block(
            &conv,
            &mixin_w,
            &l1x1_w,
            &l1x1_b,
            &mut fb,
            false,
            &layer_buffer,
            frame_start,
            num_frames,
            &input_cond,
            &mut head,
            0,
            &mut lin,
            true,
            false,
        );
    }
    for f in 0..num_frames {
        for c in 0..CH {
            let v = head[f * CH + c];
            assert!(
                (v - 999.0).abs() > 1e-3,
                "is_first: head[f={} c={}]={} should differ from 999",
                f,
                c,
                v
            );
        }
    }
}

/// No-FiLM fast path is bit-exact vs the general CH=3 block kernel.
///
/// Covers the hoist optimization for even (AVX2 pairs only) and odd (scalar tail)
/// frame counts, plus first/middle/last layer tails.
#[test]
fn test_ch3_no_film_fast_path_bit_exact() {
    for (num_frames, is_first, is_last) in [
        (16usize, true, false),
        (16, false, false),
        (17, false, false),
        (8, false, true),
    ] {
        const CH: usize = 3;
        let kernel = 6;
        let dilation = A2_DILATIONS[5];
        let (raw_w, bias) = make_ch3_f32_weights(kernel, 31);
        let conv = A2Conv1dCh3::new(&raw_w, CH, CH, kernel, dilation, &bias)
            .expect("construction should succeed for test-sized buffers");
        let max_lookback = (kernel - 1) * dilation;
        let layer_buffer = make_f32_layer_buffer(max_lookback + num_frames + 8, 57);
        let frame_start = max_lookback;
        let mixin_w = [0.1f32, -0.2, 0.3];
        let l1x1_w: Vec<f32> = (0..CH * CH).map(|i| (i as f32 + 1.0) * 0.05).collect();
        let l1x1_b = [0.01f32, -0.01, 0.02];
        let input_cond: Vec<f32> = (0..num_frames)
            .map(|i| (i as f32 * 0.3).sin() * 0.5)
            .collect();
        let mut head_fast = vec![0.5f32; 256 * CH];
        let mut head_ref = head_fast.clone();
        let mut lin_fast = vec![0.25f32; num_frames * CH];
        let mut lin_ref = lin_fast.clone();
        let head_col = 8usize;
        let mut fb = FilmBlock::empty();
        // SAFETY: buffers sized to `layer_forward_ch3_block`'s contract and
        // outlive the call; AVX2+FMA is guaranteed by `#[target_feature]`.
        unsafe {
            layer_forward_ch3_block_no_film(
                &conv,
                &mixin_w,
                &l1x1_w,
                &l1x1_b,
                &layer_buffer,
                frame_start,
                num_frames,
                &input_cond,
                &mut head_fast,
                head_col,
                &mut lin_fast,
                is_first,
                is_last,
            );
            layer_forward_ch3_block(
                &conv,
                &mixin_w,
                &l1x1_w,
                &l1x1_b,
                &mut fb,
                false,
                &layer_buffer,
                frame_start,
                num_frames,
                &input_cond,
                &mut head_ref,
                head_col,
                &mut lin_ref,
                is_first,
                is_last,
            );
        }
        for i in 0..num_frames * CH {
            assert!(
                head_fast[head_col * CH + i] == head_ref[head_col * CH + i],
                "head[{i}] fast={} ref={} (nf={num_frames} first={is_first} last={is_last})",
                head_fast[head_col * CH + i],
                head_ref[head_col * CH + i]
            );
            assert!(
                lin_fast[i] == lin_ref[i],
                "layer_in[{i}] fast={} ref={} (nf={num_frames} first={is_first} last={is_last})",
                lin_fast[i],
                lin_ref[i]
            );
        }
    }
}

fn make_film_identity_3() -> FiLMLayer {
    let config = FiLMConfig {
        active: true,
        shift: true,
        groups: 1,
    };
    let weights = vec![0.0f32; 6];
    let mut bias = vec![0.0f32; 6];
    for slot in bias.iter_mut().take(3) {
        *slot = 1.0;
    }
    FiLMLayer::load(config, 1, 3, weights, bias)
        .expect("identity FiLM should load for test-sized buffers")
}

/// Active FiLM path stays on the general CH=3 kernel (mask != 0) and the
/// hoisted presence mask matches the `Option` discriminants.
#[test]
fn test_ch3_film_active_mask_matches_options() {
    const CH: usize = 3;
    let kernel = 6;
    let dilation = 1;
    let num_frames = 8;
    let (raw_w, bias) = make_ch3_f32_weights(kernel, 61);
    let conv = A2Conv1dCh3::new(&raw_w, CH, CH, kernel, dilation, &bias)
        .expect("construction should succeed for test-sized buffers");
    let max_lookback = (kernel - 1) * dilation;
    let layer_buffer = make_f32_layer_buffer(max_lookback + num_frames + 4, 23);
    let frame_start = max_lookback;
    let mixin_w = [0.2f32, -0.1, 0.3];
    let l1x1_w = vec![0.0f32; CH * CH];
    let l1x1_b = [0.0f32; CH];
    let input_cond = vec![0.5f32; num_frames];
    let mut head = vec![0.0f32; 64 * CH];
    let mut lin = vec![0.0f32; num_frames * CH];
    let film = make_film_identity_3();
    let mut film = film;
    let mut fb = FilmBlock {
        conv_pre_film: None,
        conv_post_film: None,
        input_mixin_pre_film: None,
        input_mixin_post_film: None,
        activation_pre_film: None,
        activation_post_film: Some(&mut film),
        layer1x1_post_film: None,
        head1x1_post_film: None,
    };
    assert_eq!(fb.active_mask(), 1 << 4);
    // SAFETY: buffers sized to `layer_forward_ch3_block`'s contract and
    // outlive the call; AVX2+FMA is guaranteed by `#[target_feature]`.
    unsafe {
        layer_forward_ch3_block(
            &conv,
            &mixin_w,
            &l1x1_w,
            &l1x1_b,
            &mut fb,
            false,
            &layer_buffer,
            frame_start,
            num_frames,
            &input_cond,
            &mut head,
            0,
            &mut lin,
            true,
            false,
        );
    }
    assert!(head.iter().any(|v| v.is_finite()));
}

/// A2Conv1dCh3 K=6 all A2 dilations — parity vs scalar ref.
#[test]
fn test_a2conv1dch3_k6_all_dilations() {
    let kernel = 6;
    let (raw_w, bias) = make_ch3_f32_weights(kernel, 70);
    let layer_buffer = make_f32_layer_buffer(4096, 88);

    for (idx, &ksize) in crate::models::a2::A2_KERNEL_SIZES.iter().enumerate() {
        if ksize != 6 {
            continue;
        }
        let dilation = A2_DILATIONS[idx];
        let conv = A2Conv1dCh3::new(&raw_w, 3, 3, kernel, dilation, &bias)
            .expect("construction should succeed for test-sized buffers");
        let frame_idx = 3500usize;
        let mut fast_out = [0.0f32; 4];
        let mut ref_out = [0.0f32; 4];
        // SAFETY: `layer_buffer` covers `frame_idx`'s kernel*dilation lookback, `fast_out` has 4
        // padded lanes (>= out_ch 3); all outlive the call; AVX2+FMA guaranteed by `#[target_feature]`.
        unsafe {
            super::conv1d_ch3_f32_dispatch(&conv, &layer_buffer, frame_idx, &mut fast_out);
        }
        conv1d_ch3_single_frame_ref(
            &conv.weights,
            &conv.bias,
            dilation,
            kernel,
            &layer_buffer,
            frame_idx,
            &mut ref_out,
        );
        for c in 0..3 {
            let d = (fast_out[c] - ref_out[c]).abs();
            assert!(
                d < 1e-6,
                "dilation={} ch[{}]: fast={} ref={} diff={}",
                dilation,
                c,
                fast_out[c],
                ref_out[c],
                d
            );
        }
    }
}

#[test]
fn test_ch3_precomputed_act_pre_film_parity_vs_scalar() {
    const CH: usize = 3;
    for kernel in [6usize, 15] {
        let dilation = if kernel == 6 { 17 } else { 13 };
        let (raw_w, bias) = make_ch3_f32_weights(kernel, 41 + kernel as u32);
        let conv = A2Conv1dCh3::new(&raw_w, CH, CH, kernel, dilation, &bias)
            .expect("construction should succeed");
        let max_lookback = (kernel - 1) * dilation;
        let mixin_w = [0.23f32, -0.17, 0.31];
        let l1x1_w: Vec<f32> = (0..CH * CH)
            .map(|i| ((i as f32) * 0.41).sin() * 0.2)
            .collect();
        let l1x1_b = [0.03f32, -0.02, 0.05];
        let scales = [1.35f32, 0.65, -0.8];
        let shifts = [0.12f32, -0.09, 0.04];

        for (num_frames, is_first, is_last) in [
            (1usize, true, false),
            (7, false, false),
            (17, true, false),
            (64, false, true),
        ] {
            let layer_buffer = make_f32_layer_buffer(max_lookback + num_frames + 4, 73);
            let frame_start = max_lookback;
            let input_cond: Vec<f32> = (0..num_frames)
                .map(|i| (i as f32 * 0.27).sin() * 0.7)
                .collect();

            let mut head_simd = vec![0.4f32; (num_frames + 8) * CH];
            let mut head_ref = head_simd.clone();
            let mut lin_simd = vec![-0.15f32; num_frames * CH];
            let mut lin_ref = lin_simd.clone();

            let mut film_simd = make_film_identity_3();
            film_simd
                .set_precomputed_modulation(&scales, &shifts)
                .unwrap();

            let mut fb_simd = FilmBlock {
                activation_pre_film: Some(&mut film_simd),
                ..FilmBlock::empty()
            };

            // SAFETY: buffers cover the layer contract for `frame_start` and `num_frames`.
            unsafe {
                layer_forward_ch3_block(
                    &conv,
                    &mixin_w,
                    &l1x1_w,
                    &l1x1_b,
                    &mut fb_simd,
                    false,
                    &layer_buffer,
                    frame_start,
                    num_frames,
                    &input_cond,
                    &mut head_simd,
                    3,
                    &mut lin_simd,
                    is_first,
                    is_last,
                );
            }

            // Pure scalar reference for conv + mixin + precomputed FiLM + LeakyReLU + head + l1x1.
            for (f, &cond_val) in input_cond.iter().enumerate().take(num_frames) {
                let mut z = [0.0f32; CH];
                conv1d_ch3_single_frame_ref(
                    &conv.weights,
                    &conv.bias,
                    dilation,
                    kernel,
                    &layer_buffer,
                    frame_start + f,
                    &mut z,
                );
                for c in 0..CH {
                    let mut v = (z[c] + mixin_w[c] * cond_val) * scales[c] + shifts[c];
                    if v < 0.0 {
                        v *= crate::models::a2::params::A2_LEAKY_SLOPE;
                    }
                    z[c] = v;
                }
                let h_off = (3 + f) * CH;
                if is_first {
                    head_ref[h_off..h_off + CH].copy_from_slice(&z);
                } else {
                    for c in 0..CH {
                        head_ref[h_off + c] += z[c];
                    }
                }
                if !is_last {
                    let l_off = f * CH;
                    for c in 0..CH {
                        let mut sum = l1x1_b[c];
                        for u in 0..CH {
                            sum += l1x1_w[u * CH + c] * z[u];
                        }
                        lin_ref[l_off + c] += sum;
                    }
                }
            }

            for i in 0..num_frames * CH {
                let h_diff = (head_simd[3 * CH + i] - head_ref[3 * CH + i]).abs();
                assert!(
                    h_diff < 1e-5,
                    "CH=3 precomputed FiLM head[{i}] k={kernel} nf={num_frames} diff={h_diff}"
                );
                let l_diff = (lin_simd[i] - lin_ref[i]).abs();
                assert!(
                    l_diff < 1e-5,
                    "CH=3 precomputed FiLM lin[{i}] k={kernel} nf={num_frames} diff={l_diff}"
                );
            }
        }
    }
}
