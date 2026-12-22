// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use super::*;

/// Verifies that a 1D Convolution acting as an "Identity Kernel"
/// exactly reproduces the input at the output, without any modification.
///
/// The pedagogical importance of this is enormous: we use it to ensure that
/// the lowest-level SIMD primitives are not transposing, corrupting,
/// or dropping channels when accessing and storing values in memory (SoA/AoS).
#[test]
fn test_conv1d_identity_kernel() {
    // Create a 4x4 weight matrix (flattened to 16 floats).
    // By filling only the main diagonal with 1.0, we create an "Identity Kernel".
    let mut raw_weights = vec![0.0f32; 16];
    for i in 0..4 {
        raw_weights[i * 4 + i] = 1.0;
    }
    let mut weights =
        AlignedVec::new(16, 0.0f32).expect("allocation should succeed for test-sized buffers");
    crate::loader::dispatcher::wavenet::transpose_conv1d_interleaved_4wide(
        &raw_weights,
        &mut weights,
        4, // IN
        4, // OUT
        1, // K
    );

    // Instantiate 1D Convolution without bias and with dilation 1 (linear processing).
    let conv = Conv1d::<4, 4, 1> {
        weights,
        bias: AlignedVec::from_vec(vec![0.0; 4])
            .expect("allocation should succeed for test-sized buffers"),
        do_bias: false,
        dilation: 1,
    };

    // Simulate a layer buffer (input) with sequential values.
    let layer_buffer = vec![1.0, 2.0, 3.0, 4.0];
    let mut block = vec![0.0; 4];

    // Manually invoke the SIMD routine optimized for AVX2.
    // The unsafe block is necessary because we access hardware intrinsic primitives.
    // SAFETY: `layer_buffer`/`block` were allocated in this test with lengths matching
    // the kernel's contract (`IN` = `OUT` = 4, one frame at `buffer_start` 0), and
    // `Avx2Math` matches the CPU ISA of the `#[target_feature]` backend.
    unsafe {
        conv.process_block::<crate::math::common::Avx2Math>(&layer_buffer, &mut block, 0, 1);
    }

    // Since the kernel is identity, the output should be a bit-perfect copy of the input.
    assert_eq!(block, vec![1.0, 2.0, 3.0, 4.0]);
}

/// Verifies the *Bias* addition functionality in Conv1D.
///
/// A layer equipped with Identity matrix weights plus a constant bias
/// should merely translate the numeric axis of the processed values. This attests
/// to the correct use of FMA (Fused Multiply-Add) with the `do_bias` flag.
#[test]
fn test_conv1d_with_bias() {
    // Again, we use an identity kernel to isolate the Bias effect.
    let mut raw_weights = vec![0.0f32; 16];
    for i in 0..4 {
        raw_weights[i * 4 + i] = 1.0;
    }
    let mut weights =
        AlignedVec::new(16, 0.0f32).expect("allocation should succeed for test-sized buffers");
    crate::loader::dispatcher::wavenet::transpose_conv1d_interleaved_4wide(
        &raw_weights,
        &mut weights,
        4, // IN
        4, // OUT
        1, // K
    );

    // Configure the layer with Bias of 0.5 on all output channels.
    let conv = Conv1d::<4, 4, 1> {
        weights,
        bias: AlignedVec::from_vec(vec![0.5; 4])
            .expect("allocation should succeed for test-sized buffers"),
        do_bias: true, // Enable bias vector addition.
        dilation: 1,
    };

    let layer_buffer = vec![1.0, 2.0, 3.0, 4.0];
    let mut block = vec![0.0; 4];

    // The SIMD engine executes Fused Multiply-Add (FMA): (input * 1.0) + 0.5.
    // SAFETY: `layer_buffer`/`block` were allocated in this test with lengths matching
    // the kernel's contract (`IN` = `OUT` = 4, one frame at `buffer_start` 0), and
    // `Avx2Math` matches the CPU ISA of the `#[target_feature]` backend.
    unsafe {
        conv.process_block::<crate::math::common::Avx2Math>(&layer_buffer, &mut block, 0, 1);
    }

    // Verify that each element was correctly translated by the bias value.
    assert_eq!(block, vec![1.5, 2.5, 3.5, 4.5]);
}

/// Tests the central concept of WaveNet: Dilated Convolutions.
///
/// Dilation inserts deterministic spacing in the historical data sampling.
/// Here we validate whether the mathematical offset in `Conv1d` correctly accesses
/// the delayed frames (with `dilation: 2`). This means skipping adjacent samples
/// and jumping windows within the Ring Buffer. The success of this test ensures the
/// correct construction of the architecture's overall *Receptive Field*.
#[test]
fn test_conv1d_dilation() {
    // Configure unit weights (1.0) to sum all inputs directly.
    let raw_weights = vec![1.0f32; 2 * 3 * 2];
    let mut weights =
        AlignedVec::new(24, 0.0f32).expect("allocation should succeed for test-sized buffers");
    crate::loader::dispatcher::wavenet::transpose_conv1d_interleaved_4wide(
        &raw_weights,
        &mut weights,
        2, // IN
        2, // OUT
        3, // K
    );

    // Define dilation: 2. This will make the kernel "skip" one frame per tap.
    let conv = Conv1d::<2, 2, 3> {
        weights,
        bias: AlignedVec::from_vec(vec![0.0; 2])
            .expect("allocation should succeed for test-sized buffers"),
        do_bias: false,
        dilation: 2,
    };

    // Create a history of 6 frames (12 floats).
    // Layout: [F0, F1, F2, F3, F4, F5] -> [ (1,2), (10,20), (3,4), (30,40), (5,6), (0,0) ]
    let mut layer_buffer = vec![0.0; 6 * 2];
    layer_buffer[0] = 1.0;
    layer_buffer[1] = 2.0; // F0
    layer_buffer[2] = 10.0;
    layer_buffer[3] = 20.0; // F1 (Will be ignored by dilation 2)
    layer_buffer[4] = 3.0;
    layer_buffer[5] = 4.0; // F2
    layer_buffer[6] = 30.0;
    layer_buffer[7] = 40.0; // F3 (Will be ignored by dilation 2)
    layer_buffer[8] = 5.0;
    layer_buffer[9] = 6.0; // F4

    let mut block = vec![0.0; 2];

    // Process at frame index 4 (F4).
    // With K=3 and Dilation=2, the taps will be:
    // Tap 0: frame 4 - (2 * 2) = frame 0 -> [1.0, 2.0]
    // Tap 1: frame 4 - (2 * 1) = frame 2 -> [3.0, 4.0]
    // Tap 2: frame 4 - (2 * 0) = frame 4 -> [5.0, 6.0]
    // SAFETY: `layer_buffer` (6 frames × 2 channels) and `block` (2 channels) were
    // allocated in this test so the taps reachable at `frame_idx` 4 with K=3, dilation=2
    // stay in bounds, and `Avx2Math` matches the CPU ISA of the `#[target_feature]` backend.
    unsafe {
        conv.process_block::<crate::math::common::Avx2Math>(&layer_buffer, &mut block, 4, 1);
    }

    // Expected total sum: 1+2 + 3+4 + 5+6 = 21.0.
    assert_eq!(block[0], 21.0);
    assert_eq!(block[1], 21.0);
}

/// Ensures that giant weights (100.0) multiplied by silence inputs (0.0)
/// will stay absolutely at zero, proving that the multiplication loop does not
/// introduce digital noise (*spontaneous DC offset*).
/// Then, activates *bias* mid-execution to prove that the runtime
/// switch is respected by the DSP primitive.
#[test]
fn test_conv1d_zero_input() {
    // Extremely high weights to test if any residual noise is amplified.
    let raw_weights = vec![100.0f32; 2 * 3 * 2];
    let mut weights =
        AlignedVec::new(24, 0.0f32).expect("allocation should succeed for test-sized buffers");
    crate::loader::dispatcher::wavenet::transpose_conv1d_interleaved_4wide(
        &raw_weights,
        &mut weights,
        2, // IN
        2, // OUT
        3, // K
    );

    let mut conv = Conv1d::<2, 2, 3> {
        weights: weights.clone(),
        bias: AlignedVec::from_vec(vec![0.0; 2])
            .expect("allocation should succeed for test-sized buffers"),
        do_bias: false,
        dilation: 1,
    };

    // Buffer filled with zeros.
    let layer_buffer = vec![0.0; 4 * 2];
    let mut block = vec![0.0; 2];

    // First pass: Without bias, output should be absolute 0.0.
    // SAFETY: `layer_buffer` (4 frames × 2 channels) and `block` (2 channels) were
    // allocated in this test so the taps reachable at `frame_idx` 2 with K=3, dilation=1
    // stay in bounds, and `Avx2Math` matches the CPU ISA of the `#[target_feature]` backend.
    unsafe {
        conv.process_block::<crate::math::common::Avx2Math>(&layer_buffer, &mut block, 2, 1);
    }

    assert_eq!(block, vec![0.0, 0.0]);

    // Second pass: Activate bias. The output should reflect exactly the injected bias.
    conv.do_bias = true;
    conv.bias = AlignedVec::from_vec(vec![7.5, 8.5])
        .expect("allocation should succeed for test-sized buffers");

    // SAFETY: same buffers and bounds as the first pass; `Avx2Math` matches the CPU ISA.
    unsafe {
        conv.process_block::<crate::math::common::Avx2Math>(&layer_buffer, &mut block, 2, 1);
    }

    assert_eq!(block, vec![7.5, 8.5]);
}

/// Manual matrix cross-product test (Dot Product)
/// against an expected result pre-calculated by a scientist.
///
/// Provides absolute guarantee that the `process_block` routine optimized for
/// x86-64 hardware handles perfectly summations containing concurrent positive
/// and negative values and weights, validating the correctness of mathematical calculations.
#[test]
fn test_conv1d_known_output() {
    // Heterogeneous weight matrix to validate channel cross-product (Dot Product).
    // Structure: OUT=2, K=2, IN=2. Total 8 weights.
    let raw_weights = vec![
        0.5, 1.5, // out0, in0, k0 and k1
        1.0, 2.0, // out0, in1, k0 and k1
        -0.5, -1.5, // out1, in0, k0 and k1
        -1.0, -2.0, // out1, in1, k0 and k1
    ];
    let mut weights =
        AlignedVec::new(16, 0.0f32).expect("allocation should succeed for test-sized buffers");
    crate::loader::dispatcher::wavenet::transpose_conv1d_interleaved_4wide(
        &raw_weights,
        &mut weights,
        2, // IN
        2, // OUT
        2, // K
    );

    let conv = Conv1d::<2, 2, 2> {
        weights,
        bias: AlignedVec::from_vec(vec![1.0, -1.0])
            .expect("allocation should succeed for test-sized buffers"),
        do_bias: true,
        dilation: 1,
    };

    // Layer buffer with 2 frames: F0=(2.0, 3.0), F1=(4.0, 5.0).
    let layer_buffer = vec![2.0, 3.0, 4.0, 5.0];
    let mut block = vec![0.0; 2];

    // Process at frame index 1 (F1).
    // out0 = bias[0] + dot(F0, w[out0,k0]) + dot(F1, w[out0,k1])
    //      = 1.0 + (2*0.5 + 3*1.0) + (4*1.5 + 5*2.0) = 1.0 + 4.0 + 16.0 = 21.0
    // out1 = bias[1] + dot(F0, w[out1,k0]) + dot(F1, w[out1,k1])
    //      = -1.0 + (2*-0.5 + 3*-1.0) + (4*-1.5 + 5*-2.0) = -1.0 - 4.0 - 16.0 = -21.0
    // SAFETY: `layer_buffer` (2 frames × 2 channels) and `block` (2 channels) were
    // allocated in this test so the taps reachable at `frame_idx` 1 with K=2, dilation=1
    // stay in bounds, and `Avx2Math` matches the CPU ISA of the `#[target_feature]` backend.
    unsafe {
        conv.process_block::<crate::math::common::Avx2Math>(&layer_buffer, &mut block, 1, 1);
    }

    assert_eq!(block[0], 21.0);
    assert_eq!(block[1], -21.0);
}

#[test]
fn test_conv1d_ch8_wide_interleaving() {
    use crate::math::common::AlignedVec;

    const CH: usize = 8;
    const K: usize = 2;

    let mut raw = vec![0.0f32; CH * K * CH];

    for out_c in 0..CH {
        for k in 0..K {
            for in_c in 0..CH {
                let idx = (out_c * CH + in_c) * K + k;
                raw[idx] = (out_c + 1) as f32 * 0.5;
            }
        }
    }

    let mut weights = AlignedVec::new(CH * K * CH, 0.0f32)
        .expect("allocation should succeed for test-sized buffers");
    crate::loader::dispatcher::wavenet::layout::transpose_conv1d_interleaved_8wide(
        &raw,
        &mut weights,
        CH,
        CH,
        K,
    );

    let conv = Conv1d::<CH, CH, K> {
        weights: weights.clone(),
        bias: AlignedVec::from_vec(vec![0.1f32; CH])
            .expect("allocation should succeed for test-sized buffers"),
        do_bias: true,
        dilation: 1,
    };

    let mut layer_buffer = vec![0.0f32; CH * 10];
    layer_buffer.fill(1.0);

    let mut simd_out = vec![0.0f32; CH];
    // SAFETY: `layer_buffer` (`CH` × 10 frames) and `simd_out` (`CH`) were allocated in
    // this test so the K=2 taps at `frame_idx` 5 stay in bounds, and `Avx2Math` matches
    // the CPU ISA of the `#[target_feature]` backend.
    unsafe {
        conv.process_single_frame::<crate::math::common::Avx2Math>(&layer_buffer, &mut simd_out, 5);
    }

    let mut scalar_out = [0.0f32; CH];
    for (oc, s) in scalar_out.iter_mut().enumerate() {
        let mut sum = 0.1; // bias
        for k in 0..K {
            let offset = (k as isize) + 1 - (K as isize);
            let in_idx = ((5isize + offset) as usize) * CH;
            for ic in 0..CH {
                let w_idx = k * CH * CH + ic * CH + oc;
                sum += layer_buffer[in_idx + ic] * weights[w_idx];
            }
        }
        *s = sum;
    }

    for oc in 0..CH {
        let diff = (simd_out[oc] - scalar_out[oc]).abs();
        assert!(
            diff < 1e-5,
            "CH=8 ch{} mismatch: simd={}, scalar={}, diff={}",
            oc,
            simd_out[oc],
            scalar_out[oc],
            diff
        );
    }
}

#[test]
fn test_conv1d_ch16_wide_interleaving() {
    use crate::math::common::AlignedVec;

    const CH: usize = 16;
    const K: usize = 2;

    let mut raw = vec![0.0f32; CH * K * CH];

    for out_c in 0..CH {
        for k in 0..K {
            for in_c in 0..CH {
                let idx = (out_c * CH + in_c) * K + k;
                raw[idx] = (out_c + 1) as f32 * 0.5;
            }
        }
    }

    let mut weights = AlignedVec::new(CH * K * CH, 0.0f32)
        .expect("allocation should succeed for test-sized buffers");
    crate::loader::dispatcher::wavenet::layout::transpose_conv1d_interleaved_16wide(
        &raw,
        &mut weights,
        CH,
        CH,
        K,
    );

    let conv = Conv1d::<CH, CH, K> {
        weights: weights.clone(),
        bias: AlignedVec::from_vec(vec![0.1f32; CH])
            .expect("allocation should succeed for test-sized buffers"),
        do_bias: true,
        dilation: 1,
    };

    let mut layer_buffer = vec![0.0f32; CH * 10];
    layer_buffer.fill(1.0);

    let mut simd_out = vec![0.0f32; CH];
    // SAFETY: `layer_buffer` (`CH` × 10 frames) and `simd_out` (`CH`) were allocated in
    // this test so the K=2 taps at `frame_idx` 5 stay in bounds, and `Avx2Math` matches
    // the CPU ISA of the `#[target_feature]` backend.
    unsafe {
        conv.process_single_frame::<crate::math::common::Avx2Math>(&layer_buffer, &mut simd_out, 5);
    }

    let mut scalar_out = [0.0f32; CH];
    for (oc, s) in scalar_out.iter_mut().enumerate() {
        let mut sum = 0.1; // bias
        for k in 0..K {
            let offset = (k as isize) + 1 - (K as isize);
            let in_idx = ((5isize + offset) as usize) * CH;
            for ic in 0..CH {
                let w_idx = k * CH * CH + ic * CH + oc;
                sum += layer_buffer[in_idx + ic] * weights[w_idx];
            }
        }
        *s = sum;
    }

    for oc in 0..CH {
        let diff = (simd_out[oc] - scalar_out[oc]).abs();
        assert!(
            diff < 1e-5,
            "CH=16 ch{} mismatch: simd={}, scalar={}, diff={}",
            oc,
            simd_out[oc],
            scalar_out[oc],
            diff
        );
    }
}

#[test]
fn test_4wide_to_16wide_transpose_correctness() {
    use crate::math::common::AlignedVec;

    const CH: usize = 16;
    const K: usize = 2;

    let mut raw = vec![0.0f32; CH * K * CH];
    for out_c in 0..CH {
        for k in 0..K {
            for in_c in 0..CH {
                let idx = (out_c * CH + in_c) * K + k;
                raw[idx] = (out_c + 1) as f32 * 0.5 + (k as f32) * 0.1;
            }
        }
    }

    let padded_4 = (CH.div_ceil(4)) * 4 * CH * K;
    let mut weights_4wide = AlignedVec::new(padded_4, 0.0f32)
        .expect("allocation should succeed for test-sized buffers");
    crate::loader::dispatcher::wavenet::layout::transpose_conv1d_interleaved_4wide(
        &raw,
        &mut weights_4wide,
        CH,
        CH,
        K,
    );

    let mut weights_16wide_via_4to16 = AlignedVec::new(CH * K * CH, 0.0f32)
        .expect("allocation should succeed for test-sized buffers");
    crate::loader::dispatcher::wavenet::layout::transpose_4wide_to_16wide(
        &weights_4wide,
        &mut weights_16wide_via_4to16,
        CH,
        CH,
        K,
    );

    let mut weights_16wide_direct = AlignedVec::new(CH * K * CH, 0.0f32)
        .expect("allocation should succeed for test-sized buffers");
    crate::loader::dispatcher::wavenet::layout::transpose_conv1d_interleaved_16wide(
        &raw,
        &mut weights_16wide_direct,
        CH,
        CH,
        K,
    );

    for (i, (&a, &b)) in weights_16wide_via_4to16
        .iter()
        .zip(weights_16wide_direct.iter())
        .enumerate()
    {
        assert!(
            (a - b).abs() < 1e-6,
            "4wide→16wide vs direct→16wide mismatch at idx {i}: {a} vs {b}"
        );
    }
}

/// Verifies that `Conv1d::from_parts` rejects a weights buffer smaller
/// than the SIMD-padded total required by the interleaved layout.
/// This hardening protects against silent UB caused by out-of-bounds reads
/// in the SIMD convolution kernels.
#[test]
fn test_conv1d_from_parts_subdimensioned_weights() {
    use crate::loader::dispatcher::wavenet::layout::select_interleave_width;
    use crate::loader::dispatcher::wavenet::traits::ConvWeightsOutput;
    use crate::math::common::AlignedVec;

    const IN: usize = 4;
    const OUT: usize = 8;
    const K: usize = 2;
    let interleave_width = select_interleave_width(OUT);
    let num_blocks = OUT.div_ceil(interleave_width);
    let padded_total = num_blocks * interleave_width * IN * K;

    let undersized = padded_total / 2;
    let weights = AlignedVec::new(undersized, 0.0f32)
        .expect("allocation should succeed for test-sized buffers");
    let bias =
        AlignedVec::new(OUT, 0.0f32).expect("allocation should succeed for test-sized buffers");

    let err = match Conv1d::<IN, OUT, K>::from_parts(weights, bias, false, 1, IN, OUT, K) {
        Ok(_) => panic!("sub-dimensioned weights must be rejected"),
        Err(e) => e,
    };
    assert!(
        err.to_string().contains("weights buffer is too small"),
        "unexpected error: {err}"
    );
}

/// A3 / R-2 regression: the release-stable model-side builder
/// (`Conv1d::try_from_parts`) rejects non-SIMD-padded weight buffers for every
/// interleave width (16/8/4) and accepts the exact padded total. The check is
/// `anyhow::ensure!`, i.e. it stays compiled and enforced in release builds.
#[test]
fn test_conv1d_try_from_parts_rejects_unpadded_weights_all_widths() {
    use crate::loader::dispatcher::wavenet::layout::select_interleave_width;
    use crate::math::common::AlignedVec;

    fn run<const IN: usize, const OUT: usize, const K: usize>() {
        let width = select_interleave_width(OUT);
        let padded_total = OUT.div_ceil(width) * width * IN * K;
        // Raw row-major weight count with no SIMD tail padding.
        let natural_total = OUT * IN * K;

        let bias = AlignedVec::new(OUT, 0.0f32).expect("allocation should succeed in tests");

        // One element short of the padded total must be rejected.
        let short =
            AlignedVec::new(padded_total - 1, 0.0f32).expect("allocation should succeed in tests");
        let err = match Conv1d::<IN, OUT, K>::try_from_parts(short, bias.clone(), false, 1) {
            Ok(_) => panic!("sub-padded weights must be rejected"),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains("weights buffer is too small"),
            "unexpected error: {err}"
        );

        // Where SIMD padding is required (OUT not an exact multiple of the
        // block width), the natural unpadded buffer must also be rejected.
        if natural_total < padded_total {
            let natural =
                AlignedVec::new(natural_total, 0.0f32).expect("allocation should succeed in tests");
            let err = match Conv1d::<IN, OUT, K>::try_from_parts(natural, bias.clone(), false, 1) {
                Ok(_) => panic!("unpadded (natural-size) weights must be rejected"),
                Err(e) => e.to_string(),
            };
            assert!(
                err.contains("weights buffer is too small"),
                "unexpected error: {err}"
            );
        }

        // The exact padded total must be accepted.
        let padded =
            AlignedVec::new(padded_total, 0.0f32).expect("allocation should succeed in tests");
        let conv = Conv1d::<IN, OUT, K>::try_from_parts(padded, bias, false, 1)
            .expect("exact padded buffer must be accepted");
        assert_eq!(conv.weights.len(), padded_total);
    }

    run::<2, 12, 3>(); // OUT = 12 → interleave width 16 (padded from 12 to 16)
    run::<2, 8, 3>(); //  OUT = 8  → interleave width 8  (exact multiple)
    run::<2, 6, 3>(); //  OUT = 6  → interleave width 8  (padded from 6 to 8)
}

/// A4 / R-2 regression — release-stable clamp of the causal tap read.
///
/// A frame index below the warm-up threshold (`frame_idx < dilation*(K-1)`)
/// previously wrapped through `((frame_idx as isize) + offset) as usize` into a
/// huge offset, turning the `copy_nonoverlapping(layer_buffer.as_ptr().add(..))`
/// into an out-of-bounds read in release builds (UB). The kernel now clamps the
/// signed offset to 0 (F-01), reading the buffer start instead. This test must
/// run in release: with `debug_assert!`s active the debug tripwire fires first
/// (see `test_conv1d_warmup_underflow_debug_tripwire`).
#[cfg(not(debug_assertions))]
#[test]
fn test_conv1d_warmup_underflow_clamped_release() {
    use crate::math::common::Avx2Math;

    const IN: usize = 2;
    const OUT: usize = 4;
    const K: usize = 3;
    let dilation = 2usize; // warm-up threshold = dilation*(K-1) = 4

    // Weights padded for interleave width 4 (OUT = 4): num_blocks * 4 * IN * K.
    let weights = AlignedVec::new(4 * IN * K, 1.0f32).expect("allocation should succeed in tests");
    let bias = AlignedVec::new(OUT, 0.0f32).expect("allocation should succeed in tests");
    let conv = Conv1d::<IN, OUT, K>::try_from_parts(weights, bias, true, dilation)
        .expect("validated construction must succeed");

    // Frame index 0 is below the threshold (4); the buffer is sized beyond the
    // threshold so every clamped tap (all reading frame 0) stays in bounds.
    let layer_buffer = vec![1.0f32; 48 * IN];
    let mixin = vec![0.0f32; OUT];
    let mut block = [0.0f32; OUT];

    // SAFETY: `layer_buffer` (48 frames × IN), `block` (OUT) and `mixin` (OUT) are sized
    // per the kernel contract; `frame_idx` 0 deliberately violates the warm-up invariant to
    // exercise the release-stable clamp (F-01), and `Avx2Math` matches the CPU ISA of the
    // `#[target_feature]` backend.
    unsafe {
        conv.process_single_frame_with_mixin::<Avx2Math>(&layer_buffer, &mut block, 0, &mixin);
    }
    assert!(block.iter().all(|v| v.is_finite()));
}

/// A4 / R-2 regression — release-stable clamp on the dual-frame kernel (the main
/// static WaveNet hot path). Same violating-caller scenario as the single-frame
/// test: both frame indices sit below `dilation*(K-1)` and must read the buffer
/// start instead of wrapping through `as usize`.
#[cfg(not(debug_assertions))]
#[test]
fn test_conv1d_dual_warmup_underflow_clamped_release() {
    use crate::math::common::Avx2Math;

    const IN: usize = 2;
    const OUT: usize = 4;
    const K: usize = 3;
    let dilation = 2usize; // warm-up threshold = dilation*(K-1) = 4

    let weights = AlignedVec::new(4 * IN * K, 1.0f32).expect("allocation should succeed in tests");
    let bias = AlignedVec::new(OUT, 0.0f32).expect("allocation should succeed in tests");
    let conv = Conv1d::<IN, OUT, K>::try_from_parts(weights, bias, true, dilation)
        .expect("validated construction must succeed");

    let layer_buffer = vec![1.0f32; 48 * IN];
    let mixin_f0 = vec![0.0f32; OUT];
    let mixin_f1 = vec![0.0f32; OUT];
    let mut out_f0 = [0.0f32; OUT];
    let mut out_f1 = [0.0f32; OUT];

    // SAFETY: buffers sized per the kernel contract; `frame_idx` 0/1 deliberately violate
    // the warm-up threshold (4) to exercise the release-stable clamp (F-01), and `Avx2Math`
    // matches the CPU ISA of the `#[target_feature]` backend.
    unsafe {
        conv.process_dual_frame_with_mixin::<Avx2Math>(
            &layer_buffer,
            &mut out_f0,
            &mut out_f1,
            0,
            1,
            &mixin_f0,
            &mixin_f1,
        );
    }
    assert!(out_f0.iter().all(|v| v.is_finite()));
    assert!(out_f1.iter().all(|v| v.is_finite()));
}

/// A4 / R-2 — debug tripwire: the `debug_assert!` still fires when the warm-up
/// invariant is violated in debug builds. In release the same violation is
/// handled by the F-01 clamp (see the `_release` tests above), so the contract
/// is signaled in debug and structurally safe in release.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "frame_idx 0 must be >= dilation*K_minus_1 = 4")]
fn test_conv1d_warmup_underflow_debug_tripwire() {
    use crate::math::common::Avx2Math;

    const IN: usize = 2;
    const OUT: usize = 4;
    const K: usize = 3;

    let weights = AlignedVec::new(4 * IN * K, 1.0f32).expect("allocation should succeed in tests");
    let bias = AlignedVec::new(OUT, 0.0f32).expect("allocation should succeed in tests");
    let conv = Conv1d::<IN, OUT, K>::try_from_parts(weights, bias, true, 2)
        .expect("validated construction must succeed");

    let layer_buffer = vec![1.0f32; 48 * IN];
    let mixin = vec![0.0f32; OUT];
    let mut block = [0.0f32; OUT];
    // SAFETY: buffers sized per the kernel contract; `frame_idx` 0 violates the warm-up
    // threshold (4) on purpose — the `debug_assert!` tripwire must fire.
    unsafe {
        conv.process_single_frame_with_mixin::<Avx2Math>(&layer_buffer, &mut block, 0, &mixin);
    }
}

/// A4 / R-2 — dual-frame debug tripwire (see single-frame variant above).
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "must be >= dilation*K_minus_1")]
fn test_conv1d_dual_warmup_underflow_debug_tripwire() {
    use crate::math::common::Avx2Math;

    const IN: usize = 2;
    const OUT: usize = 4;
    const K: usize = 3;

    let weights = AlignedVec::new(4 * IN * K, 1.0f32).expect("allocation should succeed in tests");
    let bias = AlignedVec::new(OUT, 0.0f32).expect("allocation should succeed in tests");
    let conv = Conv1d::<IN, OUT, K>::try_from_parts(weights, bias, true, 2)
        .expect("validated construction must succeed");

    let layer_buffer = vec![1.0f32; 48 * IN];
    let mixin_f0 = vec![0.0f32; OUT];
    let mixin_f1 = vec![0.0f32; OUT];
    let mut out_f0 = [0.0f32; OUT];
    let mut out_f1 = [0.0f32; OUT];
    // SAFETY: buffers sized per the kernel contract; `frame_idx` 0/1 violate the warm-up
    // threshold (4) on purpose — the `debug_assert!` tripwire must fire.
    unsafe {
        conv.process_dual_frame_with_mixin::<Avx2Math>(
            &layer_buffer,
            &mut out_f0,
            &mut out_f1,
            0,
            1,
            &mixin_f0,
            &mixin_f1,
        );
    }
}

/// F-PERF-02 / CH=6 — the `BossWN-lite` Array 2 path (`CH=6`) now runs one
/// 8-wide interleaved block per frame instead of two 4-wide SSE passes. This
/// pins the two invariants that make the padded block safe:
///
/// 1. the padded weight lanes 6-7 are zero for every `[k][in_c]` group, and
/// 2. the kernel never writes those lanes past `OUT` (the output frame keeps
///    exactly `OUT` values).
///
/// The numeric result is cross-checked against an f64 scalar accumulation of
/// the same weights and the causal taps used by the kernel.
#[test]
fn test_conv1d_ch6_interleave8_padding_is_zero_and_numerically_exact() {
    use crate::loader::dispatcher::wavenet::layout::{
        select_interleave_width, transpose_conv1d_interleaved_8wide,
    };
    use crate::math::common::Avx2Math;

    const IN: usize = 6;
    const OUT: usize = 6;
    const K: usize = 3;
    let dilation = 2usize;

    assert_eq!(
        select_interleave_width(OUT),
        8,
        "CH=6 must select the 8-wide interleaved kernel"
    );

    // Heterogeneous row-major weights so every (out_c, k, in_c) lane matters.
    let raw: Vec<f32> = (0..OUT * IN * K)
        .map(|i| ((i as f32) * 0.25 - 1.5).sin())
        .collect();
    let padded_total = OUT.div_ceil(8) * 8 * IN * K;
    let mut weights =
        AlignedVec::new(padded_total, 0.0f32).expect("allocation should succeed in tests");
    transpose_conv1d_interleaved_8wide(&raw, &mut weights, IN, OUT, K);

    // 1. Padding lanes (6, 7) of the single 8-wide block must be +0.0.
    for k in 0..K {
        for in_c in 0..IN {
            let base = k * IN * 8 + in_c * 8;
            assert_eq!(weights[base + 6], 0.0, "pad lane 6 must be zero (k={k})");
            assert_eq!(weights[base + 7], 0.0, "pad lane 7 must be zero (k={k})");
        }
    }

    let bias = AlignedVec::from_vec(vec![0.125; OUT]).expect("allocation should succeed in tests");
    let conv = Conv1d::<IN, OUT, K>::try_from_parts(weights, bias, true, dilation)
        .expect("padded CH=6 weights must be accepted");

    let frames = 8usize;
    let layer_buffer: Vec<f32> = (0..frames * IN)
        .map(|i| ((i as f32) * 0.37 - 0.5).cos())
        .collect();
    let mixin = vec![0.01f32; OUT];
    let mut out_frame = [f32::NAN; OUT];
    let frame_idx = dilation * (K - 1) + 1;

    // SAFETY: `layer_buffer` covers every causal tap of `frame_idx`, `out_frame`
    // and `mixin` are `OUT` wide, and `Avx2Math` matches the x86-64-v3 contract.
    unsafe {
        conv.process_single_frame_with_mixin::<Avx2Math>(
            &layer_buffer,
            &mut out_frame,
            frame_idx,
            &mixin,
        );
    }

    // f64 oracle over the row-major weights and the same taps.
    let mut expected = [0.0f64; OUT];
    for (out_c, slot) in expected.iter_mut().enumerate() {
        let mut acc = 0.125f64;
        for k in 0..K {
            let tap_frame = frame_idx - dilation * (K - 1 - k);
            for in_c in 0..IN {
                let w = raw[(out_c * IN + in_c) * K + k] as f64;
                acc += w * layer_buffer[tap_frame * IN + in_c] as f64;
            }
        }
        // The kernel initialises its accumulator with `bias + mixin` before the FMA chain.
        *slot = acc + 0.01f64;
    }

    for (c, (&got, &want)) in out_frame.iter().zip(expected.iter()).enumerate() {
        assert!(
            (got as f64 - want).abs() < 1e-5,
            "CH=6 lane {c}: 8-wide kernel {got} vs f64 oracle {want}"
        );
    }
}
