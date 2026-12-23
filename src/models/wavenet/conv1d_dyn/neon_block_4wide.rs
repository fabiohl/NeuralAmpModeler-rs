// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use super::Conv1dDyn;
use core::arch::aarch64::{
    float32x2_t, float32x4_t, vfma_f32, vfma_lane_f32, vfma_laneq_f32, vfmaq_f32, vfmaq_lane_f32,
    vfmaq_laneq_f32, vget_low_f32, vld1_dup_f32, vld1_f32, vld1q_dup_f32, vld1q_f32, vst1_f32,
    vst1_lane_f32, vst1q_f32, vst1q_lane_f32,
};

#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_bias_4(bias: *const f32, out_c: usize, out_ch: usize) -> float32x4_t {
    if out_c + 4 <= out_ch {
        // SAFETY: caller guarantees `bias` covers `out_ch` floats and `out_c + 4 <= out_ch`.
        unsafe { vld1q_f32(bias.add(out_c)) }
    } else {
        let mut b = [0.0f32; 4];
        let rem = out_ch.saturating_sub(out_c).min(4);
        for (i, slot) in b.iter_mut().enumerate().take(rem) {
            // SAFETY: `out_c + i < out_ch`, within `bias`.
            *slot = unsafe { *bias.add(out_c + i) };
        }
        // SAFETY: `b` is a live 4-element local array.
        unsafe { vld1q_f32(b.as_ptr()) }
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn store_lanes_4(dst: *mut f32, v: float32x4_t, w: usize) {
    // SAFETY: caller guarantees `dst` is valid for writing `w` floats (`w <= 4`).
    unsafe {
        match w {
            4 => vst1q_f32(dst, v),
            3 => {
                vst1_f32(dst, vget_low_f32(v));
                vst1q_lane_f32::<2>(dst.add(2), v);
            }
            2 => vst1_f32(dst, vget_low_f32(v)),
            1 => vst1q_lane_f32::<0>(dst, v),
            _ => {}
        }
    }
}

/// Dispatches `process_block_no_mixin_4wide` to register-tuned NEON tiles:
/// - `num_blocks == 3` with `out_ch <= 10` (e.g. CH=10 switch pedal): 3-block x T=6 with
///   64-bit `float32x2_t` (`fmla.2s`, 2/cycle on Cortex-A72) for block 2 (27 V regs).
/// - `num_blocks == 3` with `out_ch` in `11..=12`: 3-block x T=6 wide (27 V regs).
/// - Even pairs of blocks (e.g. CH 5..=8, CH 13..=16): 2-block x T=8 (26 V regs).
/// - Single block (CH 1..=4, or odd remainder block >= 5): 1-block x T=8 (17 V regs, with fast `in_ch == 3` load).
#[target_feature(enable = "neon")]
pub(super) unsafe fn process_block_no_mixin_4wide_neon(
    conv: &Conv1dDyn,
    layer_buffer: &[f32],
    z_out: &mut [f32],
    frame_start: usize,
    num_frames: usize,
) {
    let in_ch = conv.in_ch;
    let out_ch = conv.out_ch;
    let kernel = conv.kernel;
    let d = conv.dilation as isize;
    let num_blocks = out_ch.div_ceil(4);
    let w_stride = kernel * in_ch * 4;
    let k_stride = in_ch * 4;
    let buf = layer_buffer.as_ptr();
    let w_base = conv.weights.as_ptr();
    let bias = conv.bias.as_ptr();
    let z_ptr = z_out.as_mut_ptr();

    // SAFETY: caller preconditions guarantee `weights`, `bias`, `layer_buffer`, and `z_out`
    // cover all block/tap/frame extents indexed by the tile helpers below.
    unsafe {
        if num_blocks == 3 {
            if out_ch <= 10 {
                tile_3blocks_t6_narrow(
                    buf,
                    w_base,
                    bias,
                    z_ptr,
                    in_ch,
                    out_ch,
                    kernel,
                    d,
                    w_stride,
                    k_stride,
                    frame_start,
                    num_frames,
                );
            } else {
                tile_3blocks_t6_wide(
                    buf,
                    w_base,
                    bias,
                    z_ptr,
                    in_ch,
                    out_ch,
                    kernel,
                    d,
                    w_stride,
                    k_stride,
                    frame_start,
                    num_frames,
                );
            }
            return;
        }

        let mut b = 0usize;
        while b + 2 <= num_blocks {
            tile_2blocks_t8(
                buf,
                w_base,
                bias,
                z_ptr,
                b,
                in_ch,
                out_ch,
                kernel,
                d,
                w_stride,
                k_stride,
                frame_start,
                num_frames,
            );
            b += 2;
        }
        if b < num_blocks {
            tile_1block_t8(
                buf,
                w_base,
                bias,
                z_ptr,
                b,
                in_ch,
                out_ch,
                kernel,
                d,
                w_stride,
                k_stride,
                frame_start,
                num_frames,
            );
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_bias_2(bias: *const f32, out_c: usize, out_ch: usize) -> float32x2_t {
    if out_c + 2 <= out_ch {
        // SAFETY: caller guarantees `bias` covers `out_ch` floats and `out_c + 2 <= out_ch`.
        unsafe { vld1_f32(bias.add(out_c)) }
    } else {
        let b = [
            if out_c < out_ch {
                // SAFETY: `out_c < out_ch`, within `bias`.
                unsafe { *bias.add(out_c) }
            } else {
                0.0
            },
            0.0,
        ];
        // SAFETY: `b` is a live 2-element local array.
        unsafe { vld1_f32(b.as_ptr()) }
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn store_lanes_2(dst: *mut f32, v: float32x2_t, w: usize) {
    // SAFETY: caller guarantees `dst` is valid for writing `w` floats (`w <= 2`).
    unsafe {
        if w >= 2 {
            vst1_f32(dst, v);
        } else if w == 1 {
            vst1_lane_f32::<0>(dst, v);
        }
    }
}

/// 3-block x T=6 NEON conv kernel for `out_ch` in `9..=10`: uses 64-bit `float32x2_t`
/// (`fmla.2s`, 2/cycle throughput on Cortex-A72) and half-width `vld1_f32` weight loads
/// for block 2, with a straight-line `in_ch == 10` inner path and T=4 remainder so
/// 64-frame chunks execute as `10 * T=6 + 1 * T=4` with zero scalar-frame tail.
#[expect(
    clippy::too_many_arguments,
    reason = "NEON micro-kernel taking raw pointers and validated strides to avoid struct indirection"
)]
#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn tile_3blocks_t6_narrow(
    buf: *const f32,
    w_base: *const f32,
    bias: *const f32,
    z_ptr: *mut f32,
    in_ch: usize,
    out_ch: usize,
    kernel: usize,
    d: isize,
    w_stride: usize,
    k_stride: usize,
    frame_start: usize,
    num_frames: usize,
) {
    let k_i = kernel as isize;
    let w2_lanes = 2.min(out_ch - 8);
    // SAFETY: `9 <= out_ch <= 10`, so bias covers `out_ch` lanes and `w_base` covers 3 padded blocks.
    let (bias0, bias1, bias2, bw0, bw1, bw2) = unsafe {
        (
            load_bias_4(bias, 0, out_ch),
            load_bias_4(bias, 4, out_ch),
            load_bias_2(bias, 8, out_ch),
            w_base,
            w_base.add(w_stride),
            w_base.add(2 * w_stride),
        )
    };

    let mut f = 0usize;
    if in_ch == 10 {
        const CH_IN: usize = 10;
        while f + 6 <= num_frames {
            let frame0 = (frame_start + f) as isize;
            let mut a0 = [bias0; 6];
            let mut a1 = [bias1; 6];
            let mut a2 = [bias2; 6];

            for k in 0..kernel {
                let taps_back = k_i - 1 - k as isize;
                let tap0 = (frame0 - d * taps_back) as usize;
                // SAFETY: `frame_start >= (kernel - 1) * dilation` keeps `tap0 + 6 <= frame_start + num_frames`;
                // `in_ch == 10`, so `hb` covers `60` floats and each `kwN` covers `40` padded weights.
                unsafe {
                    let hb = buf.add(tap0 * CH_IN);
                    let kw0 = bw0.add(k * k_stride);
                    let kw1 = bw1.add(k * k_stride);
                    let kw2 = bw2.add(k * k_stride);

                    macro_rules! step_q6 {
                        ($ic_base:literal, $h:ident, $lane:literal) => {{
                            let off = ($ic_base + $lane) * 4;
                            let w0 = vld1q_f32(kw0.add(off));
                            let w1 = vld1q_f32(kw1.add(off));
                            let w2 = vld1_f32(kw2.add(off));
                            for j in 0..6 {
                                a0[j] = vfmaq_laneq_f32::<$lane>(a0[j], w0, $h[j]);
                                a1[j] = vfmaq_laneq_f32::<$lane>(a1[j], w1, $h[j]);
                                a2[j] = vfma_laneq_f32::<$lane>(a2[j], w2, $h[j]);
                            }
                        }};
                    }

                    // ic = 0..4
                    let h0: [float32x4_t; 6] = [
                        vld1q_f32(hb),
                        vld1q_f32(hb.add(CH_IN)),
                        vld1q_f32(hb.add(2 * CH_IN)),
                        vld1q_f32(hb.add(3 * CH_IN)),
                        vld1q_f32(hb.add(4 * CH_IN)),
                        vld1q_f32(hb.add(5 * CH_IN)),
                    ];
                    step_q6!(0, h0, 0);
                    step_q6!(0, h0, 1);
                    step_q6!(0, h0, 2);
                    step_q6!(0, h0, 3);

                    // ic = 4..8
                    let h1: [float32x4_t; 6] = [
                        vld1q_f32(hb.add(4)),
                        vld1q_f32(hb.add(CH_IN + 4)),
                        vld1q_f32(hb.add(2 * CH_IN + 4)),
                        vld1q_f32(hb.add(3 * CH_IN + 4)),
                        vld1q_f32(hb.add(4 * CH_IN + 4)),
                        vld1q_f32(hb.add(5 * CH_IN + 4)),
                    ];
                    step_q6!(4, h1, 0);
                    step_q6!(4, h1, 1);
                    step_q6!(4, h1, 2);
                    step_q6!(4, h1, 3);

                    // ic = 8..10
                    let h2: [float32x2_t; 6] = [
                        vld1_f32(hb.add(8)),
                        vld1_f32(hb.add(CH_IN + 8)),
                        vld1_f32(hb.add(2 * CH_IN + 8)),
                        vld1_f32(hb.add(3 * CH_IN + 8)),
                        vld1_f32(hb.add(4 * CH_IN + 8)),
                        vld1_f32(hb.add(5 * CH_IN + 8)),
                    ];
                    macro_rules! step_d6 {
                        ($lane:literal) => {{
                            let off = (8 + $lane) * 4;
                            let w0 = vld1q_f32(kw0.add(off));
                            let w1 = vld1q_f32(kw1.add(off));
                            let w2 = vld1_f32(kw2.add(off));
                            for j in 0..6 {
                                a0[j] = vfmaq_lane_f32::<$lane>(a0[j], w0, h2[j]);
                                a1[j] = vfmaq_lane_f32::<$lane>(a1[j], w1, h2[j]);
                                a2[j] = vfma_lane_f32::<$lane>(a2[j], w2, h2[j]);
                            }
                        }};
                    }
                    step_d6!(0);
                    step_d6!(1);
                }
            }

            for j in 0..6 {
                // SAFETY: `(f + j) < num_frames`, so `z_ptr.add((f + j) * out_ch)` covers `out_ch` floats.
                unsafe {
                    let dst = z_ptr.add((f + j) * out_ch);
                    vst1q_f32(dst, a0[j]);
                    vst1q_f32(dst.add(4), a1[j]);
                    store_lanes_2(dst.add(8), a2[j], w2_lanes);
                }
            }
            f += 6;
        }
    } else {
        while f + 6 <= num_frames {
            let frame0 = (frame_start + f) as isize;
            let mut a0 = [bias0; 6];
            let mut a1 = [bias1; 6];
            let mut a2 = [bias2; 6];

            for k in 0..kernel {
                let taps_back = k_i - 1 - k as isize;
                let tap0 = (frame0 - d * taps_back) as usize;
                // SAFETY: `tap0 + 6 <= frame_start + num_frames` and each `kwN` covers `in_ch * 4` weights.
                unsafe {
                    let hb = buf.add(tap0 * in_ch);
                    let kw0 = bw0.add(k * k_stride);
                    let kw1 = bw1.add(k * k_stride);
                    let kw2 = bw2.add(k * k_stride);

                    let mut ic = 0usize;
                    while ic + 4 <= in_ch {
                        let h: [float32x4_t; 6] = [
                            vld1q_f32(hb.add(ic)),
                            vld1q_f32(hb.add(in_ch + ic)),
                            vld1q_f32(hb.add(2 * in_ch + ic)),
                            vld1q_f32(hb.add(3 * in_ch + ic)),
                            vld1q_f32(hb.add(4 * in_ch + ic)),
                            vld1q_f32(hb.add(5 * in_ch + ic)),
                        ];
                        macro_rules! step_q {
                            ($lane:literal) => {{
                                let off = (ic + $lane) * 4;
                                let w0 = vld1q_f32(kw0.add(off));
                                let w1 = vld1q_f32(kw1.add(off));
                                let w2 = vld1_f32(kw2.add(off));
                                for j in 0..6 {
                                    a0[j] = vfmaq_laneq_f32::<$lane>(a0[j], w0, h[j]);
                                    a1[j] = vfmaq_laneq_f32::<$lane>(a1[j], w1, h[j]);
                                    a2[j] = vfma_laneq_f32::<$lane>(a2[j], w2, h[j]);
                                }
                            }};
                        }
                        step_q!(0);
                        step_q!(1);
                        step_q!(2);
                        step_q!(3);
                        ic += 4;
                    }
                    if ic + 2 <= in_ch {
                        let h: [float32x2_t; 6] = [
                            vld1_f32(hb.add(ic)),
                            vld1_f32(hb.add(in_ch + ic)),
                            vld1_f32(hb.add(2 * in_ch + ic)),
                            vld1_f32(hb.add(3 * in_ch + ic)),
                            vld1_f32(hb.add(4 * in_ch + ic)),
                            vld1_f32(hb.add(5 * in_ch + ic)),
                        ];
                        macro_rules! step_d {
                            ($lane:literal) => {{
                                let off = (ic + $lane) * 4;
                                let w0 = vld1q_f32(kw0.add(off));
                                let w1 = vld1q_f32(kw1.add(off));
                                let w2 = vld1_f32(kw2.add(off));
                                for j in 0..6 {
                                    a0[j] = vfmaq_lane_f32::<$lane>(a0[j], w0, h[j]);
                                    a1[j] = vfmaq_lane_f32::<$lane>(a1[j], w1, h[j]);
                                    a2[j] = vfma_lane_f32::<$lane>(a2[j], w2, h[j]);
                                }
                            }};
                        }
                        step_d!(0);
                        step_d!(1);
                        ic += 2;
                    }
                    if ic < in_ch {
                        let off = ic * 4;
                        let w0 = vld1q_f32(kw0.add(off));
                        let w1 = vld1q_f32(kw1.add(off));
                        let w2 = vld1_f32(kw2.add(off));
                        for j in 0..6 {
                            let hp = hb.add(j * in_ch + ic);
                            let hv = vld1q_dup_f32(hp);
                            let hv2 = vld1_dup_f32(hp);
                            a0[j] = vfmaq_f32(a0[j], w0, hv);
                            a1[j] = vfmaq_f32(a1[j], w1, hv);
                            a2[j] = vfma_f32(a2[j], w2, hv2);
                        }
                    }
                }
            }

            for j in 0..6 {
                // SAFETY: `(f + j) < num_frames`, so `z_ptr.add((f + j) * out_ch)` covers `out_ch` floats.
                unsafe {
                    let dst = z_ptr.add((f + j) * out_ch);
                    vst1q_f32(dst, a0[j]);
                    vst1q_f32(dst.add(4), a1[j]);
                    store_lanes_2(dst.add(8), a2[j], w2_lanes);
                }
            }
            f += 6;
        }
    }

    // T=4 remainder (hits the 4-frame tail of 64-frame chunks without scalar-frame overhead).
    if f + 4 <= num_frames {
        let frame0 = (frame_start + f) as isize;
        let mut a0 = [bias0; 4];
        let mut a1 = [bias1; 4];
        let mut a2 = [bias2; 4];
        for k in 0..kernel {
            let taps_back = k_i - 1 - k as isize;
            let tap0 = (frame0 - d * taps_back) as usize;
            // SAFETY: `tap0 + 4 <= frame_start + num_frames` and each `kwN` covers `in_ch * 4` weights.
            unsafe {
                let hb = buf.add(tap0 * in_ch);
                let kw0 = bw0.add(k * k_stride);
                let kw1 = bw1.add(k * k_stride);
                let kw2 = bw2.add(k * k_stride);
                let mut ic = 0usize;
                while ic + 4 <= in_ch {
                    let h: [float32x4_t; 4] = [
                        vld1q_f32(hb.add(ic)),
                        vld1q_f32(hb.add(in_ch + ic)),
                        vld1q_f32(hb.add(2 * in_ch + ic)),
                        vld1q_f32(hb.add(3 * in_ch + ic)),
                    ];
                    macro_rules! step_q4 {
                        ($lane:literal) => {{
                            let off = (ic + $lane) * 4;
                            let w0 = vld1q_f32(kw0.add(off));
                            let w1 = vld1q_f32(kw1.add(off));
                            let w2 = vld1_f32(kw2.add(off));
                            for j in 0..4 {
                                a0[j] = vfmaq_laneq_f32::<$lane>(a0[j], w0, h[j]);
                                a1[j] = vfmaq_laneq_f32::<$lane>(a1[j], w1, h[j]);
                                a2[j] = vfma_laneq_f32::<$lane>(a2[j], w2, h[j]);
                            }
                        }};
                    }
                    step_q4!(0);
                    step_q4!(1);
                    step_q4!(2);
                    step_q4!(3);
                    ic += 4;
                }
                if ic + 2 <= in_ch {
                    let h: [float32x2_t; 4] = [
                        vld1_f32(hb.add(ic)),
                        vld1_f32(hb.add(in_ch + ic)),
                        vld1_f32(hb.add(2 * in_ch + ic)),
                        vld1_f32(hb.add(3 * in_ch + ic)),
                    ];
                    macro_rules! step_d4 {
                        ($lane:literal) => {{
                            let off = (ic + $lane) * 4;
                            let w0 = vld1q_f32(kw0.add(off));
                            let w1 = vld1q_f32(kw1.add(off));
                            let w2 = vld1_f32(kw2.add(off));
                            for j in 0..4 {
                                a0[j] = vfmaq_lane_f32::<$lane>(a0[j], w0, h[j]);
                                a1[j] = vfmaq_lane_f32::<$lane>(a1[j], w1, h[j]);
                                a2[j] = vfma_lane_f32::<$lane>(a2[j], w2, h[j]);
                            }
                        }};
                    }
                    step_d4!(0);
                    step_d4!(1);
                    ic += 2;
                }
                if ic < in_ch {
                    let off = ic * 4;
                    let w0 = vld1q_f32(kw0.add(off));
                    let w1 = vld1q_f32(kw1.add(off));
                    let w2 = vld1_f32(kw2.add(off));
                    for j in 0..4 {
                        let hp = hb.add(j * in_ch + ic);
                        let hv = vld1q_dup_f32(hp);
                        let hv2 = vld1_dup_f32(hp);
                        a0[j] = vfmaq_f32(a0[j], w0, hv);
                        a1[j] = vfmaq_f32(a1[j], w1, hv);
                        a2[j] = vfma_f32(a2[j], w2, hv2);
                    }
                }
            }
        }
        for j in 0..4 {
            // SAFETY: `(f + j) < num_frames`, so `z_ptr.add((f + j) * out_ch)` covers `out_ch` floats.
            unsafe {
                let dst = z_ptr.add((f + j) * out_ch);
                vst1q_f32(dst, a0[j]);
                vst1q_f32(dst.add(4), a1[j]);
                store_lanes_2(dst.add(8), a2[j], w2_lanes);
            }
        }
        f += 4;
    }

    for f in f..num_frames {
        let frame_idx = (frame_start + f) as isize;
        let mut a0 = bias0;
        let mut a1 = bias1;
        let mut a2 = bias2;
        for k in 0..kernel {
            let taps_back = k_i - 1 - k as isize;
            let tap = (frame_idx - d * taps_back) as usize;
            // SAFETY: `tap < frame_start + num_frames` and each `kwN` covers `in_ch * 4` weights.
            unsafe {
                let hb = buf.add(tap * in_ch);
                let kw0 = bw0.add(k * k_stride);
                let kw1 = bw1.add(k * k_stride);
                let kw2 = bw2.add(k * k_stride);
                let mut ic = 0usize;
                while ic + 4 <= in_ch {
                    let h = vld1q_f32(hb.add(ic));
                    macro_rules! step_q1 {
                        ($lane:literal) => {{
                            let off = (ic + $lane) * 4;
                            a0 = vfmaq_laneq_f32::<$lane>(a0, vld1q_f32(kw0.add(off)), h);
                            a1 = vfmaq_laneq_f32::<$lane>(a1, vld1q_f32(kw1.add(off)), h);
                            a2 = vfma_laneq_f32::<$lane>(a2, vld1_f32(kw2.add(off)), h);
                        }};
                    }
                    step_q1!(0);
                    step_q1!(1);
                    step_q1!(2);
                    step_q1!(3);
                    ic += 4;
                }
                if ic + 2 <= in_ch {
                    let h = vld1_f32(hb.add(ic));
                    macro_rules! step_d1 {
                        ($lane:literal) => {{
                            let off = (ic + $lane) * 4;
                            a0 = vfmaq_lane_f32::<$lane>(a0, vld1q_f32(kw0.add(off)), h);
                            a1 = vfmaq_lane_f32::<$lane>(a1, vld1q_f32(kw1.add(off)), h);
                            a2 = vfma_lane_f32::<$lane>(a2, vld1_f32(kw2.add(off)), h);
                        }};
                    }
                    step_d1!(0);
                    step_d1!(1);
                    ic += 2;
                }
                if ic < in_ch {
                    let off = ic * 4;
                    let hp = hb.add(ic);
                    let hv = vld1q_dup_f32(hp);
                    let hv2 = vld1_dup_f32(hp);
                    a0 = vfmaq_f32(a0, vld1q_f32(kw0.add(off)), hv);
                    a1 = vfmaq_f32(a1, vld1q_f32(kw1.add(off)), hv);
                    a2 = vfma_f32(a2, vld1_f32(kw2.add(off)), hv2);
                }
            }
        }
        // SAFETY: `f < num_frames`, so `z_ptr.add(f * out_ch)` covers `out_ch` floats.
        unsafe {
            let dst = z_ptr.add(f * out_ch);
            vst1q_f32(dst, a0);
            vst1q_f32(dst.add(4), a1);
            store_lanes_2(dst.add(8), a2, w2_lanes);
        }
    }
}

/// 3-block x T=6 NEON conv kernel for `out_ch` in `11..=12` (27 V regs, + T=4 remainder).
#[expect(
    clippy::too_many_arguments,
    reason = "NEON micro-kernel taking raw pointers and validated strides to avoid struct indirection"
)]
#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn tile_3blocks_t6_wide(
    buf: *const f32,
    w_base: *const f32,
    bias: *const f32,
    z_ptr: *mut f32,
    in_ch: usize,
    out_ch: usize,
    kernel: usize,
    d: isize,
    w_stride: usize,
    k_stride: usize,
    frame_start: usize,
    num_frames: usize,
) {
    let k_i = kernel as isize;
    let w2_lanes = 4.min(out_ch - 8);
    // SAFETY: `11 <= out_ch <= 12`, so bias covers `out_ch` lanes and `w_base` covers 3 padded blocks.
    let (bias0, bias1, bias2, bw0, bw1, bw2) = unsafe {
        (
            load_bias_4(bias, 0, out_ch),
            load_bias_4(bias, 4, out_ch),
            load_bias_4(bias, 8, out_ch),
            w_base,
            w_base.add(w_stride),
            w_base.add(2 * w_stride),
        )
    };

    let mut f = 0usize;
    while f + 6 <= num_frames {
        let frame0 = (frame_start + f) as isize;
        let mut a0 = [bias0; 6];
        let mut a1 = [bias1; 6];
        let mut a2 = [bias2; 6];

        for k in 0..kernel {
            let taps_back = k_i - 1 - k as isize;
            let tap0 = (frame0 - d * taps_back) as usize;
            // SAFETY: `tap0 + 6 <= frame_start + num_frames` and each `kwN` covers `in_ch * 4` weights.
            unsafe {
                let hb = buf.add(tap0 * in_ch);
                let kw0 = bw0.add(k * k_stride);
                let kw1 = bw1.add(k * k_stride);
                let kw2 = bw2.add(k * k_stride);

                let mut ic = 0usize;
                while ic + 4 <= in_ch {
                    let h: [float32x4_t; 6] = [
                        vld1q_f32(hb.add(ic)),
                        vld1q_f32(hb.add(in_ch + ic)),
                        vld1q_f32(hb.add(2 * in_ch + ic)),
                        vld1q_f32(hb.add(3 * in_ch + ic)),
                        vld1q_f32(hb.add(4 * in_ch + ic)),
                        vld1q_f32(hb.add(5 * in_ch + ic)),
                    ];
                    macro_rules! step_q {
                        ($lane:literal) => {{
                            let off = (ic + $lane) * 4;
                            let w0 = vld1q_f32(kw0.add(off));
                            let w1 = vld1q_f32(kw1.add(off));
                            let w2 = vld1q_f32(kw2.add(off));
                            for j in 0..6 {
                                a0[j] = vfmaq_laneq_f32::<$lane>(a0[j], w0, h[j]);
                                a1[j] = vfmaq_laneq_f32::<$lane>(a1[j], w1, h[j]);
                                a2[j] = vfmaq_laneq_f32::<$lane>(a2[j], w2, h[j]);
                            }
                        }};
                    }
                    step_q!(0);
                    step_q!(1);
                    step_q!(2);
                    step_q!(3);
                    ic += 4;
                }
                if ic + 2 <= in_ch {
                    let h: [float32x2_t; 6] = [
                        vld1_f32(hb.add(ic)),
                        vld1_f32(hb.add(in_ch + ic)),
                        vld1_f32(hb.add(2 * in_ch + ic)),
                        vld1_f32(hb.add(3 * in_ch + ic)),
                        vld1_f32(hb.add(4 * in_ch + ic)),
                        vld1_f32(hb.add(5 * in_ch + ic)),
                    ];
                    macro_rules! step_d {
                        ($lane:literal) => {{
                            let off = (ic + $lane) * 4;
                            let w0 = vld1q_f32(kw0.add(off));
                            let w1 = vld1q_f32(kw1.add(off));
                            let w2 = vld1q_f32(kw2.add(off));
                            for j in 0..6 {
                                a0[j] = vfmaq_lane_f32::<$lane>(a0[j], w0, h[j]);
                                a1[j] = vfmaq_lane_f32::<$lane>(a1[j], w1, h[j]);
                                a2[j] = vfmaq_lane_f32::<$lane>(a2[j], w2, h[j]);
                            }
                        }};
                    }
                    step_d!(0);
                    step_d!(1);
                    ic += 2;
                }
                if ic < in_ch {
                    let off = ic * 4;
                    let w0 = vld1q_f32(kw0.add(off));
                    let w1 = vld1q_f32(kw1.add(off));
                    let w2 = vld1q_f32(kw2.add(off));
                    for j in 0..6 {
                        let hv = vld1q_dup_f32(hb.add(j * in_ch + ic));
                        a0[j] = vfmaq_f32(a0[j], w0, hv);
                        a1[j] = vfmaq_f32(a1[j], w1, hv);
                        a2[j] = vfmaq_f32(a2[j], w2, hv);
                    }
                }
            }
        }

        for j in 0..6 {
            // SAFETY: `(f + j) < num_frames`, so `z_ptr.add((f + j) * out_ch)` covers `out_ch` floats.
            unsafe {
                let dst = z_ptr.add((f + j) * out_ch);
                vst1q_f32(dst, a0[j]);
                vst1q_f32(dst.add(4), a1[j]);
                store_lanes_4(dst.add(8), a2[j], w2_lanes);
            }
        }
        f += 6;
    }

    if f + 4 <= num_frames {
        let frame0 = (frame_start + f) as isize;
        let mut a0 = [bias0; 4];
        let mut a1 = [bias1; 4];
        let mut a2 = [bias2; 4];

        for k in 0..kernel {
            let taps_back = k_i - 1 - k as isize;
            let tap0 = (frame0 - d * taps_back) as usize;
            // SAFETY: `tap0 + 4 <= frame_start + num_frames` and each `kwN` covers `in_ch * 4` weights.
            unsafe {
                let hb = buf.add(tap0 * in_ch);
                let kw0 = bw0.add(k * k_stride);
                let kw1 = bw1.add(k * k_stride);
                let kw2 = bw2.add(k * k_stride);
                let mut ic = 0usize;
                while ic + 4 <= in_ch {
                    let h: [float32x4_t; 4] = [
                        vld1q_f32(hb.add(ic)),
                        vld1q_f32(hb.add(in_ch + ic)),
                        vld1q_f32(hb.add(2 * in_ch + ic)),
                        vld1q_f32(hb.add(3 * in_ch + ic)),
                    ];
                    macro_rules! step_q4 {
                        ($lane:literal) => {{
                            let off = (ic + $lane) * 4;
                            let w0 = vld1q_f32(kw0.add(off));
                            let w1 = vld1q_f32(kw1.add(off));
                            let w2 = vld1q_f32(kw2.add(off));
                            for j in 0..4 {
                                a0[j] = vfmaq_laneq_f32::<$lane>(a0[j], w0, h[j]);
                                a1[j] = vfmaq_laneq_f32::<$lane>(a1[j], w1, h[j]);
                                a2[j] = vfmaq_laneq_f32::<$lane>(a2[j], w2, h[j]);
                            }
                        }};
                    }
                    step_q4!(0);
                    step_q4!(1);
                    step_q4!(2);
                    step_q4!(3);
                    ic += 4;
                }
                if ic + 2 <= in_ch {
                    let h: [float32x2_t; 4] = [
                        vld1_f32(hb.add(ic)),
                        vld1_f32(hb.add(in_ch + ic)),
                        vld1_f32(hb.add(2 * in_ch + ic)),
                        vld1_f32(hb.add(3 * in_ch + ic)),
                    ];
                    macro_rules! step_d4 {
                        ($lane:literal) => {{
                            let off = (ic + $lane) * 4;
                            let w0 = vld1q_f32(kw0.add(off));
                            let w1 = vld1q_f32(kw1.add(off));
                            let w2 = vld1q_f32(kw2.add(off));
                            for j in 0..4 {
                                a0[j] = vfmaq_lane_f32::<$lane>(a0[j], w0, h[j]);
                                a1[j] = vfmaq_lane_f32::<$lane>(a1[j], w1, h[j]);
                                a2[j] = vfmaq_lane_f32::<$lane>(a2[j], w2, h[j]);
                            }
                        }};
                    }
                    step_d4!(0);
                    step_d4!(1);
                    ic += 2;
                }
                if ic < in_ch {
                    let off = ic * 4;
                    let w0 = vld1q_f32(kw0.add(off));
                    let w1 = vld1q_f32(kw1.add(off));
                    let w2 = vld1q_f32(kw2.add(off));
                    for j in 0..4 {
                        let hv = vld1q_dup_f32(hb.add(j * in_ch + ic));
                        a0[j] = vfmaq_f32(a0[j], w0, hv);
                        a1[j] = vfmaq_f32(a1[j], w1, hv);
                        a2[j] = vfmaq_f32(a2[j], w2, hv);
                    }
                }
            }
        }

        for j in 0..4 {
            // SAFETY: `(f + j) < num_frames`, so `z_ptr.add((f + j) * out_ch)` covers `out_ch` floats.
            unsafe {
                let dst = z_ptr.add((f + j) * out_ch);
                vst1q_f32(dst, a0[j]);
                vst1q_f32(dst.add(4), a1[j]);
                store_lanes_4(dst.add(8), a2[j], w2_lanes);
            }
        }
        f += 4;
    }

    for f in f..num_frames {
        let frame_idx = (frame_start + f) as isize;
        let mut a0 = bias0;
        let mut a1 = bias1;
        let mut a2 = bias2;
        for k in 0..kernel {
            let taps_back = k_i - 1 - k as isize;
            let tap = (frame_idx - d * taps_back) as usize;
            // SAFETY: `tap < frame_start + num_frames`, so `hb` covers `in_ch` floats and
            // `kw0..kw2` cover `in_ch * 4` padded weights.
            unsafe {
                let hb = buf.add(tap * in_ch);
                let kw0 = bw0.add(k * k_stride);
                let kw1 = bw1.add(k * k_stride);
                let kw2 = bw2.add(k * k_stride);
                let mut ic = 0usize;
                while ic + 4 <= in_ch {
                    let h = vld1q_f32(hb.add(ic));
                    macro_rules! step_q1 {
                        ($lane:literal) => {{
                            let off = (ic + $lane) * 4;
                            a0 = vfmaq_laneq_f32::<$lane>(a0, vld1q_f32(kw0.add(off)), h);
                            a1 = vfmaq_laneq_f32::<$lane>(a1, vld1q_f32(kw1.add(off)), h);
                            a2 = vfmaq_laneq_f32::<$lane>(a2, vld1q_f32(kw2.add(off)), h);
                        }};
                    }
                    step_q1!(0);
                    step_q1!(1);
                    step_q1!(2);
                    step_q1!(3);
                    ic += 4;
                }
                if ic + 2 <= in_ch {
                    let h = vld1_f32(hb.add(ic));
                    macro_rules! step_d1 {
                        ($lane:literal) => {{
                            let off = (ic + $lane) * 4;
                            a0 = vfmaq_lane_f32::<$lane>(a0, vld1q_f32(kw0.add(off)), h);
                            a1 = vfmaq_lane_f32::<$lane>(a1, vld1q_f32(kw1.add(off)), h);
                            a2 = vfmaq_lane_f32::<$lane>(a2, vld1q_f32(kw2.add(off)), h);
                        }};
                    }
                    step_d1!(0);
                    step_d1!(1);
                    ic += 2;
                }
                if ic < in_ch {
                    let off = ic * 4;
                    let hv = vld1q_dup_f32(hb.add(ic));
                    a0 = vfmaq_f32(a0, vld1q_f32(kw0.add(off)), hv);
                    a1 = vfmaq_f32(a1, vld1q_f32(kw1.add(off)), hv);
                    a2 = vfmaq_f32(a2, vld1q_f32(kw2.add(off)), hv);
                }
            }
        }
        // SAFETY: `f < num_frames`, so `z_ptr.add(f * out_ch)` covers `out_ch` floats.
        unsafe {
            let dst = z_ptr.add(f * out_ch);
            vst1q_f32(dst, a0);
            vst1q_f32(dst.add(4), a1);
            store_lanes_4(dst.add(8), a2, w2_lanes);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "NEON micro-kernel taking raw pointers and validated strides to avoid struct indirection"
)]
#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn tile_2blocks_t8(
    buf: *const f32,
    w_base: *const f32,
    bias: *const f32,
    z_ptr: *mut f32,
    b: usize,
    in_ch: usize,
    out_ch: usize,
    kernel: usize,
    d: isize,
    w_stride: usize,
    k_stride: usize,
    frame_start: usize,
    num_frames: usize,
) {
    let k_i = kernel as isize;
    let out_c = b * 4;
    let w1_lanes = 4.min(out_ch - (out_c + 4));
    // SAFETY: `b + 1 < num_blocks`, so both bias blocks and padded weight blocks stay in bounds.
    let (bias0, bias1, bw0, bw1) = unsafe {
        (
            load_bias_4(bias, out_c, out_ch),
            load_bias_4(bias, out_c + 4, out_ch),
            w_base.add(b * w_stride),
            w_base.add((b + 1) * w_stride),
        )
    };

    const T: usize = 8;
    let n_tiled = (num_frames / T) * T;

    for f in (0..n_tiled).step_by(T) {
        let frame0 = (frame_start + f) as isize;
        let mut a0 = [bias0; T];
        let mut a1 = [bias1; T];

        for k in 0..kernel {
            let taps_back = k_i - 1 - k as isize;
            let tap0 = (frame0 - d * taps_back) as usize;
            // SAFETY: `frame_start >= (kernel - 1) * dilation` keeps `tap0 + T <= frame_start + num_frames`,
            // so `hb` covers `T * in_ch` floats and each `kwN` covers `in_ch * 4` padded weights.
            unsafe {
                let hb = buf.add(tap0 * in_ch);
                let kw0 = bw0.add(k * k_stride);
                let kw1 = bw1.add(k * k_stride);

                let mut ic = 0usize;
                while ic + 4 <= in_ch {
                    let h: [float32x4_t; T] =
                        core::array::from_fn(|j| vld1q_f32(hb.add(j * in_ch + ic)));
                    macro_rules! step_q {
                        ($lane:literal) => {{
                            let off = (ic + $lane) * 4;
                            let w0 = vld1q_f32(kw0.add(off));
                            let w1 = vld1q_f32(kw1.add(off));
                            for j in 0..T {
                                a0[j] = vfmaq_laneq_f32::<$lane>(a0[j], w0, h[j]);
                                a1[j] = vfmaq_laneq_f32::<$lane>(a1[j], w1, h[j]);
                            }
                        }};
                    }
                    step_q!(0);
                    step_q!(1);
                    step_q!(2);
                    step_q!(3);
                    ic += 4;
                }
                if ic + 2 <= in_ch {
                    let h: [float32x2_t; T] =
                        core::array::from_fn(|j| vld1_f32(hb.add(j * in_ch + ic)));
                    macro_rules! step_d {
                        ($lane:literal) => {{
                            let off = (ic + $lane) * 4;
                            let w0 = vld1q_f32(kw0.add(off));
                            let w1 = vld1q_f32(kw1.add(off));
                            for j in 0..T {
                                a0[j] = vfmaq_lane_f32::<$lane>(a0[j], w0, h[j]);
                                a1[j] = vfmaq_lane_f32::<$lane>(a1[j], w1, h[j]);
                            }
                        }};
                    }
                    step_d!(0);
                    step_d!(1);
                    ic += 2;
                }
                if ic < in_ch {
                    let off = ic * 4;
                    let w0 = vld1q_f32(kw0.add(off));
                    let w1 = vld1q_f32(kw1.add(off));
                    for j in 0..T {
                        let hv = vld1q_dup_f32(hb.add(j * in_ch + ic));
                        a0[j] = vfmaq_f32(a0[j], w0, hv);
                        a1[j] = vfmaq_f32(a1[j], w1, hv);
                    }
                }
            }
        }

        for j in 0..T {
            // SAFETY: `(f + j) < num_frames`, so `z_ptr` covers `out_c..out_c + 4 + w1_lanes`.
            unsafe {
                let dst = z_ptr.add((f + j) * out_ch + out_c);
                vst1q_f32(dst, a0[j]);
                store_lanes_4(dst.add(4), a1[j], w1_lanes);
            }
        }
    }

    for f in n_tiled..num_frames {
        let frame_idx = (frame_start + f) as isize;
        let mut a0 = bias0;
        let mut a1 = bias1;
        for k in 0..kernel {
            let taps_back = k_i - 1 - k as isize;
            let tap = (frame_idx - d * taps_back) as usize;
            // SAFETY: `tap < frame_start + num_frames`, so `hb` covers `in_ch` floats and
            // `kw0`/`kw1` cover `in_ch * 4` padded weights.
            unsafe {
                let hb = buf.add(tap * in_ch);
                let kw0 = bw0.add(k * k_stride);
                let kw1 = bw1.add(k * k_stride);
                let mut ic = 0usize;
                while ic + 4 <= in_ch {
                    let h = vld1q_f32(hb.add(ic));
                    macro_rules! step_q1 {
                        ($lane:literal) => {{
                            let off = (ic + $lane) * 4;
                            a0 = vfmaq_laneq_f32::<$lane>(a0, vld1q_f32(kw0.add(off)), h);
                            a1 = vfmaq_laneq_f32::<$lane>(a1, vld1q_f32(kw1.add(off)), h);
                        }};
                    }
                    step_q1!(0);
                    step_q1!(1);
                    step_q1!(2);
                    step_q1!(3);
                    ic += 4;
                }
                if ic + 2 <= in_ch {
                    let h = vld1_f32(hb.add(ic));
                    macro_rules! step_d1 {
                        ($lane:literal) => {{
                            let off = (ic + $lane) * 4;
                            a0 = vfmaq_lane_f32::<$lane>(a0, vld1q_f32(kw0.add(off)), h);
                            a1 = vfmaq_lane_f32::<$lane>(a1, vld1q_f32(kw1.add(off)), h);
                        }};
                    }
                    step_d1!(0);
                    step_d1!(1);
                    ic += 2;
                }
                if ic < in_ch {
                    let off = ic * 4;
                    let hv = vld1q_dup_f32(hb.add(ic));
                    a0 = vfmaq_f32(a0, vld1q_f32(kw0.add(off)), hv);
                    a1 = vfmaq_f32(a1, vld1q_f32(kw1.add(off)), hv);
                }
            }
        }
        // SAFETY: `f < num_frames`, so `z_ptr` covers `out_c..out_c + 4 + w1_lanes`.
        unsafe {
            let dst = z_ptr.add(f * out_ch + out_c);
            vst1q_f32(dst, a0);
            store_lanes_4(dst.add(4), a1, w1_lanes);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "NEON micro-kernel taking raw pointers and validated strides to avoid struct indirection"
)]
#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn tile_1block_t8(
    buf: *const f32,
    w_base: *const f32,
    bias: *const f32,
    z_ptr: *mut f32,
    b: usize,
    in_ch: usize,
    out_ch: usize,
    kernel: usize,
    d: isize,
    w_stride: usize,
    k_stride: usize,
    frame_start: usize,
    num_frames: usize,
) {
    let k_i = kernel as isize;
    let out_c = b * 4;
    let w_lanes = 4.min(out_ch - out_c);
    // SAFETY: `b < num_blocks`, so `bias` covers `out_c..out_ch` and `w_base` covers block `b`.
    let (bias0, bw0) = unsafe { (load_bias_4(bias, out_c, out_ch), w_base.add(b * w_stride)) };

    const T: usize = 8;
    let n_tiled = (num_frames / T) * T;

    for f in (0..n_tiled).step_by(T) {
        let frame0 = (frame_start + f) as isize;
        let mut a = [bias0; T];

        if in_ch == 3 {
            for k in 0..kernel {
                let taps_back = k_i - 1 - k as isize;
                let tap0 = (frame0 - d * taps_back) as usize;
                // SAFETY: `hb` covers 8 contiguous frames of 3 channels = 24 floats;
                // `j * 3 + 4 <= 22 <= 24` for `j = 0..7` and `20 + 4 = 24 <= 24` for `j = 7`.
                // `kw` covers `3 * 4 = 12` padded weight floats.
                unsafe {
                    let hb = buf.add(tap0 * 3);
                    let kw = bw0.add(k * k_stride);
                    let w0 = vld1q_f32(kw);
                    let w1 = vld1q_f32(kw.add(4));
                    let w2 = vld1q_f32(kw.add(8));
                    let h0 = vld1q_f32(hb);
                    let h1 = vld1q_f32(hb.add(3));
                    let h2 = vld1q_f32(hb.add(6));
                    let h3 = vld1q_f32(hb.add(9));
                    let h4 = vld1q_f32(hb.add(12));
                    let h5 = vld1q_f32(hb.add(15));
                    let h6 = vld1q_f32(hb.add(18));
                    let h7 = vld1q_f32(hb.add(20));
                    let hs = [h0, h1, h2, h3, h4, h5, h6];
                    for j in 0..7 {
                        a[j] = vfmaq_laneq_f32::<0>(a[j], w0, hs[j]);
                    }
                    a[7] = vfmaq_laneq_f32::<1>(a[7], w0, h7);
                    for j in 0..7 {
                        a[j] = vfmaq_laneq_f32::<1>(a[j], w1, hs[j]);
                    }
                    a[7] = vfmaq_laneq_f32::<2>(a[7], w1, h7);
                    for j in 0..7 {
                        a[j] = vfmaq_laneq_f32::<2>(a[j], w2, hs[j]);
                    }
                    a[7] = vfmaq_laneq_f32::<3>(a[7], w2, h7);
                }
            }
        } else {
            for k in 0..kernel {
                let taps_back = k_i - 1 - k as isize;
                let tap0 = (frame0 - d * taps_back) as usize;
                // SAFETY: `tap0 + T <= frame_start + num_frames`, so `hb` covers `T * in_ch`
                // floats and `kw` covers `in_ch * 4` padded weights.
                unsafe {
                    let hb = buf.add(tap0 * in_ch);
                    let kw = bw0.add(k * k_stride);
                    let mut ic = 0usize;
                    while ic + 4 <= in_ch {
                        let h: [float32x4_t; T] =
                            core::array::from_fn(|j| vld1q_f32(hb.add(j * in_ch + ic)));
                        macro_rules! step_q {
                            ($lane:literal) => {{
                                let wv = vld1q_f32(kw.add((ic + $lane) * 4));
                                for j in 0..T {
                                    a[j] = vfmaq_laneq_f32::<$lane>(a[j], wv, h[j]);
                                }
                            }};
                        }
                        step_q!(0);
                        step_q!(1);
                        step_q!(2);
                        step_q!(3);
                        ic += 4;
                    }
                    if ic + 2 <= in_ch {
                        let h: [float32x2_t; T] =
                            core::array::from_fn(|j| vld1_f32(hb.add(j * in_ch + ic)));
                        macro_rules! step_d {
                            ($lane:literal) => {{
                                let wv = vld1q_f32(kw.add((ic + $lane) * 4));
                                for j in 0..T {
                                    a[j] = vfmaq_lane_f32::<$lane>(a[j], wv, h[j]);
                                }
                            }};
                        }
                        step_d!(0);
                        step_d!(1);
                        ic += 2;
                    }
                    if ic < in_ch {
                        let wv = vld1q_f32(kw.add(ic * 4));
                        for (j, acc) in a.iter_mut().enumerate() {
                            let hv = vld1q_dup_f32(hb.add(j * in_ch + ic));
                            *acc = vfmaq_f32(*acc, wv, hv);
                        }
                    }
                }
            }
        }

        for (j, &acc) in a.iter().enumerate() {
            // SAFETY: `(f + j) < num_frames`, so `z_ptr` covers `out_c..out_c + w_lanes`.
            unsafe {
                store_lanes_4(z_ptr.add((f + j) * out_ch + out_c), acc, w_lanes);
            }
        }
    }

    for f in n_tiled..num_frames {
        let frame_idx = (frame_start + f) as isize;
        let mut acc = bias0;
        for k in 0..kernel {
            let taps_back = k_i - 1 - k as isize;
            let tap = (frame_idx - d * taps_back) as usize;
            // SAFETY: `tap < frame_start + num_frames`, so `hb` covers `in_ch` floats and
            // `kw` covers `in_ch * 4` padded weights.
            unsafe {
                let hb = buf.add(tap * in_ch);
                let kw = bw0.add(k * k_stride);
                let mut ic = 0usize;
                while ic + 4 <= in_ch {
                    let h = vld1q_f32(hb.add(ic));
                    acc = vfmaq_laneq_f32::<0>(acc, vld1q_f32(kw.add(ic * 4)), h);
                    acc = vfmaq_laneq_f32::<1>(acc, vld1q_f32(kw.add((ic + 1) * 4)), h);
                    acc = vfmaq_laneq_f32::<2>(acc, vld1q_f32(kw.add((ic + 2) * 4)), h);
                    acc = vfmaq_laneq_f32::<3>(acc, vld1q_f32(kw.add((ic + 3) * 4)), h);
                    ic += 4;
                }
                if ic + 2 <= in_ch {
                    let h = vld1_f32(hb.add(ic));
                    acc = vfmaq_lane_f32::<0>(acc, vld1q_f32(kw.add(ic * 4)), h);
                    acc = vfmaq_lane_f32::<1>(acc, vld1q_f32(kw.add((ic + 1) * 4)), h);
                    ic += 2;
                }
                if ic < in_ch {
                    let hv = vld1q_dup_f32(hb.add(ic));
                    acc = vfmaq_f32(acc, vld1q_f32(kw.add(ic * 4)), hv);
                }
            }
        }
        // SAFETY: `f < num_frames`, so `z_ptr` covers `out_c..out_c + w_lanes`.
        unsafe {
            store_lanes_4(z_ptr.add(f * out_ch + out_c), acc, w_lanes);
        }
    }
}
