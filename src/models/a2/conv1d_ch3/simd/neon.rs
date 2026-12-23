// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use super::A2Conv1dCh3;
use crate::models::a2::params::A2_LEAKY_SLOPE;
use core::arch::aarch64::{
    float32x4x3_t, vaddq_f32, vdupq_n_f32, vfmaq_f32, vfmaq_laneq_f32, vld1q_f32, vld3q_f32,
    vmaxq_f32, vmulq_f32, vst3q_f32,
};

pub(super) enum ActPreFilmNeon<'a> {
    None,
    Precomputed {
        scale: &'a [f32],
        shift: &'a [f32],
    },
    LiveCond1 {
        weights: &'a [f32],
        bias: &'a [f32],
        has_shift: bool,
    },
}

const FILM_NONE: u8 = 0;
const FILM_PRECOMPUTED: u8 = 1;
const FILM_LIVE_COND1: u8 = 2;

#[inline]
#[target_feature(enable = "neon")]
pub(super) unsafe fn layer_forward_ch3_fused_neon(
    conv: &A2Conv1dCh3,
    mixin_w: &[f32],
    l1x1_w: &[f32],
    l1x1_b: &[f32],
    act_pre_film: ActPreFilmNeon<'_>,
    layer_buffer: &[f32],
    frame_start: usize,
    num_frames: usize,
    input_cond: &[f32],
    head_accum: &mut [f32],
    head_col: usize,
    layer_in: &mut [f32],
    is_first: bool,
    is_last: bool,
) {
    // SAFETY: NEON is baseline on aarch64 and each specialized kernel validates
    // all slice lengths fail-closed before reading/writing.
    unsafe {
        match act_pre_film {
            ActPreFilmNeon::None => layer_forward_ch3_fused_neon_impl::<FILM_NONE>(
                conv,
                mixin_w,
                l1x1_w,
                l1x1_b,
                act_pre_film,
                layer_buffer,
                frame_start,
                num_frames,
                input_cond,
                head_accum,
                head_col,
                layer_in,
                is_first,
                is_last,
            ),
            ActPreFilmNeon::Precomputed { .. } => {
                layer_forward_ch3_fused_neon_impl::<FILM_PRECOMPUTED>(
                    conv,
                    mixin_w,
                    l1x1_w,
                    l1x1_b,
                    act_pre_film,
                    layer_buffer,
                    frame_start,
                    num_frames,
                    input_cond,
                    head_accum,
                    head_col,
                    layer_in,
                    is_first,
                    is_last,
                )
            }
            ActPreFilmNeon::LiveCond1 { .. } => {
                layer_forward_ch3_fused_neon_impl::<FILM_LIVE_COND1>(
                    conv,
                    mixin_w,
                    l1x1_w,
                    l1x1_b,
                    act_pre_film,
                    layer_buffer,
                    frame_start,
                    num_frames,
                    input_cond,
                    head_accum,
                    head_col,
                    layer_in,
                    is_first,
                    is_last,
                )
            }
        }
    }
}

#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn layer_forward_ch3_fused_neon_impl<const FILM_MODE: u8>(
    conv: &A2Conv1dCh3,
    mixin_w: &[f32],
    l1x1_w: &[f32],
    l1x1_b: &[f32],
    act_pre_film: ActPreFilmNeon<'_>,
    layer_buffer: &[f32],
    frame_start: usize,
    num_frames: usize,
    input_cond: &[f32],
    head_accum: &mut [f32],
    head_col: usize,
    layer_in: &mut [f32],
    is_first: bool,
    is_last: bool,
) {
    use core::arch::aarch64::{vcombine_f32, vdup_n_f32, vld1_f32};

    const CH: usize = 3;
    if num_frames == 0 {
        return;
    }
    let kernel = conv.kernel;
    let dilation = conv.dilation;
    let lookback = match kernel.checked_sub(1).and_then(|k| k.checked_mul(dilation)) {
        Some(lb) if frame_start >= lb => lb,
        _ => return,
    };
    let _ = lookback;
    if conv.weights.len() < kernel * 16
        || conv.bias.len() < CH
        || mixin_w.len() < CH
        || l1x1_w.len() < CH * CH
        || l1x1_b.len() < CH
        || input_cond.len() < num_frames
        || layer_buffer.len() < (frame_start + num_frames) * CH
        || head_accum.len() < (head_col + num_frames) * CH
        || (!is_last && layer_in.len() < num_frames * CH)
    {
        return;
    }

    let buf = layer_buffer.as_ptr();
    let w_ptr = conv.weights.as_ptr();
    let cond_ptr = input_cond.as_ptr();
    let head_ptr = head_accum.as_mut_ptr();
    let lin_ptr = layer_in.as_mut_ptr();

    // SAFETY: all slice lengths (`weights`, `bias`, `mixin_w`, `l1x1_w`, `l1x1_b`,
    // `layer_buffer`, `input_cond`, `head_accum`, `layer_in`) are validated above.
    unsafe {
        let b0 = vdupq_n_f32(*conv.bias.as_ptr());
        let b1 = vdupq_n_f32(*conv.bias.as_ptr().add(1));
        let b2 = vdupq_n_f32(*conv.bias.as_ptr().add(2));
        let mw0 = vdupq_n_f32(*mixin_w.as_ptr());
        let mw1 = vdupq_n_f32(*mixin_w.as_ptr().add(1));
        let mw2 = vdupq_n_f32(*mixin_w.as_ptr().add(2));

        let (
            bsc0_s,
            bsc1_s,
            bsc2_s,
            bsh0_s,
            bsh1_s,
            bsh2_s,
            wsc0_s,
            wsc1_s,
            wsc2_s,
            wsh0_s,
            wsh1_s,
            wsh2_s,
        ) = if FILM_MODE == FILM_PRECOMPUTED {
            match act_pre_film {
                ActPreFilmNeon::Precomputed { scale, shift } => (
                    scale[0], scale[1], scale[2], shift[0], shift[1], shift[2], 0.0, 0.0, 0.0, 0.0,
                    0.0, 0.0,
                ),
                _ => return,
            }
        } else if FILM_MODE == FILM_LIVE_COND1 {
            match act_pre_film {
                ActPreFilmNeon::LiveCond1 {
                    weights,
                    bias,
                    has_shift,
                } => {
                    let (bsh0, bsh1, bsh2, wsh0, wsh1, wsh2) = if has_shift {
                        (
                            bias[3], bias[4], bias[5], weights[3], weights[4], weights[5],
                        )
                    } else {
                        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                    };
                    (
                        bias[0], bias[1], bias[2], bsh0, bsh1, bsh2, weights[0], weights[1],
                        weights[2], wsh0, wsh1, wsh2,
                    )
                }
                _ => return,
            }
        } else {
            (1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        };

        let slope_v = vdupq_n_f32(A2_LEAKY_SLOPE);

        let lb0 = vdupq_n_f32(*l1x1_b.as_ptr());
        let lb1 = vdupq_n_f32(*l1x1_b.as_ptr().add(1));
        let lb2 = vdupq_n_f32(*l1x1_b.as_ptr().add(2));
        let lw0 = vcombine_f32(
            vld1_f32(l1x1_w.as_ptr()),
            vdup_n_f32(*l1x1_w.as_ptr().add(2)),
        );
        let lw1 = vcombine_f32(
            vld1_f32(l1x1_w.as_ptr().add(3)),
            vdup_n_f32(*l1x1_w.as_ptr().add(5)),
        );
        let lw2 = vcombine_f32(
            vld1_f32(l1x1_w.as_ptr().add(6)),
            vdup_n_f32(*l1x1_w.as_ptr().add(8)),
        );

        let n8 = num_frames & !7;
        let n4 = num_frames & !3;
        let mut f = 0usize;

        while f < n8 {
            let frame0 = frame_start + f;
            let mut acc_a = float32x4x3_t(b0, b1, b2);
            let mut acc_b = float32x4x3_t(b0, b1, b2);

            for k in 0..kernel {
                let taps_back = (kernel - 1 - k) * dilation;
                let hb = buf.add((frame0 - taps_back) * CH);
                let wk = w_ptr.add(k * 16);

                let ha = vld3q_f32(hb);
                let hb_v = vld3q_f32(hb.add(12));
                let w0 = vld1q_f32(wk);
                let w1 = vld1q_f32(wk.add(4));
                let w2 = vld1q_f32(wk.add(8));

                acc_a.0 = vfmaq_laneq_f32::<0>(acc_a.0, ha.0, w0);
                acc_a.1 = vfmaq_laneq_f32::<1>(acc_a.1, ha.0, w0);
                acc_a.2 = vfmaq_laneq_f32::<2>(acc_a.2, ha.0, w0);
                acc_b.0 = vfmaq_laneq_f32::<0>(acc_b.0, hb_v.0, w0);
                acc_b.1 = vfmaq_laneq_f32::<1>(acc_b.1, hb_v.0, w0);
                acc_b.2 = vfmaq_laneq_f32::<2>(acc_b.2, hb_v.0, w0);

                acc_a.0 = vfmaq_laneq_f32::<0>(acc_a.0, ha.1, w1);
                acc_a.1 = vfmaq_laneq_f32::<1>(acc_a.1, ha.1, w1);
                acc_a.2 = vfmaq_laneq_f32::<2>(acc_a.2, ha.1, w1);
                acc_b.0 = vfmaq_laneq_f32::<0>(acc_b.0, hb_v.1, w1);
                acc_b.1 = vfmaq_laneq_f32::<1>(acc_b.1, hb_v.1, w1);
                acc_b.2 = vfmaq_laneq_f32::<2>(acc_b.2, hb_v.1, w1);

                acc_a.0 = vfmaq_laneq_f32::<0>(acc_a.0, ha.2, w2);
                acc_a.1 = vfmaq_laneq_f32::<1>(acc_a.1, ha.2, w2);
                acc_a.2 = vfmaq_laneq_f32::<2>(acc_a.2, ha.2, w2);
                acc_b.0 = vfmaq_laneq_f32::<0>(acc_b.0, hb_v.2, w2);
                acc_b.1 = vfmaq_laneq_f32::<1>(acc_b.1, hb_v.2, w2);
                acc_b.2 = vfmaq_laneq_f32::<2>(acc_b.2, hb_v.2, w2);
            }

            // Mixin (cond_size == 1).
            let ca = vld1q_f32(cond_ptr.add(f));
            let cb = vld1q_f32(cond_ptr.add(f + 4));
            acc_a.0 = vfmaq_f32(acc_a.0, ca, mw0);
            acc_a.1 = vfmaq_f32(acc_a.1, ca, mw1);
            acc_a.2 = vfmaq_f32(acc_a.2, ca, mw2);
            acc_b.0 = vfmaq_f32(acc_b.0, cb, mw0);
            acc_b.1 = vfmaq_f32(acc_b.1, cb, mw1);
            acc_b.2 = vfmaq_f32(acc_b.2, cb, mw2);

            // Optional activation_pre_film (precomputed or live cond_size == 1).
            if FILM_MODE == FILM_LIVE_COND1 {
                let zero_v = vdupq_n_f32(0.0);
                let sc0 = vdupq_n_f32(bsc0_s);
                let sc1 = vdupq_n_f32(bsc1_s);
                let sc2 = vdupq_n_f32(bsc2_s);
                let sh0 = vdupq_n_f32(bsh0_s);
                let sh1 = vdupq_n_f32(bsh1_s);
                let sh2 = vdupq_n_f32(bsh2_s);
                let wsc0 = vdupq_n_f32(wsc0_s);
                let wsc1 = vdupq_n_f32(wsc1_s);
                let wsc2 = vdupq_n_f32(wsc2_s);
                let wsh0 = vdupq_n_f32(wsh0_s);
                let wsh1 = vdupq_n_f32(wsh1_s);
                let wsh2 = vdupq_n_f32(wsh2_s);

                let s0a = vaddq_f32(sc0, vaddq_f32(zero_v, vmulq_f32(wsc0, ca)));
                let s1a = vaddq_f32(sc1, vaddq_f32(zero_v, vmulq_f32(wsc1, ca)));
                let s2a = vaddq_f32(sc2, vaddq_f32(zero_v, vmulq_f32(wsc2, ca)));
                let t0a = vaddq_f32(sh0, vaddq_f32(zero_v, vmulq_f32(wsh0, ca)));
                let t1a = vaddq_f32(sh1, vaddq_f32(zero_v, vmulq_f32(wsh1, ca)));
                let t2a = vaddq_f32(sh2, vaddq_f32(zero_v, vmulq_f32(wsh2, ca)));
                acc_a.0 = vfmaq_f32(t0a, acc_a.0, s0a);
                acc_a.1 = vfmaq_f32(t1a, acc_a.1, s1a);
                acc_a.2 = vfmaq_f32(t2a, acc_a.2, s2a);

                let s0b = vaddq_f32(sc0, vaddq_f32(zero_v, vmulq_f32(wsc0, cb)));
                let s1b = vaddq_f32(sc1, vaddq_f32(zero_v, vmulq_f32(wsc1, cb)));
                let s2b = vaddq_f32(sc2, vaddq_f32(zero_v, vmulq_f32(wsc2, cb)));
                let t0b = vaddq_f32(sh0, vaddq_f32(zero_v, vmulq_f32(wsh0, cb)));
                let t1b = vaddq_f32(sh1, vaddq_f32(zero_v, vmulq_f32(wsh1, cb)));
                let t2b = vaddq_f32(sh2, vaddq_f32(zero_v, vmulq_f32(wsh2, cb)));
                acc_b.0 = vfmaq_f32(t0b, acc_b.0, s0b);
                acc_b.1 = vfmaq_f32(t1b, acc_b.1, s1b);
                acc_b.2 = vfmaq_f32(t2b, acc_b.2, s2b);
            } else if FILM_MODE == FILM_PRECOMPUTED {
                let sc0 = vdupq_n_f32(bsc0_s);
                let sc1 = vdupq_n_f32(bsc1_s);
                let sc2 = vdupq_n_f32(bsc2_s);
                let sh0 = vdupq_n_f32(bsh0_s);
                let sh1 = vdupq_n_f32(bsh1_s);
                let sh2 = vdupq_n_f32(bsh2_s);
                acc_a.0 = vfmaq_f32(sh0, acc_a.0, sc0);
                acc_a.1 = vfmaq_f32(sh1, acc_a.1, sc1);
                acc_a.2 = vfmaq_f32(sh2, acc_a.2, sc2);
                acc_b.0 = vfmaq_f32(sh0, acc_b.0, sc0);
                acc_b.1 = vfmaq_f32(sh1, acc_b.1, sc1);
                acc_b.2 = vfmaq_f32(sh2, acc_b.2, sc2);
            }

            // LeakyReLU(0.01).
            acc_a.0 = vmaxq_f32(acc_a.0, vmulq_f32(acc_a.0, slope_v));
            acc_a.1 = vmaxq_f32(acc_a.1, vmulq_f32(acc_a.1, slope_v));
            acc_a.2 = vmaxq_f32(acc_a.2, vmulq_f32(acc_a.2, slope_v));
            acc_b.0 = vmaxq_f32(acc_b.0, vmulq_f32(acc_b.0, slope_v));
            acc_b.1 = vmaxq_f32(acc_b.1, vmulq_f32(acc_b.1, slope_v));
            acc_b.2 = vmaxq_f32(acc_b.2, vmulq_f32(acc_b.2, slope_v));

            // Head accumulate.
            let hp_a = head_ptr.add((head_col + f) * CH);
            let hp_b = hp_a.add(12);
            if is_first {
                vst3q_f32(hp_a, acc_a);
                vst3q_f32(hp_b, acc_b);
            } else {
                let mut ha = vld3q_f32(hp_a);
                let mut hb = vld3q_f32(hp_b);
                ha.0 = vaddq_f32(ha.0, acc_a.0);
                ha.1 = vaddq_f32(ha.1, acc_a.1);
                ha.2 = vaddq_f32(ha.2, acc_a.2);
                hb.0 = vaddq_f32(hb.0, acc_b.0);
                hb.1 = vaddq_f32(hb.1, acc_b.1);
                hb.2 = vaddq_f32(hb.2, acc_b.2);
                vst3q_f32(hp_a, ha);
                vst3q_f32(hp_b, hb);
            }

            // L1x1 residual.
            if !is_last {
                let lp_a = lin_ptr.add(f * CH);
                let lp_b = lp_a.add(12);
                let mut la = vld3q_f32(lp_a);
                let mut lb = vld3q_f32(lp_b);

                let mut o0 = vfmaq_laneq_f32::<0>(lb0, acc_a.0, lw0);
                let mut o1 = vfmaq_laneq_f32::<1>(lb1, acc_a.0, lw0);
                let mut o2 = vfmaq_laneq_f32::<2>(lb2, acc_a.0, lw0);
                let mut p0 = vfmaq_laneq_f32::<0>(lb0, acc_b.0, lw0);
                let mut p1 = vfmaq_laneq_f32::<1>(lb1, acc_b.0, lw0);
                let mut p2 = vfmaq_laneq_f32::<2>(lb2, acc_b.0, lw0);

                o0 = vfmaq_laneq_f32::<0>(o0, acc_a.1, lw1);
                o1 = vfmaq_laneq_f32::<1>(o1, acc_a.1, lw1);
                o2 = vfmaq_laneq_f32::<2>(o2, acc_a.1, lw1);
                p0 = vfmaq_laneq_f32::<0>(p0, acc_b.1, lw1);
                p1 = vfmaq_laneq_f32::<1>(p1, acc_b.1, lw1);
                p2 = vfmaq_laneq_f32::<2>(p2, acc_b.1, lw1);

                o0 = vfmaq_laneq_f32::<0>(o0, acc_a.2, lw2);
                o1 = vfmaq_laneq_f32::<1>(o1, acc_a.2, lw2);
                o2 = vfmaq_laneq_f32::<2>(o2, acc_a.2, lw2);
                p0 = vfmaq_laneq_f32::<0>(p0, acc_b.2, lw2);
                p1 = vfmaq_laneq_f32::<1>(p1, acc_b.2, lw2);
                p2 = vfmaq_laneq_f32::<2>(p2, acc_b.2, lw2);

                la.0 = vaddq_f32(la.0, o0);
                la.1 = vaddq_f32(la.1, o1);
                la.2 = vaddq_f32(la.2, o2);
                lb.0 = vaddq_f32(lb.0, p0);
                lb.1 = vaddq_f32(lb.1, p1);
                lb.2 = vaddq_f32(lb.2, p2);
                vst3q_f32(lp_a, la);
                vst3q_f32(lp_b, lb);
            }

            f += 8;
        }

        while f < n4 {
            let frame0 = frame_start + f;
            let mut acc_a = float32x4x3_t(b0, b1, b2);

            for k in 0..kernel {
                let taps_back = (kernel - 1 - k) * dilation;
                let hb = buf.add((frame0 - taps_back) * CH);
                let wk = w_ptr.add(k * 16);

                let ha = vld3q_f32(hb);
                let w0 = vld1q_f32(wk);
                let w1 = vld1q_f32(wk.add(4));
                let w2 = vld1q_f32(wk.add(8));

                acc_a.0 = vfmaq_laneq_f32::<0>(acc_a.0, ha.0, w0);
                acc_a.1 = vfmaq_laneq_f32::<1>(acc_a.1, ha.0, w0);
                acc_a.2 = vfmaq_laneq_f32::<2>(acc_a.2, ha.0, w0);
                acc_a.0 = vfmaq_laneq_f32::<0>(acc_a.0, ha.1, w1);
                acc_a.1 = vfmaq_laneq_f32::<1>(acc_a.1, ha.1, w1);
                acc_a.2 = vfmaq_laneq_f32::<2>(acc_a.2, ha.1, w1);
                acc_a.0 = vfmaq_laneq_f32::<0>(acc_a.0, ha.2, w2);
                acc_a.1 = vfmaq_laneq_f32::<1>(acc_a.1, ha.2, w2);
                acc_a.2 = vfmaq_laneq_f32::<2>(acc_a.2, ha.2, w2);
            }

            let ca = vld1q_f32(cond_ptr.add(f));
            acc_a.0 = vfmaq_f32(acc_a.0, ca, mw0);
            acc_a.1 = vfmaq_f32(acc_a.1, ca, mw1);
            acc_a.2 = vfmaq_f32(acc_a.2, ca, mw2);

            if FILM_MODE == FILM_LIVE_COND1 {
                let zero_v = vdupq_n_f32(0.0);
                let sc0 = vdupq_n_f32(bsc0_s);
                let sc1 = vdupq_n_f32(bsc1_s);
                let sc2 = vdupq_n_f32(bsc2_s);
                let sh0 = vdupq_n_f32(bsh0_s);
                let sh1 = vdupq_n_f32(bsh1_s);
                let sh2 = vdupq_n_f32(bsh2_s);
                let wsc0 = vdupq_n_f32(wsc0_s);
                let wsc1 = vdupq_n_f32(wsc1_s);
                let wsc2 = vdupq_n_f32(wsc2_s);
                let wsh0 = vdupq_n_f32(wsh0_s);
                let wsh1 = vdupq_n_f32(wsh1_s);
                let wsh2 = vdupq_n_f32(wsh2_s);
                let s0a = vaddq_f32(sc0, vaddq_f32(zero_v, vmulq_f32(wsc0, ca)));
                let s1a = vaddq_f32(sc1, vaddq_f32(zero_v, vmulq_f32(wsc1, ca)));
                let s2a = vaddq_f32(sc2, vaddq_f32(zero_v, vmulq_f32(wsc2, ca)));
                let t0a = vaddq_f32(sh0, vaddq_f32(zero_v, vmulq_f32(wsh0, ca)));
                let t1a = vaddq_f32(sh1, vaddq_f32(zero_v, vmulq_f32(wsh1, ca)));
                let t2a = vaddq_f32(sh2, vaddq_f32(zero_v, vmulq_f32(wsh2, ca)));
                acc_a.0 = vfmaq_f32(t0a, acc_a.0, s0a);
                acc_a.1 = vfmaq_f32(t1a, acc_a.1, s1a);
                acc_a.2 = vfmaq_f32(t2a, acc_a.2, s2a);
            } else if FILM_MODE == FILM_PRECOMPUTED {
                let sc0 = vdupq_n_f32(bsc0_s);
                let sc1 = vdupq_n_f32(bsc1_s);
                let sc2 = vdupq_n_f32(bsc2_s);
                let sh0 = vdupq_n_f32(bsh0_s);
                let sh1 = vdupq_n_f32(bsh1_s);
                let sh2 = vdupq_n_f32(bsh2_s);
                acc_a.0 = vfmaq_f32(sh0, acc_a.0, sc0);
                acc_a.1 = vfmaq_f32(sh1, acc_a.1, sc1);
                acc_a.2 = vfmaq_f32(sh2, acc_a.2, sc2);
            }

            acc_a.0 = vmaxq_f32(acc_a.0, vmulq_f32(acc_a.0, slope_v));
            acc_a.1 = vmaxq_f32(acc_a.1, vmulq_f32(acc_a.1, slope_v));
            acc_a.2 = vmaxq_f32(acc_a.2, vmulq_f32(acc_a.2, slope_v));

            let hp_a = head_ptr.add((head_col + f) * CH);
            if is_first {
                vst3q_f32(hp_a, acc_a);
            } else {
                let mut ha = vld3q_f32(hp_a);
                ha.0 = vaddq_f32(ha.0, acc_a.0);
                ha.1 = vaddq_f32(ha.1, acc_a.1);
                ha.2 = vaddq_f32(ha.2, acc_a.2);
                vst3q_f32(hp_a, ha);
            }

            if !is_last {
                let lp_a = lin_ptr.add(f * CH);
                let mut la = vld3q_f32(lp_a);
                let o0 = vfmaq_laneq_f32::<0>(
                    vfmaq_laneq_f32::<0>(vfmaq_laneq_f32::<0>(lb0, acc_a.0, lw0), acc_a.1, lw1),
                    acc_a.2,
                    lw2,
                );
                let o1 = vfmaq_laneq_f32::<1>(
                    vfmaq_laneq_f32::<1>(vfmaq_laneq_f32::<1>(lb1, acc_a.0, lw0), acc_a.1, lw1),
                    acc_a.2,
                    lw2,
                );
                let o2 = vfmaq_laneq_f32::<2>(
                    vfmaq_laneq_f32::<2>(vfmaq_laneq_f32::<2>(lb2, acc_a.0, lw0), acc_a.1, lw1),
                    acc_a.2,
                    lw2,
                );
                la.0 = vaddq_f32(la.0, o0);
                la.1 = vaddq_f32(la.1, o1);
                la.2 = vaddq_f32(la.2, o2);
                vst3q_f32(lp_a, la);
            }

            f += 4;
        }

        for f in n4..num_frames {
            let frame_idx = frame_start + f;
            let mut z0 = *conv.bias.as_ptr();
            let mut z1 = *conv.bias.as_ptr().add(1);
            let mut z2 = *conv.bias.as_ptr().add(2);
            for k in 0..kernel {
                let taps_back = (kernel - 1 - k) * dilation;
                let hb = buf.add((frame_idx - taps_back) * CH);
                let wk = w_ptr.add(k * 16);
                let h0 = *hb;
                let h1 = *hb.add(1);
                let h2 = *hb.add(2);
                z0 = (*wk).mul_add(h0, z0);
                z1 = (*wk.add(1)).mul_add(h0, z1);
                z2 = (*wk.add(2)).mul_add(h0, z2);
                z0 = (*wk.add(4)).mul_add(h1, z0);
                z1 = (*wk.add(5)).mul_add(h1, z1);
                z2 = (*wk.add(6)).mul_add(h1, z2);
                z0 = (*wk.add(8)).mul_add(h2, z0);
                z1 = (*wk.add(9)).mul_add(h2, z1);
                z2 = (*wk.add(10)).mul_add(h2, z2);
            }
            let c0 = *cond_ptr.add(f);
            z0 = (*mixin_w.as_ptr()).mul_add(c0, z0);
            z1 = (*mixin_w.as_ptr().add(1)).mul_add(c0, z1);
            z2 = (*mixin_w.as_ptr().add(2)).mul_add(c0, z2);
            if FILM_MODE == FILM_LIVE_COND1 {
                let s0 = bsc0_s + (0.0f32 + wsc0_s * c0);
                let s1 = bsc1_s + (0.0f32 + wsc1_s * c0);
                let s2 = bsc2_s + (0.0f32 + wsc2_s * c0);
                let t0 = bsh0_s + (0.0f32 + wsh0_s * c0);
                let t1 = bsh1_s + (0.0f32 + wsh1_s * c0);
                let t2 = bsh2_s + (0.0f32 + wsh2_s * c0);
                z0 = z0.mul_add(s0, t0);
                z1 = z1.mul_add(s1, t1);
                z2 = z2.mul_add(s2, t2);
            } else if FILM_MODE == FILM_PRECOMPUTED {
                z0 = z0.mul_add(bsc0_s, bsh0_s);
                z1 = z1.mul_add(bsc1_s, bsh1_s);
                z2 = z2.mul_add(bsc2_s, bsh2_s);
            }
            if z0 < 0.0 {
                z0 *= A2_LEAKY_SLOPE;
            }
            if z1 < 0.0 {
                z1 *= A2_LEAKY_SLOPE;
            }
            if z2 < 0.0 {
                z2 *= A2_LEAKY_SLOPE;
            }
            let hp = head_ptr.add((head_col + f) * CH);
            if is_first {
                *hp = z0;
                *hp.add(1) = z1;
                *hp.add(2) = z2;
            } else {
                *hp += z0;
                *hp.add(1) += z1;
                *hp.add(2) += z2;
            }
            if !is_last {
                let lp = lin_ptr.add(f * CH);
                for oc in 0..CH {
                    let sum = (*l1x1_w.as_ptr().add(6 + oc)).mul_add(
                        z2,
                        (*l1x1_w.as_ptr().add(3 + oc)).mul_add(
                            z1,
                            (*l1x1_w.as_ptr().add(oc)).mul_add(z0, *l1x1_b.as_ptr().add(oc)),
                        ),
                    );
                    *lp.add(oc) += sum;
                }
            }
        }
    }
}
