// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use std::arch::aarch64::{float32x4_t, vfmaq_laneq_f32, vld1q_f32, vst1q_f32};

/// One 8-frame tile of [`conv1d_ch8_t8_avx2`](super::conv1d_ch8_t8_avx2).
///
/// Keeps the AVX2 kernel's 16 independent accumulator chains (8 frames x
/// 2 output halves), which the FMA pipes need to stay busy, but loads
/// the history as vectors (each frame's input channels 0-3, then 4-7)
/// and applies it with lane FMAs, instead of 64 scalar loads per tap.
/// 16 accumulators + 8 history + 2 weight registers: no spills. The
/// accumulation order (taps, then input channels) matches the AVX2
/// kernel, so results are bit-identical.
///
/// # Safety
/// As for `conv1d_ch8_t8_avx2` for the tile starting at `frame0`:
/// `weights` holds `kernel * 64` values, `bias` 8, the history for
/// every tap of frames `frame0..frame0 + 8` is readable from `buf`, and
/// `out` has room for 64 values.
#[target_feature(enable = "neon")]
pub(super) unsafe fn ch8_tile(
    weights: *const f32,
    bias: *const f32,
    buf: *const f32,
    frame0: isize,
    dilation: isize,
    kernel: usize,
    out: *mut f32,
) {
    let b = [vld1q_f32(bias), vld1q_f32(bias.add(4))];
    let mut acc: [[float32x4_t; 2]; 8] = [b; 8];
    let k_i = kernel as isize;
    for k in 0..kernel {
        let taps_back = k_i - 1 - k as isize;
        // Defensive clamp, as in the AVX2 kernel.
        let tap0 = (frame0 - dilation * taps_back).max(0);
        let hb = buf.offset(tap0 * 8);
        let wk = weights.add(k * 64);
        // Input channel `cp` is lane `lane` of `h[frame]`.
        macro_rules! input_channel {
            ($h:ident, $cp:literal, $lane:literal) => {{
                let w0 = vld1q_f32(wk.add($cp * 8));
                let w1 = vld1q_f32(wk.add($cp * 8 + 4));
                for j in 0..8 {
                    acc[j][0] = vfmaq_laneq_f32::<$lane>(acc[j][0], w0, $h[j]);
                    acc[j][1] = vfmaq_laneq_f32::<$lane>(acc[j][1], w1, $h[j]);
                }
            }};
        }
        let low: [float32x4_t; 8] = core::array::from_fn(|j| vld1q_f32(hb.add(j * 8)));
        input_channel!(low, 0, 0);
        input_channel!(low, 1, 1);
        input_channel!(low, 2, 2);
        input_channel!(low, 3, 3);
        let high: [float32x4_t; 8] = core::array::from_fn(|j| vld1q_f32(hb.add(j * 8 + 4)));
        input_channel!(high, 4, 0);
        input_channel!(high, 5, 1);
        input_channel!(high, 6, 2);
        input_channel!(high, 7, 3);
    }
    for (j, a) in acc.iter().enumerate() {
        vst1q_f32(out.add(j * 8), a[0]);
        vst1q_f32(out.add(j * 8 + 4), a[1]);
    }
}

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
unsafe fn l1x1_tile3_ch8_neon(
    z: [[float32x4_t; 2]; 3],
    l1x1_w: *const f32,
    lb0: float32x4_t,
    lb1: float32x4_t,
    lin: *mut f32,
) {
    use core::arch::aarch64::vaddq_f32;
    let mut out: [[float32x4_t; 2]; 3] = [[lb0, lb1]; 3];
    macro_rules! step_half {
        ($half:literal, $u_base:literal, $lane:literal) => {{
            let w0 = vld1q_f32(l1x1_w.add(($u_base + $lane) * 8));
            let w1 = vld1q_f32(l1x1_w.add(($u_base + $lane) * 8 + 4));
            for j in 0..3 {
                out[j][0] = vfmaq_laneq_f32::<$lane>(out[j][0], w0, z[j][$half]);
                out[j][1] = vfmaq_laneq_f32::<$lane>(out[j][1], w1, z[j][$half]);
            }
        }};
    }
    step_half!(0, 0, 0);
    step_half!(0, 0, 1);
    step_half!(0, 0, 2);
    step_half!(0, 0, 3);
    step_half!(1, 4, 0);
    step_half!(1, 4, 1);
    step_half!(1, 4, 2);
    step_half!(1, 4, 3);

    for (j, o) in out.iter().enumerate() {
        let p = lin.add(j * 8);
        vst1q_f32(p, vaddq_f32(vld1q_f32(p), o[0]));
        vst1q_f32(p.add(4), vaddq_f32(vld1q_f32(p.add(4)), o[1]));
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn l1x1_tile4_ch8_neon(
    z: [[float32x4_t; 2]; 4],
    l1x1_w: *const f32,
    lb0: float32x4_t,
    lb1: float32x4_t,
    lin: *mut f32,
) {
    use core::arch::aarch64::vaddq_f32;
    let mut out: [[float32x4_t; 2]; 4] = [[lb0, lb1]; 4];
    macro_rules! step_half {
        ($half:literal, $u_base:literal, $lane:literal) => {{
            let w0 = vld1q_f32(l1x1_w.add(($u_base + $lane) * 8));
            let w1 = vld1q_f32(l1x1_w.add(($u_base + $lane) * 8 + 4));
            for j in 0..4 {
                out[j][0] = vfmaq_laneq_f32::<$lane>(out[j][0], w0, z[j][$half]);
                out[j][1] = vfmaq_laneq_f32::<$lane>(out[j][1], w1, z[j][$half]);
            }
        }};
    }
    step_half!(0, 0, 0);
    step_half!(0, 0, 1);
    step_half!(0, 0, 2);
    step_half!(0, 0, 3);
    step_half!(1, 4, 0);
    step_half!(1, 4, 1);
    step_half!(1, 4, 2);
    step_half!(1, 4, 3);

    for (j, o) in out.iter().enumerate() {
        let p = lin.add(j * 8);
        vst1q_f32(p, vaddq_f32(vld1q_f32(p), o[0]));
        vst1q_f32(p.add(4), vaddq_f32(vld1q_f32(p.add(4)), o[1]));
    }
}

/// Fused AArch64 NEON CH=8 layer forward pass:
/// dilated conv → mixin → optional `activation_pre_film` (precomputed or
/// live `cond_size == 1`) → LeakyReLU(0.01) → head accumulate → L1x1 residual,
/// completely in registers with zero intermediate `z_buf` memory traffic.
#[inline]
#[target_feature(enable = "neon")]
pub(super) unsafe fn layer_forward_ch8_fused_neon(
    conv: &super::A2Conv1dCh8,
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
            ActPreFilmNeon::None => layer_forward_ch8_fused_neon_impl::<FILM_NONE>(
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
                layer_forward_ch8_fused_neon_impl::<FILM_PRECOMPUTED>(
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
                layer_forward_ch8_fused_neon_impl::<FILM_LIVE_COND1>(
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
unsafe fn layer_forward_ch8_fused_neon_impl<const FILM_MODE: u8>(
    conv: &super::A2Conv1dCh8,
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
    use crate::models::a2::params::A2_LEAKY_SLOPE;
    use core::arch::aarch64::{
        vaddq_f32, vdupq_n_f32, vfmaq_f32, vmaxq_f32, vmulq_f32, vmulq_laneq_f32,
    };

    const CH: usize = 8;
    if num_frames == 0 {
        return;
    }
    let kernel = conv.kernel;
    let dilation = conv.dilation;
    let dilation_i = dilation as isize;
    let k_i = kernel as isize;
    if conv.weights.len() < kernel * 64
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
    let l1x1_w_ptr = l1x1_w.as_ptr();

    let lookback_opt = kernel
        .checked_sub(1)
        .and_then(|km1| km1.checked_mul(dilation));
    let unclamped = matches!(lookback_opt, Some(lb) if frame_start >= lb);
    let lookback = lookback_opt.unwrap_or(0);

    // SAFETY: all slice lengths are validated above; `unclamped` guarantees
    // `frame_start >= (kernel - 1) * dilation`, and the clamped path defensively
    // clamps `tap >= 0`, keeping every load/store strictly in bounds.
    unsafe {
        let bias_pair = [
            vld1q_f32(conv.bias.as_ptr()),
            vld1q_f32(conv.bias.as_ptr().add(4)),
        ];
        let mw0 = vld1q_f32(mixin_w.as_ptr());
        let mw1 = vld1q_f32(mixin_w.as_ptr().add(4));
        let slope_v = vdupq_n_f32(A2_LEAKY_SLOPE);
        let lb0 = vld1q_f32(l1x1_b.as_ptr());
        let lb1 = vld1q_f32(l1x1_b.as_ptr().add(4));

        let (sc_ptr, sh_ptr, wsc_ptr, wsh_ptr, has_shift) = if FILM_MODE == FILM_PRECOMPUTED {
            match act_pre_film {
                ActPreFilmNeon::Precomputed { scale, shift } => (
                    scale.as_ptr(),
                    shift.as_ptr(),
                    core::ptr::null::<f32>(),
                    core::ptr::null::<f32>(),
                    true,
                ),
                _ => return,
            }
        } else if FILM_MODE == FILM_LIVE_COND1 {
            match act_pre_film {
                ActPreFilmNeon::LiveCond1 {
                    weights,
                    bias,
                    has_shift,
                } => (
                    bias.as_ptr(),
                    if has_shift {
                        bias.as_ptr().add(CH)
                    } else {
                        core::ptr::null()
                    },
                    weights.as_ptr(),
                    if has_shift {
                        weights.as_ptr().add(CH)
                    } else {
                        core::ptr::null()
                    },
                    has_shift,
                ),
                _ => return,
            }
        } else {
            (
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null(),
                false,
            )
        };

        let mut f = 0usize;

        // T=6 main loop: 12 acc + 12 history + 2 weight = 26 Q-regs (zero spills
        // even when LLVM pairs low+high loads into `ldp`), with unclamped pointer
        // stepping and by-value L1x1 halves.
        while f + 6 <= num_frames {
            let mut acc: [[float32x4_t; 2]; 6] = [bias_pair; 6];

            if unclamped {
                let mut hb = buf.add((frame_start + f - lookback) * CH);
                let mut wk = w_ptr;
                let step_h = dilation * CH;
                for k in 0..kernel {
                    macro_rules! input_channel6 {
                        ($h:ident, $cp:literal, $lane:literal) => {{
                            let w0 = vld1q_f32(wk.add($cp * 8));
                            let w1 = vld1q_f32(wk.add($cp * 8 + 4));
                            for j in 0..6 {
                                acc[j][0] = vfmaq_laneq_f32::<$lane>(acc[j][0], w0, $h[j]);
                                acc[j][1] = vfmaq_laneq_f32::<$lane>(acc[j][1], w1, $h[j]);
                            }
                        }};
                    }
                    let low: [float32x4_t; 6] = core::array::from_fn(|j| vld1q_f32(hb.add(j * 8)));
                    input_channel6!(low, 0, 0);
                    input_channel6!(low, 1, 1);
                    input_channel6!(low, 2, 2);
                    input_channel6!(low, 3, 3);
                    let high: [float32x4_t; 6] =
                        core::array::from_fn(|j| vld1q_f32(hb.add(j * 8 + 4)));
                    input_channel6!(high, 4, 0);
                    input_channel6!(high, 5, 1);
                    input_channel6!(high, 6, 2);
                    input_channel6!(high, 7, 3);
                    if k + 1 < kernel {
                        hb = hb.add(step_h);
                        wk = wk.add(64);
                    }
                }
            } else {
                let frame0 = (frame_start + f) as isize;
                for k in 0..kernel {
                    let taps_back = k_i - 1 - k as isize;
                    let tap0 = (frame0 - dilation_i * taps_back).max(0);
                    let hb = buf.offset(tap0 * 8);
                    let wk = w_ptr.add(k * 64);
                    macro_rules! input_channel6c {
                        ($h:ident, $cp:literal, $lane:literal) => {{
                            let w0 = vld1q_f32(wk.add($cp * 8));
                            let w1 = vld1q_f32(wk.add($cp * 8 + 4));
                            for j in 0..6 {
                                acc[j][0] = vfmaq_laneq_f32::<$lane>(acc[j][0], w0, $h[j]);
                                acc[j][1] = vfmaq_laneq_f32::<$lane>(acc[j][1], w1, $h[j]);
                            }
                        }};
                    }
                    let low: [float32x4_t; 6] = core::array::from_fn(|j| vld1q_f32(hb.add(j * 8)));
                    input_channel6c!(low, 0, 0);
                    input_channel6c!(low, 1, 1);
                    input_channel6c!(low, 2, 2);
                    input_channel6c!(low, 3, 3);
                    let high: [float32x4_t; 6] =
                        core::array::from_fn(|j| vld1q_f32(hb.add(j * 8 + 4)));
                    input_channel6c!(high, 4, 0);
                    input_channel6c!(high, 5, 1);
                    input_channel6c!(high, 6, 2);
                    input_channel6c!(high, 7, 3);
                }
            }

            // Mixin (cond_size == 1): separate mul + add to stay bit-identical with
            // `layer_forward_ch8_block`'s isolated mixin path.
            let c0 = vld1q_f32(cond_ptr.add(f));
            let c4 = vdupq_n_f32(*cond_ptr.add(f + 4));
            let c5 = vdupq_n_f32(*cond_ptr.add(f + 5));
            macro_rules! mixin_lane6 {
                ($j:literal, $lane:literal) => {{
                    acc[$j][0] = vaddq_f32(acc[$j][0], vmulq_laneq_f32::<$lane>(mw0, c0));
                    acc[$j][1] = vaddq_f32(acc[$j][1], vmulq_laneq_f32::<$lane>(mw1, c0));
                }};
            }
            mixin_lane6!(0, 0);
            mixin_lane6!(1, 1);
            mixin_lane6!(2, 2);
            mixin_lane6!(3, 3);
            acc[4][0] = vaddq_f32(acc[4][0], vmulq_f32(mw0, c4));
            acc[4][1] = vaddq_f32(acc[4][1], vmulq_f32(mw1, c4));
            acc[5][0] = vaddq_f32(acc[5][0], vmulq_f32(mw0, c5));
            acc[5][1] = vaddq_f32(acc[5][1], vmulq_f32(mw1, c5));

            // Optional activation_pre_film + LeakyReLU(0.01).
            if FILM_MODE == FILM_PRECOMPUTED {
                let sc0 = vld1q_f32(sc_ptr);
                let sc1 = vld1q_f32(sc_ptr.add(4));
                let sh0 = vld1q_f32(sh_ptr);
                let sh1 = vld1q_f32(sh_ptr.add(4));
                for a in &mut acc {
                    a[0] = vfmaq_f32(sh0, a[0], sc0);
                    a[1] = vfmaq_f32(sh1, a[1], sc1);
                }
            } else if FILM_MODE == FILM_LIVE_COND1 {
                let zero_v = vdupq_n_f32(0.0);
                let bsc0 = vld1q_f32(sc_ptr);
                let bsc1 = vld1q_f32(sc_ptr.add(4));
                let wsc0 = vld1q_f32(wsc_ptr);
                let wsc1 = vld1q_f32(wsc_ptr.add(4));
                let (bsh0, bsh1, wsh0, wsh1) = if has_shift {
                    (
                        vld1q_f32(sh_ptr),
                        vld1q_f32(sh_ptr.add(4)),
                        vld1q_f32(wsh_ptr),
                        vld1q_f32(wsh_ptr.add(4)),
                    )
                } else {
                    (zero_v, zero_v, zero_v, zero_v)
                };
                macro_rules! live_film_lane6 {
                    ($j:literal, $lane:literal) => {{
                        let s0 =
                            vaddq_f32(bsc0, vaddq_f32(zero_v, vmulq_laneq_f32::<$lane>(wsc0, c0)));
                        let s1 =
                            vaddq_f32(bsc1, vaddq_f32(zero_v, vmulq_laneq_f32::<$lane>(wsc1, c0)));
                        let t0 =
                            vaddq_f32(bsh0, vaddq_f32(zero_v, vmulq_laneq_f32::<$lane>(wsh0, c0)));
                        let t1 =
                            vaddq_f32(bsh1, vaddq_f32(zero_v, vmulq_laneq_f32::<$lane>(wsh1, c0)));
                        acc[$j][0] = vfmaq_f32(t0, acc[$j][0], s0);
                        acc[$j][1] = vfmaq_f32(t1, acc[$j][1], s1);
                    }};
                }
                live_film_lane6!(0, 0);
                live_film_lane6!(1, 1);
                live_film_lane6!(2, 2);
                live_film_lane6!(3, 3);
                for (j, cv) in [(4usize, c4), (5usize, c5)] {
                    let s0 = vaddq_f32(bsc0, vaddq_f32(zero_v, vmulq_f32(wsc0, cv)));
                    let s1 = vaddq_f32(bsc1, vaddq_f32(zero_v, vmulq_f32(wsc1, cv)));
                    let t0 = vaddq_f32(bsh0, vaddq_f32(zero_v, vmulq_f32(wsh0, cv)));
                    let t1 = vaddq_f32(bsh1, vaddq_f32(zero_v, vmulq_f32(wsh1, cv)));
                    acc[j][0] = vfmaq_f32(t0, acc[j][0], s0);
                    acc[j][1] = vfmaq_f32(t1, acc[j][1], s1);
                }
            }

            for a in &mut acc {
                a[0] = vmaxq_f32(a[0], vmulq_f32(a[0], slope_v));
                a[1] = vmaxq_f32(a[1], vmulq_f32(a[1], slope_v));
            }

            // Head accumulate.
            if is_first {
                for (j, a) in acc.iter().enumerate() {
                    let hp = head_ptr.add((head_col + f + j) * CH);
                    vst1q_f32(hp, a[0]);
                    vst1q_f32(hp.add(4), a[1]);
                }
            } else {
                for (j, a) in acc.iter().enumerate() {
                    let hp = head_ptr.add((head_col + f + j) * CH);
                    vst1q_f32(hp, vaddq_f32(vld1q_f32(hp), a[0]));
                    vst1q_f32(hp.add(4), vaddq_f32(vld1q_f32(hp.add(4)), a[1]));
                }
            }

            // L1x1 residual: two register-resident T=3 halves passed by value.
            if !is_last {
                let lo_half = [acc[0], acc[1], acc[2]];
                let hi_half = [acc[3], acc[4], acc[5]];
                l1x1_tile3_ch8_neon(lo_half, l1x1_w_ptr, lb0, lb1, lin_ptr.add(f * CH));
                l1x1_tile3_ch8_neon(hi_half, l1x1_w_ptr, lb0, lb1, lin_ptr.add((f + 3) * CH));
            }

            f += 6;
        }

        // T=4 remainder (handles 64 % 6 == 4 with zero scalar tail for 64/128-frame blocks).
        if f + 4 <= num_frames {
            let mut acc: [[float32x4_t; 2]; 4] = [bias_pair; 4];

            if unclamped {
                let mut hb = buf.add((frame_start + f - lookback) * CH);
                let mut wk = w_ptr;
                let step_h = dilation * CH;
                for k in 0..kernel {
                    macro_rules! input_channel4 {
                        ($h:ident, $cp:literal, $lane:literal) => {{
                            let w0 = vld1q_f32(wk.add($cp * 8));
                            let w1 = vld1q_f32(wk.add($cp * 8 + 4));
                            for j in 0..4 {
                                acc[j][0] = vfmaq_laneq_f32::<$lane>(acc[j][0], w0, $h[j]);
                                acc[j][1] = vfmaq_laneq_f32::<$lane>(acc[j][1], w1, $h[j]);
                            }
                        }};
                    }
                    let low: [float32x4_t; 4] = core::array::from_fn(|j| vld1q_f32(hb.add(j * 8)));
                    input_channel4!(low, 0, 0);
                    input_channel4!(low, 1, 1);
                    input_channel4!(low, 2, 2);
                    input_channel4!(low, 3, 3);
                    let high: [float32x4_t; 4] =
                        core::array::from_fn(|j| vld1q_f32(hb.add(j * 8 + 4)));
                    input_channel4!(high, 4, 0);
                    input_channel4!(high, 5, 1);
                    input_channel4!(high, 6, 2);
                    input_channel4!(high, 7, 3);
                    if k + 1 < kernel {
                        hb = hb.add(step_h);
                        wk = wk.add(64);
                    }
                }
            } else {
                let frame0 = (frame_start + f) as isize;
                for k in 0..kernel {
                    let taps_back = k_i - 1 - k as isize;
                    let tap0 = (frame0 - dilation_i * taps_back).max(0);
                    let hb = buf.offset(tap0 * 8);
                    let wk = w_ptr.add(k * 64);
                    macro_rules! input_channel4c {
                        ($h:ident, $cp:literal, $lane:literal) => {{
                            let w0 = vld1q_f32(wk.add($cp * 8));
                            let w1 = vld1q_f32(wk.add($cp * 8 + 4));
                            for j in 0..4 {
                                acc[j][0] = vfmaq_laneq_f32::<$lane>(acc[j][0], w0, $h[j]);
                                acc[j][1] = vfmaq_laneq_f32::<$lane>(acc[j][1], w1, $h[j]);
                            }
                        }};
                    }
                    let low: [float32x4_t; 4] = core::array::from_fn(|j| vld1q_f32(hb.add(j * 8)));
                    input_channel4c!(low, 0, 0);
                    input_channel4c!(low, 1, 1);
                    input_channel4c!(low, 2, 2);
                    input_channel4c!(low, 3, 3);
                    let high: [float32x4_t; 4] =
                        core::array::from_fn(|j| vld1q_f32(hb.add(j * 8 + 4)));
                    input_channel4c!(high, 4, 0);
                    input_channel4c!(high, 5, 1);
                    input_channel4c!(high, 6, 2);
                    input_channel4c!(high, 7, 3);
                }
            }

            let c0 = vld1q_f32(cond_ptr.add(f));
            macro_rules! mixin_lane4 {
                ($j:literal, $lane:literal) => {{
                    acc[$j][0] = vaddq_f32(acc[$j][0], vmulq_laneq_f32::<$lane>(mw0, c0));
                    acc[$j][1] = vaddq_f32(acc[$j][1], vmulq_laneq_f32::<$lane>(mw1, c0));
                }};
            }
            mixin_lane4!(0, 0);
            mixin_lane4!(1, 1);
            mixin_lane4!(2, 2);
            mixin_lane4!(3, 3);

            if FILM_MODE == FILM_PRECOMPUTED {
                let sc0 = vld1q_f32(sc_ptr);
                let sc1 = vld1q_f32(sc_ptr.add(4));
                let sh0 = vld1q_f32(sh_ptr);
                let sh1 = vld1q_f32(sh_ptr.add(4));
                for a in &mut acc {
                    a[0] = vfmaq_f32(sh0, a[0], sc0);
                    a[1] = vfmaq_f32(sh1, a[1], sc1);
                }
            } else if FILM_MODE == FILM_LIVE_COND1 {
                let zero_v = vdupq_n_f32(0.0);
                let bsc0 = vld1q_f32(sc_ptr);
                let bsc1 = vld1q_f32(sc_ptr.add(4));
                let wsc0 = vld1q_f32(wsc_ptr);
                let wsc1 = vld1q_f32(wsc_ptr.add(4));
                let (bsh0, bsh1, wsh0, wsh1) = if has_shift {
                    (
                        vld1q_f32(sh_ptr),
                        vld1q_f32(sh_ptr.add(4)),
                        vld1q_f32(wsh_ptr),
                        vld1q_f32(wsh_ptr.add(4)),
                    )
                } else {
                    (zero_v, zero_v, zero_v, zero_v)
                };
                macro_rules! live_film_lane4 {
                    ($j:literal, $lane:literal) => {{
                        let s0 =
                            vaddq_f32(bsc0, vaddq_f32(zero_v, vmulq_laneq_f32::<$lane>(wsc0, c0)));
                        let s1 =
                            vaddq_f32(bsc1, vaddq_f32(zero_v, vmulq_laneq_f32::<$lane>(wsc1, c0)));
                        let t0 =
                            vaddq_f32(bsh0, vaddq_f32(zero_v, vmulq_laneq_f32::<$lane>(wsh0, c0)));
                        let t1 =
                            vaddq_f32(bsh1, vaddq_f32(zero_v, vmulq_laneq_f32::<$lane>(wsh1, c0)));
                        acc[$j][0] = vfmaq_f32(t0, acc[$j][0], s0);
                        acc[$j][1] = vfmaq_f32(t1, acc[$j][1], s1);
                    }};
                }
                live_film_lane4!(0, 0);
                live_film_lane4!(1, 1);
                live_film_lane4!(2, 2);
                live_film_lane4!(3, 3);
            }

            for a in &mut acc {
                a[0] = vmaxq_f32(a[0], vmulq_f32(a[0], slope_v));
                a[1] = vmaxq_f32(a[1], vmulq_f32(a[1], slope_v));
            }

            if is_first {
                for (j, a) in acc.iter().enumerate() {
                    let hp = head_ptr.add((head_col + f + j) * CH);
                    vst1q_f32(hp, a[0]);
                    vst1q_f32(hp.add(4), a[1]);
                }
            } else {
                for (j, a) in acc.iter().enumerate() {
                    let hp = head_ptr.add((head_col + f + j) * CH);
                    vst1q_f32(hp, vaddq_f32(vld1q_f32(hp), a[0]));
                    vst1q_f32(hp.add(4), vaddq_f32(vld1q_f32(hp.add(4)), a[1]));
                }
            }

            if !is_last {
                l1x1_tile4_ch8_neon(acc, l1x1_w_ptr, lb0, lb1, lin_ptr.add(f * CH));
            }

            f += 4;
        }

        // Vectorized single-frame tail (`0..3` remaining frames).
        while f < num_frames {
            let frame_idx = (frame_start + f) as isize;
            let mut a0 = bias_pair[0];
            let mut a1 = bias_pair[1];
            for k in 0..kernel {
                let taps_back = k_i - 1 - k as isize;
                let tap = (frame_idx - dilation_i * taps_back).max(0);
                let hb = buf.offset(tap * 8);
                let wk = w_ptr.add(k * 64);
                let h_lo = vld1q_f32(hb);
                let h_hi = vld1q_f32(hb.add(4));
                macro_rules! tail_ch {
                    ($h:ident, $cp:literal, $lane:literal) => {{
                        a0 = vfmaq_laneq_f32::<$lane>(a0, vld1q_f32(wk.add($cp * 8)), $h);
                        a1 = vfmaq_laneq_f32::<$lane>(a1, vld1q_f32(wk.add($cp * 8 + 4)), $h);
                    }};
                }
                tail_ch!(h_lo, 0, 0);
                tail_ch!(h_lo, 1, 1);
                tail_ch!(h_lo, 2, 2);
                tail_ch!(h_lo, 3, 3);
                tail_ch!(h_hi, 4, 0);
                tail_ch!(h_hi, 5, 1);
                tail_ch!(h_hi, 6, 2);
                tail_ch!(h_hi, 7, 3);
            }

            let cv = vdupq_n_f32(*cond_ptr.add(f));
            a0 = vaddq_f32(a0, vmulq_f32(mw0, cv));
            a1 = vaddq_f32(a1, vmulq_f32(mw1, cv));
            if FILM_MODE == FILM_PRECOMPUTED {
                a0 = vfmaq_f32(vld1q_f32(sh_ptr), a0, vld1q_f32(sc_ptr));
                a1 = vfmaq_f32(vld1q_f32(sh_ptr.add(4)), a1, vld1q_f32(sc_ptr.add(4)));
            } else if FILM_MODE == FILM_LIVE_COND1 {
                let zero_v = vdupq_n_f32(0.0);
                let bsc0 = vld1q_f32(sc_ptr);
                let bsc1 = vld1q_f32(sc_ptr.add(4));
                let wsc0 = vld1q_f32(wsc_ptr);
                let wsc1 = vld1q_f32(wsc_ptr.add(4));
                let (bsh0, bsh1, wsh0, wsh1) = if has_shift {
                    (
                        vld1q_f32(sh_ptr),
                        vld1q_f32(sh_ptr.add(4)),
                        vld1q_f32(wsh_ptr),
                        vld1q_f32(wsh_ptr.add(4)),
                    )
                } else {
                    (zero_v, zero_v, zero_v, zero_v)
                };
                let s0 = vaddq_f32(bsc0, vaddq_f32(zero_v, vmulq_f32(wsc0, cv)));
                let s1 = vaddq_f32(bsc1, vaddq_f32(zero_v, vmulq_f32(wsc1, cv)));
                let t0 = vaddq_f32(bsh0, vaddq_f32(zero_v, vmulq_f32(wsh0, cv)));
                let t1 = vaddq_f32(bsh1, vaddq_f32(zero_v, vmulq_f32(wsh1, cv)));
                a0 = vfmaq_f32(t0, a0, s0);
                a1 = vfmaq_f32(t1, a1, s1);
            }
            a0 = vmaxq_f32(a0, vmulq_f32(a0, slope_v));
            a1 = vmaxq_f32(a1, vmulq_f32(a1, slope_v));

            let hp = head_ptr.add((head_col + f) * CH);
            if is_first {
                vst1q_f32(hp, a0);
                vst1q_f32(hp.add(4), a1);
            } else {
                vst1q_f32(hp, vaddq_f32(vld1q_f32(hp), a0));
                vst1q_f32(hp.add(4), vaddq_f32(vld1q_f32(hp.add(4)), a1));
            }

            if !is_last {
                let mut o0 = lb0;
                let mut o1 = lb1;
                macro_rules! tail_l1x1 {
                    ($zv:ident, $u_base:literal, $lane:literal) => {{
                        o0 = vfmaq_laneq_f32::<$lane>(
                            o0,
                            vld1q_f32(l1x1_w_ptr.add(($u_base + $lane) * 8)),
                            $zv,
                        );
                        o1 = vfmaq_laneq_f32::<$lane>(
                            o1,
                            vld1q_f32(l1x1_w_ptr.add(($u_base + $lane) * 8 + 4)),
                            $zv,
                        );
                    }};
                }
                tail_l1x1!(a0, 0, 0);
                tail_l1x1!(a0, 0, 1);
                tail_l1x1!(a0, 0, 2);
                tail_l1x1!(a0, 0, 3);
                tail_l1x1!(a1, 4, 0);
                tail_l1x1!(a1, 4, 1);
                tail_l1x1!(a1, 4, 2);
                tail_l1x1!(a1, 4, 3);
                let lp = lin_ptr.add(f * CH);
                vst1q_f32(lp, vaddq_f32(vld1q_f32(lp), o0));
                vst1q_f32(lp.add(4), vaddq_f32(vld1q_f32(lp.add(4)), o1));
            }
            f += 1;
        }
    }
}
