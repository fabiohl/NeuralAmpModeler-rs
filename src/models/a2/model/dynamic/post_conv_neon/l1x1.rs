// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use core::arch::aarch64::{
    float32x2_t, float32x4_t, vadd_f32, vaddq_f32, vdupq_n_f32, vfma_f32, vfma_lane_f32,
    vfma_laneq_f32, vfmaq_f32, vfmaq_lane_f32, vfmaq_laneq_f32, vld1_dup_f32, vld1_f32,
    vld1q_dup_f32, vld1q_f32, vld3q_f32, vst1_f32, vst1q_f32, vst3q_f32,
};

/// Contiguous 16-wide NEON slice addition: `dst[i] += src[i]`.
#[target_feature(enable = "neon")]
pub(super) unsafe fn add_slice_neon(dst: &mut [f32], src: &[f32]) {
    let len = dst.len().min(src.len());
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0usize;
    // SAFETY: loop bounds keep every 16- and 4-lane access within `len`.
    unsafe {
        while i + 16 <= len {
            let d0 = vld1q_f32(dp.add(i));
            let s0 = vld1q_f32(sp.add(i));
            let d1 = vld1q_f32(dp.add(i + 4));
            let s1 = vld1q_f32(sp.add(i + 4));
            let d2 = vld1q_f32(dp.add(i + 8));
            let s2 = vld1q_f32(sp.add(i + 8));
            let d3 = vld1q_f32(dp.add(i + 12));
            let s3 = vld1q_f32(sp.add(i + 12));
            vst1q_f32(dp.add(i), vaddq_f32(d0, s0));
            vst1q_f32(dp.add(i + 4), vaddq_f32(d1, s1));
            vst1q_f32(dp.add(i + 8), vaddq_f32(d2, s2));
            vst1q_f32(dp.add(i + 12), vaddq_f32(d3, s3));
            i += 16;
        }
        while i + 4 <= len {
            vst1q_f32(
                dp.add(i),
                vaddq_f32(vld1q_f32(dp.add(i)), vld1q_f32(sp.add(i))),
            );
            i += 4;
        }
    }
    for j in i..len {
        dst[j] += src[j];
    }
}

/// Frame-batched dense L1x1 residual accumulation directly into `layer_in`:
/// `layer_in[f][oc] += l1x1_b[oc] + sum_ic z_block[f][ic] * l1x1_w[ic * ch + oc]`.
#[target_feature(enable = "neon")]
pub(super) unsafe fn l1x1_residual_block_neon(
    z_block: &[f32],
    l1x1_w: &[f32],
    l1x1_b: &[f32],
    layer_in: &mut [f32],
    nf: usize,
    bottleneck: usize,
    channels: usize,
) {
    let z = z_block.as_ptr();
    let w = l1x1_w.as_ptr();
    let b = l1x1_b.as_ptr();
    let lin = layer_in.as_mut_ptr();

    if channels == 3 && bottleneck == 3 {
        // 3x3 L1x1 via `vld3q_f32` / `vst3q_f32` — all weight rows stay in registers
        // across the entire chunk (9 FMAs per 4 frames, zero weight reloads).
        let n8 = nf & !7;
        let n4 = nf & !3;
        // SAFETY: `channels == bottleneck == 3`, `l1x1_w` has 9 floats, `l1x1_b` has 3 floats,
        // `z` and `lin` each have `nf * 3` floats.
        unsafe {
            let b0 = vdupq_n_f32(*b);
            let b1 = vdupq_n_f32(*b.add(1));
            let b2 = vdupq_n_f32(*b.add(2));
            let w0_arr = [*w, *w.add(1), *w.add(2), 0.0];
            let w1_arr = [*w.add(3), *w.add(4), *w.add(5), 0.0];
            let w2_arr = [*w.add(6), *w.add(7), *w.add(8), 0.0];
            let w0 = vld1q_f32(w0_arr.as_ptr());
            let w1 = vld1q_f32(w1_arr.as_ptr());
            let w2 = vld1q_f32(w2_arr.as_ptr());

            let mut f = 0usize;
            while f < n8 {
                let za = vld3q_f32(z.add(f * 3));
                let zb = vld3q_f32(z.add((f + 4) * 3));
                let mut la = vld3q_f32(lin.add(f * 3));
                let mut lb = vld3q_f32(lin.add((f + 4) * 3));

                let mut a0 = vfmaq_laneq_f32::<0>(b0, za.0, w0);
                let mut a1 = vfmaq_laneq_f32::<1>(b1, za.0, w0);
                let mut a2 = vfmaq_laneq_f32::<2>(b2, za.0, w0);
                let mut c0 = vfmaq_laneq_f32::<0>(b0, zb.0, w0);
                let mut c1 = vfmaq_laneq_f32::<1>(b1, zb.0, w0);
                let mut c2 = vfmaq_laneq_f32::<2>(b2, zb.0, w0);

                a0 = vfmaq_laneq_f32::<0>(a0, za.1, w1);
                a1 = vfmaq_laneq_f32::<1>(a1, za.1, w1);
                a2 = vfmaq_laneq_f32::<2>(a2, za.1, w1);
                c0 = vfmaq_laneq_f32::<0>(c0, zb.1, w1);
                c1 = vfmaq_laneq_f32::<1>(c1, zb.1, w1);
                c2 = vfmaq_laneq_f32::<2>(c2, zb.1, w1);

                a0 = vfmaq_laneq_f32::<0>(a0, za.2, w2);
                a1 = vfmaq_laneq_f32::<1>(a1, za.2, w2);
                a2 = vfmaq_laneq_f32::<2>(a2, za.2, w2);
                c0 = vfmaq_laneq_f32::<0>(c0, zb.2, w2);
                c1 = vfmaq_laneq_f32::<1>(c1, zb.2, w2);
                c2 = vfmaq_laneq_f32::<2>(c2, zb.2, w2);

                la.0 = vaddq_f32(la.0, a0);
                la.1 = vaddq_f32(la.1, a1);
                la.2 = vaddq_f32(la.2, a2);
                lb.0 = vaddq_f32(lb.0, c0);
                lb.1 = vaddq_f32(lb.1, c1);
                lb.2 = vaddq_f32(lb.2, c2);

                vst3q_f32(lin.add(f * 3), la);
                vst3q_f32(lin.add((f + 4) * 3), lb);
                f += 8;
            }
            while f < n4 {
                let za = vld3q_f32(z.add(f * 3));
                let mut la = vld3q_f32(lin.add(f * 3));
                let a0 = vfmaq_laneq_f32::<0>(
                    vfmaq_laneq_f32::<0>(vfmaq_laneq_f32::<0>(b0, za.0, w0), za.1, w1),
                    za.2,
                    w2,
                );
                let a1 = vfmaq_laneq_f32::<1>(
                    vfmaq_laneq_f32::<1>(vfmaq_laneq_f32::<1>(b1, za.0, w0), za.1, w1),
                    za.2,
                    w2,
                );
                let a2 = vfmaq_laneq_f32::<2>(
                    vfmaq_laneq_f32::<2>(vfmaq_laneq_f32::<2>(b2, za.0, w0), za.1, w1),
                    za.2,
                    w2,
                );
                la.0 = vaddq_f32(la.0, a0);
                la.1 = vaddq_f32(la.1, a1);
                la.2 = vaddq_f32(la.2, a2);
                vst3q_f32(lin.add(f * 3), la);
                f += 4;
            }
            for f in n4..nf {
                let z0 = *z.add(f * 3);
                let z1 = *z.add(f * 3 + 1);
                let z2 = *z.add(f * 3 + 2);
                for oc in 0..3 {
                    let sum = (*w.add(6 + oc)).mul_add(
                        z2,
                        (*w.add(3 + oc)).mul_add(z1, (*w.add(oc)).mul_add(z0, *b.add(oc))),
                    );
                    *lin.add(f * 3 + oc) += sum;
                }
            }
        }
        return;
    }

    if channels == 4 && bottleneck == 4 {
        // Dedicated 4x4 L1x1 T=8 kernel: hoists all 4 weight rows and bias once per chunk.
        let n8 = nf & !7;
        let n4 = nf & !3;
        // SAFETY: `channels == bottleneck == 4`, `l1x1_w` has 16 floats, `l1x1_b` has 4 floats,
        // `z` and `lin` each cover `nf * 4` floats.
        unsafe {
            let bv = vld1q_f32(b);
            let w0 = vld1q_f32(w);
            let w1 = vld1q_f32(w.add(4));
            let w2 = vld1q_f32(w.add(8));
            let w3 = vld1q_f32(w.add(12));

            let mut f = 0usize;
            while f < n8 {
                let zb = z.add(f * 4);
                let lb = lin.add(f * 4);
                let z0 = vld1q_f32(zb);
                let z1 = vld1q_f32(zb.add(4));
                let z2 = vld1q_f32(zb.add(8));
                let z3 = vld1q_f32(zb.add(12));
                let z4 = vld1q_f32(zb.add(16));
                let z5 = vld1q_f32(zb.add(20));
                let z6 = vld1q_f32(zb.add(24));
                let z7 = vld1q_f32(zb.add(28));

                macro_rules! l1x1_frame4 {
                    ($zv:expr, $lp:expr) => {{
                        let mut a = vfmaq_laneq_f32::<0>(bv, w0, $zv);
                        a = vfmaq_laneq_f32::<1>(a, w1, $zv);
                        a = vfmaq_laneq_f32::<2>(a, w2, $zv);
                        a = vfmaq_laneq_f32::<3>(a, w3, $zv);
                        vst1q_f32($lp, vaddq_f32(vld1q_f32($lp), a));
                    }};
                }
                l1x1_frame4!(z0, lb);
                l1x1_frame4!(z1, lb.add(4));
                l1x1_frame4!(z2, lb.add(8));
                l1x1_frame4!(z3, lb.add(12));
                l1x1_frame4!(z4, lb.add(16));
                l1x1_frame4!(z5, lb.add(20));
                l1x1_frame4!(z6, lb.add(24));
                l1x1_frame4!(z7, lb.add(28));
                f += 8;
            }
            while f < n4 {
                let zb = z.add(f * 4);
                let lb = lin.add(f * 4);
                for j in 0..4 {
                    let zv = vld1q_f32(zb.add(j * 4));
                    let mut a = vfmaq_laneq_f32::<0>(bv, w0, zv);
                    a = vfmaq_laneq_f32::<1>(a, w1, zv);
                    a = vfmaq_laneq_f32::<2>(a, w2, zv);
                    a = vfmaq_laneq_f32::<3>(a, w3, zv);
                    let lp = lb.add(j * 4);
                    vst1q_f32(lp, vaddq_f32(vld1q_f32(lp), a));
                }
                f += 4;
            }
            for f in n4..nf {
                let zv = vld1q_f32(z.add(f * 4));
                let mut a = vfmaq_laneq_f32::<0>(bv, w0, zv);
                a = vfmaq_laneq_f32::<1>(a, w1, zv);
                a = vfmaq_laneq_f32::<2>(a, w2, zv);
                a = vfmaq_laneq_f32::<3>(a, w3, zv);
                let lp = lin.add(f * 4);
                vst1q_f32(lp, vaddq_f32(vld1q_f32(lp), a));
            }
        }
        return;
    }

    if channels == 10 && bottleneck == 10 {
        // Dedicated 10x10 L1x1 T=6 + T=4 kernel (4 + 4 + 2 output split, 27 V regs, zero spills).
        // SAFETY: `channels == bottleneck == 10`, `l1x1_w` has 100 floats, `l1x1_b` has 10 floats,
        // `z` and `lin` each have `nf * 10` floats.
        unsafe {
            let b0 = vld1q_f32(b);
            let b1 = vld1q_f32(b.add(4));
            let b2 = vld1_f32(b.add(8));

            let mut f = 0usize;
            while f + 6 <= nf {
                let mut a0 = [b0; 6];
                let mut a1 = [b1; 6];
                let mut a2 = [b2; 6];
                let zb = z.add(f * 10);

                // ic = 0..4 and 4..8 via 4-wide vector loads.
                for ic_base in [0usize, 4usize] {
                    let h: [float32x4_t; 6] = [
                        vld1q_f32(zb.add(ic_base)),
                        vld1q_f32(zb.add(10 + ic_base)),
                        vld1q_f32(zb.add(20 + ic_base)),
                        vld1q_f32(zb.add(30 + ic_base)),
                        vld1q_f32(zb.add(40 + ic_base)),
                        vld1q_f32(zb.add(50 + ic_base)),
                    ];
                    macro_rules! step_q6 {
                        ($lane:literal) => {{
                            let wp = w.add((ic_base + $lane) * 10);
                            let w0 = vld1q_f32(wp);
                            let w1 = vld1q_f32(wp.add(4));
                            let w2 = vld1_f32(wp.add(8));
                            for j in 0..6 {
                                a0[j] = vfmaq_laneq_f32::<$lane>(a0[j], w0, h[j]);
                                a1[j] = vfmaq_laneq_f32::<$lane>(a1[j], w1, h[j]);
                                a2[j] = vfma_laneq_f32::<$lane>(a2[j], w2, h[j]);
                            }
                        }};
                    }
                    step_q6!(0);
                    step_q6!(1);
                    step_q6!(2);
                    step_q6!(3);
                }
                // ic = 8..10 via 2-wide vector loads.
                {
                    let h: [float32x2_t; 6] = [
                        vld1_f32(zb.add(8)),
                        vld1_f32(zb.add(18)),
                        vld1_f32(zb.add(28)),
                        vld1_f32(zb.add(38)),
                        vld1_f32(zb.add(48)),
                        vld1_f32(zb.add(58)),
                    ];
                    macro_rules! step_d6 {
                        ($lane:literal) => {{
                            let wp = w.add((8 + $lane) * 10);
                            let w0 = vld1q_f32(wp);
                            let w1 = vld1q_f32(wp.add(4));
                            let w2 = vld1_f32(wp.add(8));
                            for j in 0..6 {
                                a0[j] = vfmaq_lane_f32::<$lane>(a0[j], w0, h[j]);
                                a1[j] = vfmaq_lane_f32::<$lane>(a1[j], w1, h[j]);
                                a2[j] = vfma_lane_f32::<$lane>(a2[j], w2, h[j]);
                            }
                        }};
                    }
                    step_d6!(0);
                    step_d6!(1);
                }

                for j in 0..6 {
                    let dst = lin.add((f + j) * 10);
                    vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), a0[j]));
                    vst1q_f32(dst.add(4), vaddq_f32(vld1q_f32(dst.add(4)), a1[j]));
                    vst1_f32(dst.add(8), vadd_f32(vld1_f32(dst.add(8)), a2[j]));
                }
                f += 6;
            }
            if f + 4 <= nf {
                let mut a0 = [b0; 4];
                let mut a1 = [b1; 4];
                let mut a2 = [b2; 4];
                let zb = z.add(f * 10);

                for ic_base in [0usize, 4usize] {
                    let h: [float32x4_t; 4] = [
                        vld1q_f32(zb.add(ic_base)),
                        vld1q_f32(zb.add(10 + ic_base)),
                        vld1q_f32(zb.add(20 + ic_base)),
                        vld1q_f32(zb.add(30 + ic_base)),
                    ];
                    macro_rules! step_q {
                        ($lane:literal) => {{
                            let wp = w.add((ic_base + $lane) * 10);
                            let w0 = vld1q_f32(wp);
                            let w1 = vld1q_f32(wp.add(4));
                            let w2 = vld1_f32(wp.add(8));
                            for j in 0..4 {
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
                }
                {
                    let h: [float32x2_t; 4] = [
                        vld1_f32(zb.add(8)),
                        vld1_f32(zb.add(18)),
                        vld1_f32(zb.add(28)),
                        vld1_f32(zb.add(38)),
                    ];
                    macro_rules! step_d {
                        ($lane:literal) => {{
                            let wp = w.add((8 + $lane) * 10);
                            let w0 = vld1q_f32(wp);
                            let w1 = vld1q_f32(wp.add(4));
                            let w2 = vld1_f32(wp.add(8));
                            for j in 0..4 {
                                a0[j] = vfmaq_lane_f32::<$lane>(a0[j], w0, h[j]);
                                a1[j] = vfmaq_lane_f32::<$lane>(a1[j], w1, h[j]);
                                a2[j] = vfma_lane_f32::<$lane>(a2[j], w2, h[j]);
                            }
                        }};
                    }
                    step_d!(0);
                    step_d!(1);
                }

                for j in 0..4 {
                    let dst = lin.add((f + j) * 10);
                    vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), a0[j]));
                    vst1q_f32(dst.add(4), vaddq_f32(vld1q_f32(dst.add(4)), a1[j]));
                    vst1_f32(dst.add(8), vadd_f32(vld1_f32(dst.add(8)), a2[j]));
                }
                f += 4;
            }
            for f in f..nf {
                let mut a0 = b0;
                let mut a1 = b1;
                let mut a2 = b2;
                let zb = z.add(f * 10);
                for ic_base in [0usize, 4usize] {
                    let h = vld1q_f32(zb.add(ic_base));
                    macro_rules! step1 {
                        ($lane:literal) => {{
                            let wp = w.add((ic_base + $lane) * 10);
                            a0 = vfmaq_laneq_f32::<$lane>(a0, vld1q_f32(wp), h);
                            a1 = vfmaq_laneq_f32::<$lane>(a1, vld1q_f32(wp.add(4)), h);
                            a2 = vfma_laneq_f32::<$lane>(a2, vld1_f32(wp.add(8)), h);
                        }};
                    }
                    step1!(0);
                    step1!(1);
                    step1!(2);
                    step1!(3);
                }
                let h2 = vld1_f32(zb.add(8));
                let wp8 = w.add(80);
                a0 = vfmaq_lane_f32::<0>(a0, vld1q_f32(wp8), h2);
                a1 = vfmaq_lane_f32::<0>(a1, vld1q_f32(wp8.add(4)), h2);
                a2 = vfma_lane_f32::<0>(a2, vld1_f32(wp8.add(8)), h2);
                let wp9 = w.add(90);
                a0 = vfmaq_lane_f32::<1>(a0, vld1q_f32(wp9), h2);
                a1 = vfmaq_lane_f32::<1>(a1, vld1q_f32(wp9.add(4)), h2);
                a2 = vfma_lane_f32::<1>(a2, vld1_f32(wp9.add(8)), h2);

                let dst = lin.add(f * 10);
                vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), a0));
                vst1q_f32(dst.add(4), vaddq_f32(vld1q_f32(dst.add(4)), a1));
                vst1_f32(dst.add(8), vadd_f32(vld1_f32(dst.add(8)), a2));
            }
        }
        return;
    }

    if channels == 8 {
        // Dedicated 8-channel T=8 L1x1 kernel (16 accumulators, zero spills).
        let n8 = nf & !7;
        // SAFETY: `channels == 8`, `l1x1_w` covers `bottleneck * 8`, `l1x1_b` covers `8`,
        // `z` covers `nf * bottleneck`, `lin` covers `nf * 8`.
        unsafe {
            let b0 = vld1q_f32(b);
            let b1 = vld1q_f32(b.add(4));
            let mut f = 0usize;
            while f < n8 {
                let mut a0 = [b0; 8];
                let mut a1 = [b1; 8];
                let zb = z.add(f * bottleneck);
                let mut ic = 0usize;
                while ic + 4 <= bottleneck {
                    let h: [float32x4_t; 8] =
                        core::array::from_fn(|j| vld1q_f32(zb.add(j * bottleneck + ic)));
                    macro_rules! step_q {
                        ($lane:literal) => {{
                            let wp = w.add((ic + $lane) * 8);
                            let w0 = vld1q_f32(wp);
                            let w1 = vld1q_f32(wp.add(4));
                            for j in 0..8 {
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
                if ic + 2 <= bottleneck {
                    let h: [float32x2_t; 8] =
                        core::array::from_fn(|j| vld1_f32(zb.add(j * bottleneck + ic)));
                    macro_rules! step_d {
                        ($lane:literal) => {{
                            let wp = w.add((ic + $lane) * 8);
                            let w0 = vld1q_f32(wp);
                            let w1 = vld1q_f32(wp.add(4));
                            for j in 0..8 {
                                a0[j] = vfmaq_lane_f32::<$lane>(a0[j], w0, h[j]);
                                a1[j] = vfmaq_lane_f32::<$lane>(a1[j], w1, h[j]);
                            }
                        }};
                    }
                    step_d!(0);
                    step_d!(1);
                    ic += 2;
                }
                if ic < bottleneck {
                    let wp = w.add(ic * 8);
                    let w0 = vld1q_f32(wp);
                    let w1 = vld1q_f32(wp.add(4));
                    for j in 0..8 {
                        let hv = vld1q_dup_f32(zb.add(j * bottleneck + ic));
                        a0[j] = vfmaq_f32(a0[j], w0, hv);
                        a1[j] = vfmaq_f32(a1[j], w1, hv);
                    }
                }
                for j in 0..8 {
                    let dst = lin.add((f + j) * 8);
                    vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), a0[j]));
                    vst1q_f32(dst.add(4), vaddq_f32(vld1q_f32(dst.add(4)), a1[j]));
                }
                f += 8;
            }
            for f in n8..nf {
                let mut a0 = b0;
                let mut a1 = b1;
                let zb = z.add(f * bottleneck);
                let mut ic = 0usize;
                while ic + 4 <= bottleneck {
                    let h = vld1q_f32(zb.add(ic));
                    macro_rules! step1 {
                        ($lane:literal) => {{
                            let wp = w.add((ic + $lane) * 8);
                            a0 = vfmaq_laneq_f32::<$lane>(a0, vld1q_f32(wp), h);
                            a1 = vfmaq_laneq_f32::<$lane>(a1, vld1q_f32(wp.add(4)), h);
                        }};
                    }
                    step1!(0);
                    step1!(1);
                    step1!(2);
                    step1!(3);
                    ic += 4;
                }
                while ic < bottleneck {
                    let hv = vld1q_dup_f32(zb.add(ic));
                    let wp = w.add(ic * 8);
                    a0 = vfmaq_f32(a0, vld1q_f32(wp), hv);
                    a1 = vfmaq_f32(a1, vld1q_f32(wp.add(4)), hv);
                    ic += 1;
                }
                let dst = lin.add(f * 8);
                vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), a0));
                vst1q_f32(dst.add(4), vaddq_f32(vld1q_f32(dst.add(4)), a1));
            }
        }
        return;
    }

    // Generic T=4 L1x1 for arbitrary `(bottleneck, channels)`.
    let n4 = nf & !3;
    // SAFETY: caller verified `z_block`, `l1x1_w`, `l1x1_b`, and `layer_in` extents.
    unsafe {
        let mut f = 0usize;
        while f < n4 {
            let zb = z.add(f * bottleneck);
            let mut oc = 0usize;
            while oc + 4 <= channels {
                let bv = vld1q_f32(b.add(oc));
                let mut a = [bv; 4];
                let mut ic = 0usize;
                while ic + 4 <= bottleneck {
                    let h: [float32x4_t; 4] =
                        core::array::from_fn(|j| vld1q_f32(zb.add(j * bottleneck + ic)));
                    macro_rules! step_q {
                        ($lane:literal) => {{
                            let wv = vld1q_f32(w.add((ic + $lane) * channels + oc));
                            for j in 0..4 {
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
                if ic + 2 <= bottleneck {
                    let h: [float32x2_t; 4] =
                        core::array::from_fn(|j| vld1_f32(zb.add(j * bottleneck + ic)));
                    let w0 = vld1q_f32(w.add(ic * channels + oc));
                    let w1 = vld1q_f32(w.add((ic + 1) * channels + oc));
                    for j in 0..4 {
                        a[j] = vfmaq_lane_f32::<0>(a[j], w0, h[j]);
                        a[j] = vfmaq_lane_f32::<1>(a[j], w1, h[j]);
                    }
                    ic += 2;
                }
                if ic < bottleneck {
                    let wv = vld1q_f32(w.add(ic * channels + oc));
                    for (j, acc) in a.iter_mut().enumerate() {
                        *acc = vfmaq_f32(*acc, wv, vld1q_dup_f32(zb.add(j * bottleneck + ic)));
                    }
                }
                for (j, &acc) in a.iter().enumerate() {
                    let dst = lin.add((f + j) * channels + oc);
                    vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), acc));
                }
                oc += 4;
            }
            if oc + 2 <= channels {
                let bv = vld1_f32(b.add(oc));
                let mut a = [bv; 4];
                let mut ic = 0usize;
                while ic + 4 <= bottleneck {
                    let h: [float32x4_t; 4] =
                        core::array::from_fn(|j| vld1q_f32(zb.add(j * bottleneck + ic)));
                    macro_rules! step_q2 {
                        ($lane:literal) => {{
                            let wv = vld1_f32(w.add((ic + $lane) * channels + oc));
                            for j in 0..4 {
                                a[j] = vfma_laneq_f32::<$lane>(a[j], wv, h[j]);
                            }
                        }};
                    }
                    step_q2!(0);
                    step_q2!(1);
                    step_q2!(2);
                    step_q2!(3);
                    ic += 4;
                }
                while ic < bottleneck {
                    let wv = vld1_f32(w.add(ic * channels + oc));
                    for (j, acc) in a.iter_mut().enumerate() {
                        *acc = vfma_f32(*acc, wv, vld1_dup_f32(zb.add(j * bottleneck + ic)));
                    }
                    ic += 1;
                }
                for (j, &acc) in a.iter().enumerate() {
                    let dst = lin.add((f + j) * channels + oc);
                    vst1_f32(dst, vadd_f32(vld1_f32(dst), acc));
                }
                oc += 2;
            }
            if oc < channels {
                let bs = *b.add(oc);
                for j in 0..4 {
                    let mut sum = bs;
                    let zf = zb.add(j * bottleneck);
                    for ic in 0..bottleneck {
                        sum = (*w.add(ic * channels + oc)).mul_add(*zf.add(ic), sum);
                    }
                    *lin.add((f + j) * channels + oc) += sum;
                }
            }
            f += 4;
        }
        for f in n4..nf {
            let zf = z.add(f * bottleneck);
            let lf = lin.add(f * channels);
            let mut oc = 0usize;
            while oc + 4 <= channels {
                let mut acc = vld1q_f32(b.add(oc));
                for ic in 0..bottleneck {
                    acc = vfmaq_f32(
                        acc,
                        vld1q_f32(w.add(ic * channels + oc)),
                        vld1q_dup_f32(zf.add(ic)),
                    );
                }
                vst1q_f32(lf.add(oc), vaddq_f32(vld1q_f32(lf.add(oc)), acc));
                oc += 4;
            }
            while oc < channels {
                let mut sum = *b.add(oc);
                for ic in 0..bottleneck {
                    sum = (*w.add(ic * channels + oc)).mul_add(*zf.add(ic), sum);
                }
                *lf.add(oc) += sum;
                oc += 1;
            }
        }
    }
}
