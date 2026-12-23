// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use core::arch::aarch64::{
    float32x2_t, float32x4_t, vadd_f32, vaddq_f32, vdup_n_f32, vdupq_n_f32, vfma_f32,
    vfma_laneq_f32, vfmaq_f32, vfmaq_lane_f32, vfmaq_laneq_f32, vld1_dup_f32, vld1_f32,
    vld1q_dup_f32, vld1q_f32, vld3q_f32, vmax_f32, vmaxq_f32, vmul_f32, vmulq_f32, vst1_f32,
    vst1q_f32, vst3q_f32,
};

#[expect(
    clippy::too_many_arguments,
    reason = "NEON fused CH=3 post-conv micro-kernel taking validated slices directly"
)]
#[target_feature(enable = "neon")]
pub(super) unsafe fn fused_post_conv_ch3_neon(
    z_block: &[f32],
    mixin_w: &[f32],
    l1x1_w: &[f32],
    l1x1_b: &[f32],
    head_dst: &mut [f32],
    layer_in: &mut [f32],
    cond_buf: &[f32],
    cond_packed: &[f32],
    nf: usize,
    cond_size: usize,
    slope: f32,
    is_first: bool,
    is_last: bool,
) {
    let z = z_block.as_ptr();
    let mw = mixin_w.as_ptr();
    let cp = cond_packed.as_ptr();
    let c_raw = cond_buf.as_ptr();
    let hp = head_dst.as_mut_ptr();
    let lp = layer_in.as_mut_ptr();
    let tile_stride = cond_size * 4;
    let last_ic = cond_size - 1;
    let sv = vdupq_n_f32(slope);

    let n8 = nf & !7;
    let n4 = nf & !3;

    // SAFETY: caller validated all slice extents for `nf` frames, `ch == 3`, `cond_size > 1`,
    // and `l1x1` buffers whenever `!is_last`.
    unsafe {
        let (lb0, lb1, lb2, lw0, lw1, lw2) = if !is_last {
            let b = l1x1_b.as_ptr();
            let w = l1x1_w.as_ptr();
            let w0_arr = [*w, *w.add(1), *w.add(2), 0.0];
            let w1_arr = [*w.add(3), *w.add(4), *w.add(5), 0.0];
            let w2_arr = [*w.add(6), *w.add(7), *w.add(8), 0.0];
            (
                vdupq_n_f32(*b),
                vdupq_n_f32(*b.add(1)),
                vdupq_n_f32(*b.add(2)),
                vld1q_f32(w0_arr.as_ptr()),
                vld1q_f32(w1_arr.as_ptr()),
                vld1q_f32(w2_arr.as_ptr()),
            )
        } else {
            let zero = vdupq_n_f32(0.0);
            (zero, zero, zero, zero, zero, zero)
        };

        let mut f = 0usize;
        while f < n8 {
            let mut za = vld3q_f32(z.add(f * 3));
            let mut zb = vld3q_f32(z.add((f + 4) * 3));
            let ca_base = cp.add((f / 4) * tile_stride);
            let cb_base = ca_base.add(tile_stride);

            for ic in 0..last_ic {
                let wv = vld1q_f32(mw.add(ic * 3));
                let ca = vld1q_f32(ca_base.add(ic * 4));
                let cb = vld1q_f32(cb_base.add(ic * 4));
                za.0 = vfmaq_laneq_f32::<0>(za.0, ca, wv);
                za.1 = vfmaq_laneq_f32::<1>(za.1, ca, wv);
                za.2 = vfmaq_laneq_f32::<2>(za.2, ca, wv);
                zb.0 = vfmaq_laneq_f32::<0>(zb.0, cb, wv);
                zb.1 = vfmaq_laneq_f32::<1>(zb.1, cb, wv);
                zb.2 = vfmaq_laneq_f32::<2>(zb.2, cb, wv);
            }
            let w01 = vld1_f32(mw.add(last_ic * 3));
            let w2 = vld1q_dup_f32(mw.add(last_ic * 3 + 2));
            let ca = vld1q_f32(ca_base.add(last_ic * 4));
            let cb = vld1q_f32(cb_base.add(last_ic * 4));
            za.0 = vfmaq_lane_f32::<0>(za.0, ca, w01);
            za.1 = vfmaq_lane_f32::<1>(za.1, ca, w01);
            za.2 = vfmaq_f32(za.2, ca, w2);
            zb.0 = vfmaq_lane_f32::<0>(zb.0, cb, w01);
            zb.1 = vfmaq_lane_f32::<1>(zb.1, cb, w01);
            zb.2 = vfmaq_f32(zb.2, cb, w2);

            // LeakyReLU in-register.
            za.0 = vmaxq_f32(za.0, vmulq_f32(za.0, sv));
            za.1 = vmaxq_f32(za.1, vmulq_f32(za.1, sv));
            za.2 = vmaxq_f32(za.2, vmulq_f32(za.2, sv));
            zb.0 = vmaxq_f32(zb.0, vmulq_f32(zb.0, sv));
            zb.1 = vmaxq_f32(zb.1, vmulq_f32(zb.1, sv));
            zb.2 = vmaxq_f32(zb.2, vmulq_f32(zb.2, sv));

            // Head accumulate.
            let hp_a = hp.add(f * 3);
            let hp_b = hp_a.add(12);
            if is_first {
                vst3q_f32(hp_a, za);
                vst3q_f32(hp_b, zb);
            } else {
                let mut ha = vld3q_f32(hp_a);
                let mut hb = vld3q_f32(hp_b);
                ha.0 = vaddq_f32(ha.0, za.0);
                ha.1 = vaddq_f32(ha.1, za.1);
                ha.2 = vaddq_f32(ha.2, za.2);
                hb.0 = vaddq_f32(hb.0, zb.0);
                hb.1 = vaddq_f32(hb.1, zb.1);
                hb.2 = vaddq_f32(hb.2, zb.2);
                vst3q_f32(hp_a, ha);
                vst3q_f32(hp_b, hb);
            }

            // L1x1 residual directly from registers.
            if !is_last {
                let lp_a = lp.add(f * 3);
                let lp_b = lp_a.add(12);
                let mut la = vld3q_f32(lp_a);
                let mut lb = vld3q_f32(lp_b);

                let mut o0 = vfmaq_laneq_f32::<0>(lb0, za.0, lw0);
                let mut o1 = vfmaq_laneq_f32::<1>(lb1, za.0, lw0);
                let mut o2 = vfmaq_laneq_f32::<2>(lb2, za.0, lw0);
                let mut p0 = vfmaq_laneq_f32::<0>(lb0, zb.0, lw0);
                let mut p1 = vfmaq_laneq_f32::<1>(lb1, zb.0, lw0);
                let mut p2 = vfmaq_laneq_f32::<2>(lb2, zb.0, lw0);

                o0 = vfmaq_laneq_f32::<0>(o0, za.1, lw1);
                o1 = vfmaq_laneq_f32::<1>(o1, za.1, lw1);
                o2 = vfmaq_laneq_f32::<2>(o2, za.1, lw1);
                p0 = vfmaq_laneq_f32::<0>(p0, zb.1, lw1);
                p1 = vfmaq_laneq_f32::<1>(p1, zb.1, lw1);
                p2 = vfmaq_laneq_f32::<2>(p2, zb.1, lw1);

                o0 = vfmaq_laneq_f32::<0>(o0, za.2, lw2);
                o1 = vfmaq_laneq_f32::<1>(o1, za.2, lw2);
                o2 = vfmaq_laneq_f32::<2>(o2, za.2, lw2);
                p0 = vfmaq_laneq_f32::<0>(p0, zb.2, lw2);
                p1 = vfmaq_laneq_f32::<1>(p1, zb.2, lw2);
                p2 = vfmaq_laneq_f32::<2>(p2, zb.2, lw2);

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
            let mut za = vld3q_f32(z.add(f * 3));
            let ca_base = cp.add((f / 4) * tile_stride);
            for ic in 0..last_ic {
                let wv = vld1q_f32(mw.add(ic * 3));
                let ca = vld1q_f32(ca_base.add(ic * 4));
                za.0 = vfmaq_laneq_f32::<0>(za.0, ca, wv);
                za.1 = vfmaq_laneq_f32::<1>(za.1, ca, wv);
                za.2 = vfmaq_laneq_f32::<2>(za.2, ca, wv);
            }
            let w01 = vld1_f32(mw.add(last_ic * 3));
            let w2 = vld1q_dup_f32(mw.add(last_ic * 3 + 2));
            let ca = vld1q_f32(ca_base.add(last_ic * 4));
            za.0 = vfmaq_lane_f32::<0>(za.0, ca, w01);
            za.1 = vfmaq_lane_f32::<1>(za.1, ca, w01);
            za.2 = vfmaq_f32(za.2, ca, w2);

            za.0 = vmaxq_f32(za.0, vmulq_f32(za.0, sv));
            za.1 = vmaxq_f32(za.1, vmulq_f32(za.1, sv));
            za.2 = vmaxq_f32(za.2, vmulq_f32(za.2, sv));

            let hp_a = hp.add(f * 3);
            if is_first {
                vst3q_f32(hp_a, za);
            } else {
                let mut ha = vld3q_f32(hp_a);
                ha.0 = vaddq_f32(ha.0, za.0);
                ha.1 = vaddq_f32(ha.1, za.1);
                ha.2 = vaddq_f32(ha.2, za.2);
                vst3q_f32(hp_a, ha);
            }

            if !is_last {
                let lp_a = lp.add(f * 3);
                let mut la = vld3q_f32(lp_a);
                let o0 = vfmaq_laneq_f32::<0>(
                    vfmaq_laneq_f32::<0>(vfmaq_laneq_f32::<0>(lb0, za.0, lw0), za.1, lw1),
                    za.2,
                    lw2,
                );
                let o1 = vfmaq_laneq_f32::<1>(
                    vfmaq_laneq_f32::<1>(vfmaq_laneq_f32::<1>(lb1, za.0, lw0), za.1, lw1),
                    za.2,
                    lw2,
                );
                let o2 = vfmaq_laneq_f32::<2>(
                    vfmaq_laneq_f32::<2>(vfmaq_laneq_f32::<2>(lb2, za.0, lw0), za.1, lw1),
                    za.2,
                    lw2,
                );
                la.0 = vaddq_f32(la.0, o0);
                la.1 = vaddq_f32(la.1, o1);
                la.2 = vaddq_f32(la.2, o2);
                vst3q_f32(lp_a, la);
            }
            f += 4;
        }

        for f in n4..nf {
            let zf = z.add(f * 3);
            let cf = c_raw.add(f * cond_size);
            let mut v0 = *zf;
            let mut v1 = *zf.add(1);
            let mut v2 = *zf.add(2);
            for ic in 0..cond_size {
                let c = *cf.add(ic);
                v0 = (*mw.add(ic * 3)).mul_add(c, v0);
                v1 = (*mw.add(ic * 3 + 1)).mul_add(c, v1);
                v2 = (*mw.add(ic * 3 + 2)).mul_add(c, v2);
            }
            if v0 < 0.0 {
                v0 *= slope;
            }
            if v1 < 0.0 {
                v1 *= slope;
            }
            if v2 < 0.0 {
                v2 *= slope;
            }
            let h = hp.add(f * 3);
            if is_first {
                *h = v0;
                *h.add(1) = v1;
                *h.add(2) = v2;
            } else {
                *h += v0;
                *h.add(1) += v1;
                *h.add(2) += v2;
            }
            if !is_last {
                let l = lp.add(f * 3);
                let w = l1x1_w.as_ptr();
                let b = l1x1_b.as_ptr();
                for oc in 0..3 {
                    let sum = (*w.add(6 + oc)).mul_add(
                        v2,
                        (*w.add(3 + oc)).mul_add(v1, (*w.add(oc)).mul_add(v0, *b.add(oc))),
                    );
                    *l.add(oc) += sum;
                }
            }
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn l1x1_tile4_ch8_inreg_neon(
    z0: &[float32x4_t; 4],
    z1: &[float32x4_t; 4],
    l1x1_w: *const f32,
    lb0: float32x4_t,
    lb1: float32x4_t,
    lin: *mut f32,
) {
    let mut o0 = [lb0; 4];
    let mut o1 = [lb1; 4];
    // SAFETY: caller guarantees `l1x1_w` covers 64 floats and `lin` covers 32 floats.
    unsafe {
        macro_rules! step_half {
            ($z:ident, $u_base:literal, $lane:literal) => {{
                let w0 = vld1q_f32(l1x1_w.add(($u_base + $lane) * 8));
                let w1 = vld1q_f32(l1x1_w.add(($u_base + $lane) * 8 + 4));
                for j in 0..4 {
                    o0[j] = vfmaq_laneq_f32::<$lane>(o0[j], w0, $z[j]);
                    o1[j] = vfmaq_laneq_f32::<$lane>(o1[j], w1, $z[j]);
                }
            }};
        }
        step_half!(z0, 0, 0);
        step_half!(z0, 0, 1);
        step_half!(z0, 0, 2);
        step_half!(z0, 0, 3);
        step_half!(z1, 4, 0);
        step_half!(z1, 4, 1);
        step_half!(z1, 4, 2);
        step_half!(z1, 4, 3);

        for j in 0..4 {
            let p = lin.add(j * 8);
            vst1q_f32(p, vaddq_f32(vld1q_f32(p), o0[j]));
            vst1q_f32(p.add(4), vaddq_f32(vld1q_f32(p.add(4)), o1[j]));
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "NEON fused CH=8 post-conv micro-kernel taking validated slices directly"
)]
#[target_feature(enable = "neon")]
pub(super) unsafe fn fused_post_conv_ch8_neon(
    z_block: &[f32],
    mixin_w: &[f32],
    l1x1_w: &[f32],
    l1x1_b: &[f32],
    head_dst: &mut [f32],
    layer_in: &mut [f32],
    cond_buf: &[f32],
    cond_packed: &[f32],
    nf: usize,
    cond_size: usize,
    slope: f32,
    is_first: bool,
    is_last: bool,
) {
    let z = z_block.as_ptr();
    let mw = mixin_w.as_ptr();
    let cp = cond_packed.as_ptr();
    let c_raw = cond_buf.as_ptr();
    let hp = head_dst.as_mut_ptr();
    let lp = layer_in.as_mut_ptr();
    let lw = l1x1_w.as_ptr();
    let tile_stride = cond_size * 4;
    let sv = vdupq_n_f32(slope);

    let n8 = nf & !7;
    let n4 = nf & !3;

    // SAFETY: caller validated all slice extents for `nf` frames, `ch == 8`, `cond_size > 1`,
    // and `l1x1` buffers whenever `!is_last`.
    unsafe {
        let (lb0, lb1) = if !is_last {
            (
                vld1q_f32(l1x1_b.as_ptr()),
                vld1q_f32(l1x1_b.as_ptr().add(4)),
            )
        } else {
            let zero = vdupq_n_f32(0.0);
            (zero, zero)
        };

        let mut f = 0usize;
        while f < n8 {
            let mut a0: [float32x4_t; 8] = core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 8)));
            let mut a1: [float32x4_t; 8] =
                core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 8 + 4)));
            let ca_base = cp.add((f / 4) * tile_stride);
            let cb_base = ca_base.add(tile_stride);

            for ic in 0..cond_size {
                let ca = vld1q_f32(ca_base.add(ic * 4));
                let cb = vld1q_f32(cb_base.add(ic * 4));
                let wp = mw.add(ic * 8);
                let w0 = vld1q_f32(wp);
                let w1 = vld1q_f32(wp.add(4));
                macro_rules! step8 {
                    ($j:literal, $j4:literal) => {{
                        a0[$j] = vfmaq_laneq_f32::<$j>(a0[$j], w0, ca);
                        a1[$j] = vfmaq_laneq_f32::<$j>(a1[$j], w1, ca);
                        a0[$j4] = vfmaq_laneq_f32::<$j>(a0[$j4], w0, cb);
                        a1[$j4] = vfmaq_laneq_f32::<$j>(a1[$j4], w1, cb);
                    }};
                }
                step8!(0, 4);
                step8!(1, 5);
                step8!(2, 6);
                step8!(3, 7);
            }

            // LeakyReLU in-register.
            for j in 0..8 {
                a0[j] = vmaxq_f32(a0[j], vmulq_f32(a0[j], sv));
                a1[j] = vmaxq_f32(a1[j], vmulq_f32(a1[j], sv));
            }

            // Head accumulate.
            if is_first {
                for j in 0..8 {
                    let h = hp.add((f + j) * 8);
                    vst1q_f32(h, a0[j]);
                    vst1q_f32(h.add(4), a1[j]);
                }
            } else {
                for j in 0..8 {
                    let h = hp.add((f + j) * 8);
                    vst1q_f32(h, vaddq_f32(vld1q_f32(h), a0[j]));
                    vst1q_f32(h.add(4), vaddq_f32(vld1q_f32(h.add(4)), a1[j]));
                }
            }

            // L1x1 residual directly from registers (two T=4 halves, zero z_block write/re-read).
            if !is_last {
                let z0_lo = [a0[0], a0[1], a0[2], a0[3]];
                let z1_lo = [a1[0], a1[1], a1[2], a1[3]];
                let z0_hi = [a0[4], a0[5], a0[6], a0[7]];
                let z1_hi = [a1[4], a1[5], a1[6], a1[7]];
                l1x1_tile4_ch8_inreg_neon(&z0_lo, &z1_lo, lw, lb0, lb1, lp.add(f * 8));
                l1x1_tile4_ch8_inreg_neon(&z0_hi, &z1_hi, lw, lb0, lb1, lp.add((f + 4) * 8));
            }
            f += 8;
        }

        while f < n4 {
            let mut a0: [float32x4_t; 4] = core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 8)));
            let mut a1: [float32x4_t; 4] =
                core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 8 + 4)));
            let c_base = cp.add((f / 4) * tile_stride);
            for ic in 0..cond_size {
                let cv = vld1q_f32(c_base.add(ic * 4));
                let wp = mw.add(ic * 8);
                let w0 = vld1q_f32(wp);
                let w1 = vld1q_f32(wp.add(4));
                macro_rules! step4 {
                    ($j:literal) => {{
                        a0[$j] = vfmaq_laneq_f32::<$j>(a0[$j], w0, cv);
                        a1[$j] = vfmaq_laneq_f32::<$j>(a1[$j], w1, cv);
                    }};
                }
                step4!(0);
                step4!(1);
                step4!(2);
                step4!(3);
            }
            for j in 0..4 {
                a0[j] = vmaxq_f32(a0[j], vmulq_f32(a0[j], sv));
                a1[j] = vmaxq_f32(a1[j], vmulq_f32(a1[j], sv));
            }
            if is_first {
                for j in 0..4 {
                    let h = hp.add((f + j) * 8);
                    vst1q_f32(h, a0[j]);
                    vst1q_f32(h.add(4), a1[j]);
                }
            } else {
                for j in 0..4 {
                    let h = hp.add((f + j) * 8);
                    vst1q_f32(h, vaddq_f32(vld1q_f32(h), a0[j]));
                    vst1q_f32(h.add(4), vaddq_f32(vld1q_f32(h.add(4)), a1[j]));
                }
            }
            if !is_last {
                l1x1_tile4_ch8_inreg_neon(&a0, &a1, lw, lb0, lb1, lp.add(f * 8));
            }
            f += 4;
        }

        for f in n4..nf {
            let zf = z.add(f * 8);
            let cf = c_raw.add(f * cond_size);
            let mut a0 = vld1q_f32(zf);
            let mut a1 = vld1q_f32(zf.add(4));
            for ic in 0..cond_size {
                let cv = vld1q_dup_f32(cf.add(ic));
                let wp = mw.add(ic * 8);
                a0 = vfmaq_f32(a0, vld1q_f32(wp), cv);
                a1 = vfmaq_f32(a1, vld1q_f32(wp.add(4)), cv);
            }
            a0 = vmaxq_f32(a0, vmulq_f32(a0, sv));
            a1 = vmaxq_f32(a1, vmulq_f32(a1, sv));
            let h = hp.add(f * 8);
            if is_first {
                vst1q_f32(h, a0);
                vst1q_f32(h.add(4), a1);
            } else {
                vst1q_f32(h, vaddq_f32(vld1q_f32(h), a0));
                vst1q_f32(h.add(4), vaddq_f32(vld1q_f32(h.add(4)), a1));
            }
            if !is_last {
                let mut o0 = lb0;
                let mut o1 = lb1;
                macro_rules! tail_l1x1 {
                    ($zv:ident, $u_base:literal, $lane:literal) => {{
                        o0 = vfmaq_laneq_f32::<$lane>(
                            o0,
                            vld1q_f32(lw.add(($u_base + $lane) * 8)),
                            $zv,
                        );
                        o1 = vfmaq_laneq_f32::<$lane>(
                            o1,
                            vld1q_f32(lw.add(($u_base + $lane) * 8 + 4)),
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
                let l = lp.add(f * 8);
                vst1q_f32(l, vaddq_f32(vld1q_f32(l), o0));
                vst1q_f32(l.add(4), vaddq_f32(vld1q_f32(l.add(4)), o1));
            }
        }
    }
}

/// Fused T=8 Mixin + LeakyReLU + Head Accumulate for `CH=10` (4 + 4 + 2 split).
/// Skips writing activated `z_block` back on the last layer (`is_last == true`).
#[expect(
    clippy::too_many_arguments,
    reason = "NEON fused CH=10 mixin/activation/head kernel taking validated slices directly"
)]
#[target_feature(enable = "neon")]
pub(super) unsafe fn fused_mixin_leaky_head_ch10_neon(
    z_block: &mut [f32],
    mixin_w: &[f32],
    head_dst: &mut [f32],
    cond_buf: &[f32],
    cond_packed: &[f32],
    nf: usize,
    cond_size: usize,
    slope: f32,
    is_first: bool,
    is_last: bool,
) {
    let z = z_block.as_mut_ptr();
    let mw = mixin_w.as_ptr();
    let cp = cond_packed.as_ptr();
    let c_raw = cond_buf.as_ptr();
    let hp = head_dst.as_mut_ptr();
    let tile_stride = cond_size * 4;
    let sv = vdupq_n_f32(slope);
    let sv2 = vdup_n_f32(slope);

    let n8 = nf & !7;
    let n4 = nf & !3;

    // SAFETY: caller validated `z_block`/`head_dst` cover `nf * 10`, `mixin_w` covers
    // `cond_size * 10`, and `cond_packed` covers `n4 * cond_size`.
    unsafe {
        let mut f = 0usize;
        while f < n8 {
            let mut a0: [float32x4_t; 8] = core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 10)));
            let mut a1: [float32x4_t; 8] =
                core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 10 + 4)));
            let mut a2: [float32x2_t; 8] =
                core::array::from_fn(|j| vld1_f32(z.add((f + j) * 10 + 8)));
            let ca_base = cp.add((f / 4) * tile_stride);
            let cb_base = ca_base.add(tile_stride);

            for ic in 0..cond_size {
                let ca = vld1q_f32(ca_base.add(ic * 4));
                let cb = vld1q_f32(cb_base.add(ic * 4));
                let wp = mw.add(ic * 10);
                let w0 = vld1q_f32(wp);
                let w1 = vld1q_f32(wp.add(4));
                let w2 = vld1_f32(wp.add(8));
                macro_rules! step10_8 {
                    ($j:literal, $j4:literal) => {{
                        a0[$j] = vfmaq_laneq_f32::<$j>(a0[$j], w0, ca);
                        a1[$j] = vfmaq_laneq_f32::<$j>(a1[$j], w1, ca);
                        a2[$j] = vfma_laneq_f32::<$j>(a2[$j], w2, ca);
                        a0[$j4] = vfmaq_laneq_f32::<$j>(a0[$j4], w0, cb);
                        a1[$j4] = vfmaq_laneq_f32::<$j>(a1[$j4], w1, cb);
                        a2[$j4] = vfma_laneq_f32::<$j>(a2[$j4], w2, cb);
                    }};
                }
                step10_8!(0, 4);
                step10_8!(1, 5);
                step10_8!(2, 6);
                step10_8!(3, 7);
            }

            for j in 0..8 {
                let y0 = vmaxq_f32(a0[j], vmulq_f32(a0[j], sv));
                let y1 = vmaxq_f32(a1[j], vmulq_f32(a1[j], sv));
                let y2 = vmax_f32(a2[j], vmul_f32(a2[j], sv2));
                if !is_last {
                    let dst = z.add((f + j) * 10);
                    vst1q_f32(dst, y0);
                    vst1q_f32(dst.add(4), y1);
                    vst1_f32(dst.add(8), y2);
                }
                let h = hp.add((f + j) * 10);
                if is_first {
                    vst1q_f32(h, y0);
                    vst1q_f32(h.add(4), y1);
                    vst1_f32(h.add(8), y2);
                } else {
                    vst1q_f32(h, vaddq_f32(vld1q_f32(h), y0));
                    vst1q_f32(h.add(4), vaddq_f32(vld1q_f32(h.add(4)), y1));
                    vst1_f32(h.add(8), vadd_f32(vld1_f32(h.add(8)), y2));
                }
            }
            f += 8;
        }

        while f < n4 {
            let mut a0: [float32x4_t; 4] = core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 10)));
            let mut a1: [float32x4_t; 4] =
                core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 10 + 4)));
            let mut a2: [float32x2_t; 4] =
                core::array::from_fn(|j| vld1_f32(z.add((f + j) * 10 + 8)));
            let c_base = cp.add((f / 4) * tile_stride);
            for ic in 0..cond_size {
                let cv = vld1q_f32(c_base.add(ic * 4));
                let wp = mw.add(ic * 10);
                let w0 = vld1q_f32(wp);
                let w1 = vld1q_f32(wp.add(4));
                let w2 = vld1_f32(wp.add(8));
                macro_rules! step10_4 {
                    ($j:literal) => {{
                        a0[$j] = vfmaq_laneq_f32::<$j>(a0[$j], w0, cv);
                        a1[$j] = vfmaq_laneq_f32::<$j>(a1[$j], w1, cv);
                        a2[$j] = vfma_laneq_f32::<$j>(a2[$j], w2, cv);
                    }};
                }
                step10_4!(0);
                step10_4!(1);
                step10_4!(2);
                step10_4!(3);
            }
            for j in 0..4 {
                let y0 = vmaxq_f32(a0[j], vmulq_f32(a0[j], sv));
                let y1 = vmaxq_f32(a1[j], vmulq_f32(a1[j], sv));
                let y2 = vmax_f32(a2[j], vmul_f32(a2[j], sv2));
                if !is_last {
                    let dst = z.add((f + j) * 10);
                    vst1q_f32(dst, y0);
                    vst1q_f32(dst.add(4), y1);
                    vst1_f32(dst.add(8), y2);
                }
                let h = hp.add((f + j) * 10);
                if is_first {
                    vst1q_f32(h, y0);
                    vst1q_f32(h.add(4), y1);
                    vst1_f32(h.add(8), y2);
                } else {
                    vst1q_f32(h, vaddq_f32(vld1q_f32(h), y0));
                    vst1q_f32(h.add(4), vaddq_f32(vld1q_f32(h.add(4)), y1));
                    vst1_f32(h.add(8), vadd_f32(vld1_f32(h.add(8)), y2));
                }
            }
            f += 4;
        }

        for f in n4..nf {
            let zf = z.add(f * 10);
            let cf = c_raw.add(f * cond_size);
            let mut a0 = vld1q_f32(zf);
            let mut a1 = vld1q_f32(zf.add(4));
            let mut a2 = vld1_f32(zf.add(8));
            for ic in 0..cond_size {
                let cp_s = cf.add(ic);
                let cv = vld1q_dup_f32(cp_s);
                let cv2 = vld1_dup_f32(cp_s);
                let wp = mw.add(ic * 10);
                a0 = vfmaq_f32(a0, vld1q_f32(wp), cv);
                a1 = vfmaq_f32(a1, vld1q_f32(wp.add(4)), cv);
                a2 = vfma_f32(a2, vld1_f32(wp.add(8)), cv2);
            }
            let y0 = vmaxq_f32(a0, vmulq_f32(a0, sv));
            let y1 = vmaxq_f32(a1, vmulq_f32(a1, sv));
            let y2 = vmax_f32(a2, vmul_f32(a2, sv2));
            if !is_last {
                vst1q_f32(zf, y0);
                vst1q_f32(zf.add(4), y1);
                vst1_f32(zf.add(8), y2);
            }
            let h = hp.add(f * 10);
            if is_first {
                vst1q_f32(h, y0);
                vst1q_f32(h.add(4), y1);
                vst1_f32(h.add(8), y2);
            } else {
                vst1q_f32(h, vaddq_f32(vld1q_f32(h), y0));
                vst1q_f32(h.add(4), vaddq_f32(vld1q_f32(h.add(4)), y1));
                vst1_f32(h.add(8), vadd_f32(vld1_f32(h.add(8)), y2));
            }
        }
    }
}
