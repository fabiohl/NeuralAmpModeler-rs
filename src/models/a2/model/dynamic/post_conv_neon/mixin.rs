// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use core::arch::aarch64::{
    float32x2_t, float32x4_t, vdupq_n_f32, vfma_f32, vfma_laneq_f32, vfmaq_f32, vfmaq_lane_f32,
    vfmaq_laneq_f32, vld1_dup_f32, vld1_f32, vld1q_dup_f32, vld1q_f32, vld3q_f32, vst1_f32,
    vst1q_f32, vst3q_f32,
};

#[expect(
    clippy::too_many_arguments,
    reason = "NEON mixin micro-kernel taking validated slices and dimensions"
)]
#[target_feature(enable = "neon")]
pub(super) unsafe fn mixin_block_neon(
    z_block: &mut [f32],
    mixin_w: &[f32],
    cond_buf: &[f32],
    cond_packed: &[f32],
    cond_packed_frames: usize,
    nf: usize,
    ch: usize,
    cond_size: usize,
) {
    let z = z_block.as_mut_ptr();
    let w = mixin_w.as_ptr();
    let c_raw = cond_buf.as_ptr();

    if cond_size == 1 {
        let n4 = nf & !3;
        if ch == 3 {
            // SAFETY: `ch == 3`, `n4 <= nf`, `z` covers `nf * 3`, `w` covers `3`, `c_raw` covers `nf`.
            unsafe {
                let w_arr = [*w, *w.add(1), *w.add(2), 0.0];
                let wv = vld1q_f32(w_arr.as_ptr());
                let mut f = 0usize;
                while f < n4 {
                    let cv = vld1q_f32(c_raw.add(f));
                    let mut z3 = vld3q_f32(z.add(f * 3));
                    z3.0 = vfmaq_laneq_f32::<0>(z3.0, cv, wv);
                    z3.1 = vfmaq_laneq_f32::<1>(z3.1, cv, wv);
                    z3.2 = vfmaq_laneq_f32::<2>(z3.2, cv, wv);
                    vst3q_f32(z.add(f * 3), z3);
                    f += 4;
                }
                for f in n4..nf {
                    let c0 = *c_raw.add(f);
                    *z.add(f * 3) = (*w).mul_add(c0, *z.add(f * 3));
                    *z.add(f * 3 + 1) = (*w.add(1)).mul_add(c0, *z.add(f * 3 + 1));
                    *z.add(f * 3 + 2) = (*w.add(2)).mul_add(c0, *z.add(f * 3 + 2));
                }
            }
            return;
        }
        // SAFETY: `z` covers `nf * ch`, `w` covers `ch`, `c_raw` covers `nf`.
        unsafe {
            let mut f = 0usize;
            while f < n4 {
                let cv = vld1q_f32(c_raw.add(f));
                let mut oc = 0usize;
                while oc + 4 <= ch {
                    let wv = vld1q_f32(w.add(oc));
                    macro_rules! lane_f {
                        ($j:literal) => {{
                            let zp = z.add((f + $j) * ch + oc);
                            vst1q_f32(zp, vfmaq_laneq_f32::<$j>(vld1q_f32(zp), wv, cv));
                        }};
                    }
                    lane_f!(0);
                    lane_f!(1);
                    lane_f!(2);
                    lane_f!(3);
                    oc += 4;
                }
                if oc + 2 <= ch {
                    let wv = vld1_f32(w.add(oc));
                    macro_rules! lane_f2 {
                        ($j:literal) => {{
                            let zp = z.add((f + $j) * ch + oc);
                            vst1_f32(zp, vfma_laneq_f32::<$j>(vld1_f32(zp), wv, cv));
                        }};
                    }
                    lane_f2!(0);
                    lane_f2!(1);
                    lane_f2!(2);
                    lane_f2!(3);
                    oc += 2;
                }
                if oc < ch {
                    let ws = *w.add(oc);
                    for j in 0..4 {
                        let zp = z.add((f + j) * ch + oc);
                        *zp = ws.mul_add(*c_raw.add(f + j), *zp);
                    }
                }
                f += 4;
            }
            for f in n4..nf {
                let c0 = *c_raw.add(f);
                let cv = vdupq_n_f32(c0);
                let mut oc = 0usize;
                while oc + 4 <= ch {
                    let zp = z.add(f * ch + oc);
                    vst1q_f32(zp, vfmaq_f32(vld1q_f32(zp), vld1q_f32(w.add(oc)), cv));
                    oc += 4;
                }
                while oc < ch {
                    let zp = z.add(f * ch + oc);
                    *zp = (*w.add(oc)).mul_add(c0, *zp);
                    oc += 1;
                }
            }
        }
        return;
    }

    let n_tiled = nf & !3;
    let packed_ready =
        n_tiled > 0 && cond_packed_frames >= n_tiled && cond_packed.len() >= n_tiled * cond_size;

    let mut f_done = 0usize;
    if packed_ready {
        let cp = cond_packed.as_ptr();
        let tile_stride = cond_size * 4;
        if ch == 3 {
            // T=8 using hardware `vld3q_f32` / `vst3q_f32` — zero wasted SIMD lanes.
            let n8 = nf & !7;
            // SAFETY: `f + 8 <= n8 <= n_tiled <= nf`, `cond_packed` covers `n_tiled * cond_size`,
            // `w` covers `cond_size * 3`. For `ic < cond_size - 1`, `ic * 3 + 4 <= cond_size * 3`.
            unsafe {
                let mut f = 0usize;
                while f < n8 {
                    let mut za = vld3q_f32(z.add(f * 3));
                    let mut zb = vld3q_f32(z.add((f + 4) * 3));
                    let ca_base = cp.add((f / 4) * tile_stride);
                    let cb_base = ca_base.add(tile_stride);

                    let last_ic = cond_size - 1;
                    for ic in 0..last_ic {
                        let wv = vld1q_f32(w.add(ic * 3));
                        let ca = vld1q_f32(ca_base.add(ic * 4));
                        let cb = vld1q_f32(cb_base.add(ic * 4));
                        za.0 = vfmaq_laneq_f32::<0>(za.0, ca, wv);
                        za.1 = vfmaq_laneq_f32::<1>(za.1, ca, wv);
                        za.2 = vfmaq_laneq_f32::<2>(za.2, ca, wv);
                        zb.0 = vfmaq_laneq_f32::<0>(zb.0, cb, wv);
                        zb.1 = vfmaq_laneq_f32::<1>(zb.1, cb, wv);
                        zb.2 = vfmaq_laneq_f32::<2>(zb.2, cb, wv);
                    }
                    let w01 = vld1_f32(w.add(last_ic * 3));
                    let w2 = vld1q_dup_f32(w.add(last_ic * 3 + 2));
                    let ca = vld1q_f32(ca_base.add(last_ic * 4));
                    let cb = vld1q_f32(cb_base.add(last_ic * 4));
                    za.0 = vfmaq_lane_f32::<0>(za.0, ca, w01);
                    za.1 = vfmaq_lane_f32::<1>(za.1, ca, w01);
                    za.2 = vfmaq_f32(za.2, ca, w2);
                    zb.0 = vfmaq_lane_f32::<0>(zb.0, cb, w01);
                    zb.1 = vfmaq_lane_f32::<1>(zb.1, cb, w01);
                    zb.2 = vfmaq_f32(zb.2, cb, w2);

                    vst3q_f32(z.add(f * 3), za);
                    vst3q_f32(z.add((f + 4) * 3), zb);
                    f += 8;
                }
                while f < n_tiled {
                    let mut za = vld3q_f32(z.add(f * 3));
                    let ca_base = cp.add((f / 4) * tile_stride);
                    let last_ic = cond_size - 1;
                    for ic in 0..last_ic {
                        let wv = vld1q_f32(w.add(ic * 3));
                        let ca = vld1q_f32(ca_base.add(ic * 4));
                        za.0 = vfmaq_laneq_f32::<0>(za.0, ca, wv);
                        za.1 = vfmaq_laneq_f32::<1>(za.1, ca, wv);
                        za.2 = vfmaq_laneq_f32::<2>(za.2, ca, wv);
                    }
                    let w01 = vld1_f32(w.add(last_ic * 3));
                    let w2 = vld1q_dup_f32(w.add(last_ic * 3 + 2));
                    let ca = vld1q_f32(ca_base.add(last_ic * 4));
                    za.0 = vfmaq_lane_f32::<0>(za.0, ca, w01);
                    za.1 = vfmaq_lane_f32::<1>(za.1, ca, w01);
                    za.2 = vfmaq_f32(za.2, ca, w2);
                    vst3q_f32(z.add(f * 3), za);
                    f += 4;
                }
            }
            f_done = n_tiled;
        } else if ch == 10 {
            // Dedicated 10-channel (4 + 4 + 2) T=4 pass — hits the CH=10 switch pedal in one pass.
            // SAFETY: `f + 4 <= n_tiled <= nf`, `z` covers `nf * 10`, `w` covers `cond_size * 10`,
            // `cond_packed` covers `n_tiled * cond_size`.
            unsafe {
                let mut f = 0usize;
                while f < n_tiled {
                    let mut a0: [float32x4_t; 4] =
                        core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 10)));
                    let mut a1: [float32x4_t; 4] =
                        core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 10 + 4)));
                    let mut a2: [float32x2_t; 4] =
                        core::array::from_fn(|j| vld1_f32(z.add((f + j) * 10 + 8)));
                    let c_base = cp.add((f / 4) * tile_stride);

                    for ic in 0..cond_size {
                        let cv = vld1q_f32(c_base.add(ic * 4));
                        let wp = w.add(ic * 10);
                        let w0 = vld1q_f32(wp);
                        let w1 = vld1q_f32(wp.add(4));
                        let w2 = vld1_f32(wp.add(8));
                        macro_rules! step10 {
                            ($j:literal) => {{
                                a0[$j] = vfmaq_laneq_f32::<$j>(a0[$j], w0, cv);
                                a1[$j] = vfmaq_laneq_f32::<$j>(a1[$j], w1, cv);
                                a2[$j] = vfma_laneq_f32::<$j>(a2[$j], w2, cv);
                            }};
                        }
                        step10!(0);
                        step10!(1);
                        step10!(2);
                        step10!(3);
                    }

                    for j in 0..4 {
                        let dst = z.add((f + j) * 10);
                        vst1q_f32(dst, a0[j]);
                        vst1q_f32(dst.add(4), a1[j]);
                        vst1_f32(dst.add(8), a2[j]);
                    }
                    f += 4;
                }
            }
            f_done = n_tiled;
        } else if ch == 8 {
            // T=8 8-channel pass (16 accumulators, 4.0 FMAs per load).
            let n8 = nf & !7;
            // SAFETY: `z` covers `nf * 8`, `w` covers `cond_size * 8`, `cond_packed` covers `n_tiled * cond_size`.
            unsafe {
                let mut f = 0usize;
                while f < n8 {
                    let mut a0: [float32x4_t; 8] =
                        core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 8)));
                    let mut a1: [float32x4_t; 8] =
                        core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 8 + 4)));
                    let ca_base = cp.add((f / 4) * tile_stride);
                    let cb_base = ca_base.add(tile_stride);

                    for ic in 0..cond_size {
                        let ca = vld1q_f32(ca_base.add(ic * 4));
                        let cb = vld1q_f32(cb_base.add(ic * 4));
                        let wp = w.add(ic * 8);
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

                    for j in 0..8 {
                        let dst = z.add((f + j) * 8);
                        vst1q_f32(dst, a0[j]);
                        vst1q_f32(dst.add(4), a1[j]);
                    }
                    f += 8;
                }
                while f < n_tiled {
                    let mut a0: [float32x4_t; 4] =
                        core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 8)));
                    let mut a1: [float32x4_t; 4] =
                        core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 8 + 4)));
                    let c_base = cp.add((f / 4) * tile_stride);
                    for ic in 0..cond_size {
                        let cv = vld1q_f32(c_base.add(ic * 4));
                        let wp = w.add(ic * 8);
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
                        let dst = z.add((f + j) * 8);
                        vst1q_f32(dst, a0[j]);
                        vst1q_f32(dst.add(4), a1[j]);
                    }
                    f += 4;
                }
            }
            f_done = n_tiled;
        } else {
            // Generic T=4 packed mixin for any other width (4-wide + 2-wide + scalar).
            // SAFETY: `z` covers `nf * ch`, `w` covers `cond_size * ch`, `cond_packed` covers `n_tiled * cond_size`.
            unsafe {
                let mut f = 0usize;
                while f < n_tiled {
                    let c_base = cp.add((f / 4) * tile_stride);
                    let mut oc = 0usize;
                    while oc + 4 <= ch {
                        let mut a: [float32x4_t; 4] =
                            core::array::from_fn(|j| vld1q_f32(z.add((f + j) * ch + oc)));
                        for ic in 0..cond_size {
                            let cv = vld1q_f32(c_base.add(ic * 4));
                            let wv = vld1q_f32(w.add(ic * ch + oc));
                            a[0] = vfmaq_laneq_f32::<0>(a[0], wv, cv);
                            a[1] = vfmaq_laneq_f32::<1>(a[1], wv, cv);
                            a[2] = vfmaq_laneq_f32::<2>(a[2], wv, cv);
                            a[3] = vfmaq_laneq_f32::<3>(a[3], wv, cv);
                        }
                        for (j, &acc) in a.iter().enumerate() {
                            vst1q_f32(z.add((f + j) * ch + oc), acc);
                        }
                        oc += 4;
                    }
                    if oc + 2 <= ch {
                        let mut a: [float32x2_t; 4] =
                            core::array::from_fn(|j| vld1_f32(z.add((f + j) * ch + oc)));
                        for ic in 0..cond_size {
                            let cv = vld1q_f32(c_base.add(ic * 4));
                            let wv = vld1_f32(w.add(ic * ch + oc));
                            a[0] = vfma_laneq_f32::<0>(a[0], wv, cv);
                            a[1] = vfma_laneq_f32::<1>(a[1], wv, cv);
                            a[2] = vfma_laneq_f32::<2>(a[2], wv, cv);
                            a[3] = vfma_laneq_f32::<3>(a[3], wv, cv);
                        }
                        for (j, &acc) in a.iter().enumerate() {
                            vst1_f32(z.add((f + j) * ch + oc), acc);
                        }
                        oc += 2;
                    }
                    if oc < ch {
                        for j in 0..4 {
                            let zp = z.add((f + j) * ch + oc);
                            let mut sum = *zp;
                            let cf = c_raw.add((f + j) * cond_size);
                            for ic in 0..cond_size {
                                sum = (*w.add(ic * ch + oc)).mul_add(*cf.add(ic), sum);
                            }
                            *zp = sum;
                        }
                    }
                    f += 4;
                }
            }
            f_done = n_tiled;
        }
    }

    // Remainder frames (`f_done..nf`) or fallback when `cond_packed` was not sized.
    // SAFETY: `f < nf`, so `z` covers `(f + 1) * ch`, `c_raw` covers `(f + 1) * cond_size`,
    // and `w` covers `cond_size * ch`.
    unsafe {
        for f in f_done..nf {
            let cf = c_raw.add(f * cond_size);
            let zf = z.add(f * ch);
            let mut oc = 0usize;
            while oc + 4 <= ch {
                let mut acc = vld1q_f32(zf.add(oc));
                let mut ic = 0usize;
                while ic + 4 <= cond_size {
                    let cv = vld1q_f32(cf.add(ic));
                    acc = vfmaq_laneq_f32::<0>(acc, vld1q_f32(w.add(ic * ch + oc)), cv);
                    acc = vfmaq_laneq_f32::<1>(acc, vld1q_f32(w.add((ic + 1) * ch + oc)), cv);
                    acc = vfmaq_laneq_f32::<2>(acc, vld1q_f32(w.add((ic + 2) * ch + oc)), cv);
                    acc = vfmaq_laneq_f32::<3>(acc, vld1q_f32(w.add((ic + 3) * ch + oc)), cv);
                    ic += 4;
                }
                while ic < cond_size {
                    let cv = vld1q_dup_f32(cf.add(ic));
                    acc = vfmaq_f32(acc, vld1q_f32(w.add(ic * ch + oc)), cv);
                    ic += 1;
                }
                vst1q_f32(zf.add(oc), acc);
                oc += 4;
            }
            if oc + 2 <= ch {
                let mut acc = vld1_f32(zf.add(oc));
                let mut ic = 0usize;
                while ic + 4 <= cond_size {
                    let cv = vld1q_f32(cf.add(ic));
                    acc = vfma_laneq_f32::<0>(acc, vld1_f32(w.add(ic * ch + oc)), cv);
                    acc = vfma_laneq_f32::<1>(acc, vld1_f32(w.add((ic + 1) * ch + oc)), cv);
                    acc = vfma_laneq_f32::<2>(acc, vld1_f32(w.add((ic + 2) * ch + oc)), cv);
                    acc = vfma_laneq_f32::<3>(acc, vld1_f32(w.add((ic + 3) * ch + oc)), cv);
                    ic += 4;
                }
                while ic < cond_size {
                    let cv = vld1_dup_f32(cf.add(ic));
                    acc = vfma_f32(acc, vld1_f32(w.add(ic * ch + oc)), cv);
                    ic += 1;
                }
                vst1_f32(zf.add(oc), acc);
                oc += 2;
            }
            if oc < ch {
                let mut sum = *zf.add(oc);
                for ic in 0..cond_size {
                    sum = (*w.add(ic * ch + oc)).mul_add(*cf.add(ic), sum);
                }
                *zf.add(oc) = sum;
            }
        }
    }
}
