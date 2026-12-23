// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use core::arch::aarch64::{
    vdupq_n_f32, vfmaq_f32, vld1q_f32, vld3q_f32, vmaxq_f32, vmulq_f32, vst1q_f32, vst3q_f32,
};

/// Fast 16-wide NEON LeakyReLU for `0.0 <= slope <= 1.0`: `max(x, x * slope)`.
///
/// Fused precomputed FiLM (`z = z * scale + shift`) + LeakyReLU (`0.0 <= slope <= 1.0`)
/// over `nf` frames of width `ch` in a single pass over `data`.
#[target_feature(enable = "neon")]
pub(super) unsafe fn film_precomputed_leaky_relu_block_neon(
    data: &mut [f32],
    scale: &[f32],
    shift: &[f32],
    nf: usize,
    ch: usize,
    slope: f32,
) {
    if nf == 0 || ch == 0 || data.len() < nf * ch || scale.len() < ch || shift.len() < ch {
        return;
    }
    let ptr = data.as_mut_ptr();
    let sc_ptr = scale.as_ptr();
    let sh_ptr = shift.as_ptr();
    let sv = vdupq_n_f32(slope);

    // SAFETY: bounds checked above (`data.len() >= nf * ch`, `scale.len() >= ch`, `shift.len() >= ch`).
    unsafe {
        if ch == 4 {
            let sc = vld1q_f32(sc_ptr);
            let sh = vld1q_f32(sh_ptr);
            let n4 = nf & !3;
            let mut f = 0usize;
            while f < n4 {
                let p0 = ptr.add(f * 4);
                let p1 = p0.add(4);
                let p2 = p0.add(8);
                let p3 = p0.add(12);
                let y0 = vfmaq_f32(sh, vld1q_f32(p0), sc);
                let y1 = vfmaq_f32(sh, vld1q_f32(p1), sc);
                let y2 = vfmaq_f32(sh, vld1q_f32(p2), sc);
                let y3 = vfmaq_f32(sh, vld1q_f32(p3), sc);
                vst1q_f32(p0, vmaxq_f32(y0, vmulq_f32(y0, sv)));
                vst1q_f32(p1, vmaxq_f32(y1, vmulq_f32(y1, sv)));
                vst1q_f32(p2, vmaxq_f32(y2, vmulq_f32(y2, sv)));
                vst1q_f32(p3, vmaxq_f32(y3, vmulq_f32(y3, sv)));
                f += 4;
            }
            for f in n4..nf {
                let p = ptr.add(f * 4);
                let y = vfmaq_f32(sh, vld1q_f32(p), sc);
                vst1q_f32(p, vmaxq_f32(y, vmulq_f32(y, sv)));
            }
        } else if ch == 3 {
            let sc0 = vdupq_n_f32(*sc_ptr);
            let sc1 = vdupq_n_f32(*sc_ptr.add(1));
            let sc2 = vdupq_n_f32(*sc_ptr.add(2));
            let sh0 = vdupq_n_f32(*sh_ptr);
            let sh1 = vdupq_n_f32(*sh_ptr.add(1));
            let sh2 = vdupq_n_f32(*sh_ptr.add(2));
            let n4 = nf & !3;
            let mut f = 0usize;
            while f < n4 {
                let p = ptr.add(f * 3);
                let mut v = vld3q_f32(p);
                v.0 = vfmaq_f32(sh0, v.0, sc0);
                v.1 = vfmaq_f32(sh1, v.1, sc1);
                v.2 = vfmaq_f32(sh2, v.2, sc2);
                v.0 = vmaxq_f32(v.0, vmulq_f32(v.0, sv));
                v.1 = vmaxq_f32(v.1, vmulq_f32(v.1, sv));
                v.2 = vmaxq_f32(v.2, vmulq_f32(v.2, sv));
                vst3q_f32(p, v);
                f += 4;
            }
            let s0 = *sc_ptr;
            let s1 = *sc_ptr.add(1);
            let s2 = *sc_ptr.add(2);
            let b0 = *sh_ptr;
            let b1 = *sh_ptr.add(1);
            let b2 = *sh_ptr.add(2);
            for f in n4..nf {
                let p = ptr.add(f * 3);
                let mut v0 = (*p).mul_add(s0, b0);
                let mut v1 = (*p.add(1)).mul_add(s1, b1);
                let mut v2 = (*p.add(2)).mul_add(s2, b2);
                if v0 < 0.0 {
                    v0 *= slope;
                }
                if v1 < 0.0 {
                    v1 *= slope;
                }
                if v2 < 0.0 {
                    v2 *= slope;
                }
                *p = v0;
                *p.add(1) = v1;
                *p.add(2) = v2;
            }
        } else if ch == 8 {
            let sc0 = vld1q_f32(sc_ptr);
            let sc1 = vld1q_f32(sc_ptr.add(4));
            let sh0 = vld1q_f32(sh_ptr);
            let sh1 = vld1q_f32(sh_ptr.add(4));
            for f in 0..nf {
                let p = ptr.add(f * 8);
                let y0 = vfmaq_f32(sh0, vld1q_f32(p), sc0);
                let y1 = vfmaq_f32(sh1, vld1q_f32(p.add(4)), sc1);
                vst1q_f32(p, vmaxq_f32(y0, vmulq_f32(y0, sv)));
                vst1q_f32(p.add(4), vmaxq_f32(y1, vmulq_f32(y1, sv)));
            }
        } else {
            for f in 0..nf {
                let p = ptr.add(f * ch);
                let mut c = 0usize;
                while c + 4 <= ch {
                    let y = vfmaq_f32(
                        vld1q_f32(sh_ptr.add(c)),
                        vld1q_f32(p.add(c)),
                        vld1q_f32(sc_ptr.add(c)),
                    );
                    vst1q_f32(p.add(c), vmaxq_f32(y, vmulq_f32(y, sv)));
                    c += 4;
                }
                while c < ch {
                    let mut y = (*p.add(c)).mul_add(*sc_ptr.add(c), *sh_ptr.add(c));
                    if y < 0.0 {
                        y *= slope;
                    }
                    *p.add(c) = y;
                    c += 1;
                }
            }
        }
    }
}

/// Exact for all finite `f32` values (`x >= 0 => x >= x*slope`; `x < 0 => x*slope > x`),
/// using 2 NEON instructions (`fmul` + `fmax`) per 4 lanes with 4× unrolling.
#[target_feature(enable = "neon")]
pub(super) unsafe fn leaky_relu_block_neon(data: &mut [f32], slope: f32) {
    let len = data.len();
    let ptr = data.as_mut_ptr();
    let sv = vdupq_n_f32(slope);
    let mut i = 0usize;
    // SAFETY: loop bounds guarantee `i + 16 <= len` and `i + 4 <= len`.
    unsafe {
        while i + 16 <= len {
            let x0 = vld1q_f32(ptr.add(i));
            let x1 = vld1q_f32(ptr.add(i + 4));
            let x2 = vld1q_f32(ptr.add(i + 8));
            let x3 = vld1q_f32(ptr.add(i + 12));
            let y0 = vmaxq_f32(x0, vmulq_f32(x0, sv));
            let y1 = vmaxq_f32(x1, vmulq_f32(x1, sv));
            let y2 = vmaxq_f32(x2, vmulq_f32(x2, sv));
            let y3 = vmaxq_f32(x3, vmulq_f32(x3, sv));
            vst1q_f32(ptr.add(i), y0);
            vst1q_f32(ptr.add(i + 4), y1);
            vst1q_f32(ptr.add(i + 8), y2);
            vst1q_f32(ptr.add(i + 12), y3);
            i += 16;
        }
        while i + 4 <= len {
            let x = vld1q_f32(ptr.add(i));
            vst1q_f32(ptr.add(i), vmaxq_f32(x, vmulq_f32(x, sv)));
            i += 4;
        }
    }
    for v in &mut data[i..] {
        if *v < 0.0 {
            *v *= slope;
        }
    }
}
