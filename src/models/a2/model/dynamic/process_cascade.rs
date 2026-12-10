// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! WaveNet A2 Dynamic model — cascade pipeline methods.
//!
//! These methods are shared with the `WaveNetA2Cascade` orchestrator. They allow the cascade to drive individual sub-arrays
//! (`[WaveNetA2Dyn]`) in sequence: propagating condition outputs, residuals,
//! and head accumulators from one array to the next.

use crate::math::common::SimdMath;

use super::WaveNetA2Dyn;

/// Projects the head accumulator ring into `head_size` interleaved channels
/// per frame (`output[f * head_size + oc]`), applying the `head_rechannel`
/// Conv1D over `channels`, the per-channel bias and the per-channel scale.
///
/// Shared by the single-array [`WaveNetA2Dyn::head_finalize`](super::process::WaveNetA2Dyn)
/// path and the cascade [`WaveNetA2Dyn::cascade_head_finalize`] path so both
/// geometries scale identically (single source of truth for the multi-output
/// head projection).
#[expect(
    clippy::too_many_arguments,
    reason = "Head projection needs the full ring geometry (accum, weights, bias, scale, ring, dims); callers pass model fields directly"
)]
#[inline(always)]
pub(crate) fn project_heads(
    head_accum: &[f32],
    head_rechannel_w: &[f32],
    head_rechannel_b: &[f32],
    head_rechannel_scale: &[f32],
    write_pos: usize,
    ring_mask: usize,
    head_size: usize,
    channels: usize,
    kernel: usize,
    nf: usize,
    output: &mut [f32],
) {
    #[cfg(target_arch = "aarch64")]
    {
        if nf > 0 && head_size > 0 && channels > 0 && kernel > 0 {
            // SAFETY: NEON is baseline on aarch64 and `project_heads_neon` validates
            // all slice lengths fail-closed before raw pointer access.
            unsafe {
                project_heads_neon(
                    head_accum,
                    head_rechannel_w,
                    head_rechannel_b,
                    head_rechannel_scale,
                    write_pos,
                    ring_mask,
                    head_size,
                    channels,
                    kernel,
                    nf,
                    output,
                );
            }
            return;
        }
    }

    let base = write_pos.wrapping_sub(nf);
    for f in 0..nf {
        let col_base = base.wrapping_add(f);
        let out_off = f * head_size;
        for oc in 0..head_size {
            let w_base = oc * kernel * channels;
            let mut y = head_rechannel_b[oc];
            for t in 0..kernel {
                let col = col_base.wrapping_sub(kernel - 1 - t) & ring_mask;
                let ha_off = col * channels;
                let w_off = w_base + t * channels;
                for ic in 0..channels {
                    y += head_rechannel_w[w_off + ic] * head_accum[ha_off + ic];
                }
            }
            output[out_off + oc] = y * head_rechannel_scale[oc];
        }
    }
}

/// 4×4 in-register NEON transpose (`[row][col]` ↔ `[col][row]`).
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
unsafe fn transpose_4x4_neon(
    r0: core::arch::aarch64::float32x4_t,
    r1: core::arch::aarch64::float32x4_t,
    r2: core::arch::aarch64::float32x4_t,
    r3: core::arch::aarch64::float32x4_t,
) -> [core::arch::aarch64::float32x4_t; 4] {
    use core::arch::aarch64::{
        vreinterpretq_f32_f64, vreinterpretq_f64_f32, vtrn1q_f32, vtrn1q_f64, vtrn2q_f32,
        vtrn2q_f64,
    };
    let t0 = vtrn1q_f32(r0, r1);
    let t1 = vtrn2q_f32(r0, r1);
    let t2 = vtrn1q_f32(r2, r3);
    let t3 = vtrn2q_f32(r2, r3);
    [
        vreinterpretq_f32_f64(vtrn1q_f64(
            vreinterpretq_f64_f32(t0),
            vreinterpretq_f64_f32(t2),
        )),
        vreinterpretq_f32_f64(vtrn1q_f64(
            vreinterpretq_f64_f32(t1),
            vreinterpretq_f64_f32(t3),
        )),
        vreinterpretq_f32_f64(vtrn2q_f64(
            vreinterpretq_f64_f32(t0),
            vreinterpretq_f64_f32(t2),
        )),
        vreinterpretq_f32_f64(vtrn2q_f64(
            vreinterpretq_f64_f32(t1),
            vreinterpretq_f64_f32(t3),
        )),
    ]
}

/// Native AArch64 NEON multi-output head projection (`project_heads`).
///
/// Uses a 4-frame × 4-output-channel NEON microkernel (4× weight reuse and 4×
/// history reuse, 21 Q-regs with zero spills) when the ring window is contiguous
/// (true for every call from `WaveNetA2Dyn` / `WaveNetA2Cascade`), falling back
/// to T=4 masked NEON when wrapped across the ring end.
#[cfg(target_arch = "aarch64")]
#[expect(
    clippy::too_many_arguments,
    reason = "Head projection NEON kernel takes the full ring geometry without wrapper indirection"
)]
#[target_feature(enable = "neon")]
unsafe fn project_heads_neon(
    head_accum: &[f32],
    head_rechannel_w: &[f32],
    head_rechannel_b: &[f32],
    head_rechannel_scale: &[f32],
    write_pos: usize,
    ring_mask: usize,
    head_size: usize,
    channels: usize,
    kernel: usize,
    nf: usize,
    output: &mut [f32],
) {
    use core::arch::aarch64::{
        vaddq_f32, vaddv_f32, vaddvq_f32, vdup_n_f32, vdupq_n_f32, vfma_f32, vfmaq_f32, vld1_f32,
        vld1q_f32, vmulq_f32, vpaddq_f32, vst1q_f32,
    };

    let ring_cap = match ring_mask.checked_add(1) {
        Some(n) if n > 0 => n,
        _ => return,
    };
    let ha_needed = match ring_cap.checked_mul(channels) {
        Some(n) if n <= head_accum.len() => n,
        _ => return,
    };
    let kc = match kernel.checked_mul(channels) {
        Some(n) => n,
        None => return,
    };
    let w_needed = match head_size.checked_mul(kc) {
        Some(n) if n <= head_rechannel_w.len() => n,
        _ => return,
    };
    let out_needed = match nf.checked_mul(head_size) {
        Some(n) if n <= output.len() => n,
        _ => return,
    };
    if head_rechannel_b.len() < head_size || head_rechannel_scale.len() < head_size {
        return;
    }
    let _ = (ha_needed, w_needed, out_needed);

    let h_ptr = head_accum.as_ptr();
    let w_ptr = head_rechannel_w.as_ptr();
    let b_ptr = head_rechannel_b.as_ptr();
    let s_ptr = head_rechannel_scale.as_ptr();
    let out_ptr = output.as_mut_ptr();
    let base = write_pos.wrapping_sub(nf);

    let first_col = base.wrapping_sub(kernel - 1) & ring_mask;
    let span = nf.saturating_add(kernel - 1);
    let is_contiguous = (ring_cap & ring_mask) == 0 && first_col.saturating_add(span) <= ring_cap;
    let has_pair = (channels & 3) >= 2;
    let has_odd = (channels & 1) != 0;
    let ch4 = channels & !3;

    // SAFETY: all slice bounds (`head_accum`, `head_rechannel_w`, `head_rechannel_b`,
    // `head_rechannel_scale`, `output`) are validated above.
    unsafe {
        let n4 = nf & !3;
        if is_contiguous {
            let mut f = 0usize;
            while f < n4 {
                let hp_tile = h_ptr.add((first_col + f) * channels);
                let mut oc = 0usize;

                // 4×4 (`4 oc × 4 frames`) microkernel: 16 acc + 4 hist + 1 weight = 21 Q-regs.
                if ch4 == channels && channels >= 4 {
                    while oc + 4 <= head_size {
                        let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
                        let w0 = w_ptr.add(oc * kc);
                        let w1 = w0.add(kc);
                        let w2 = w1.add(kc);
                        let w3 = w2.add(kc);

                        for t in 0..kernel {
                            let h0 = hp_tile.add(t * channels);
                            let h1 = h0.add(channels);
                            let h2 = h1.add(channels);
                            let h3 = h2.add(channels);
                            let t_off = t * channels;
                            let mut ic = 0usize;
                            while ic < channels {
                                let hv0 = vld1q_f32(h0.add(ic));
                                let hv1 = vld1q_f32(h1.add(ic));
                                let hv2 = vld1q_f32(h2.add(ic));
                                let hv3 = vld1q_f32(h3.add(ic));

                                let wv0 = vld1q_f32(w0.add(t_off + ic));
                                acc[0][0] = vfmaq_f32(acc[0][0], wv0, hv0);
                                acc[0][1] = vfmaq_f32(acc[0][1], wv0, hv1);
                                acc[0][2] = vfmaq_f32(acc[0][2], wv0, hv2);
                                acc[0][3] = vfmaq_f32(acc[0][3], wv0, hv3);

                                let wv1 = vld1q_f32(w1.add(t_off + ic));
                                acc[1][0] = vfmaq_f32(acc[1][0], wv1, hv0);
                                acc[1][1] = vfmaq_f32(acc[1][1], wv1, hv1);
                                acc[1][2] = vfmaq_f32(acc[1][2], wv1, hv2);
                                acc[1][3] = vfmaq_f32(acc[1][3], wv1, hv3);

                                let wv2 = vld1q_f32(w2.add(t_off + ic));
                                acc[2][0] = vfmaq_f32(acc[2][0], wv2, hv0);
                                acc[2][1] = vfmaq_f32(acc[2][1], wv2, hv1);
                                acc[2][2] = vfmaq_f32(acc[2][2], wv2, hv2);
                                acc[2][3] = vfmaq_f32(acc[2][3], wv2, hv3);

                                let wv3 = vld1q_f32(w3.add(t_off + ic));
                                acc[3][0] = vfmaq_f32(acc[3][0], wv3, hv0);
                                acc[3][1] = vfmaq_f32(acc[3][1], wv3, hv1);
                                acc[3][2] = vfmaq_f32(acc[3][2], wv3, hv2);
                                acc[3][3] = vfmaq_f32(acc[3][3], wv3, hv3);

                                ic += 4;
                            }
                        }

                        let r0 = vmulq_f32(
                            vaddq_f32(
                                vpaddq_f32(
                                    vpaddq_f32(acc[0][0], acc[0][1]),
                                    vpaddq_f32(acc[0][2], acc[0][3]),
                                ),
                                vdupq_n_f32(*b_ptr.add(oc)),
                            ),
                            vdupq_n_f32(*s_ptr.add(oc)),
                        );
                        let r1 = vmulq_f32(
                            vaddq_f32(
                                vpaddq_f32(
                                    vpaddq_f32(acc[1][0], acc[1][1]),
                                    vpaddq_f32(acc[1][2], acc[1][3]),
                                ),
                                vdupq_n_f32(*b_ptr.add(oc + 1)),
                            ),
                            vdupq_n_f32(*s_ptr.add(oc + 1)),
                        );
                        let r2 = vmulq_f32(
                            vaddq_f32(
                                vpaddq_f32(
                                    vpaddq_f32(acc[2][0], acc[2][1]),
                                    vpaddq_f32(acc[2][2], acc[2][3]),
                                ),
                                vdupq_n_f32(*b_ptr.add(oc + 2)),
                            ),
                            vdupq_n_f32(*s_ptr.add(oc + 2)),
                        );
                        let r3 = vmulq_f32(
                            vaddq_f32(
                                vpaddq_f32(
                                    vpaddq_f32(acc[3][0], acc[3][1]),
                                    vpaddq_f32(acc[3][2], acc[3][3]),
                                ),
                                vdupq_n_f32(*b_ptr.add(oc + 3)),
                            ),
                            vdupq_n_f32(*s_ptr.add(oc + 3)),
                        );
                        let cols = transpose_4x4_neon(r0, r1, r2, r3);
                        vst1q_f32(out_ptr.add(f * head_size + oc), cols[0]);
                        vst1q_f32(out_ptr.add((f + 1) * head_size + oc), cols[1]);
                        vst1q_f32(out_ptr.add((f + 2) * head_size + oc), cols[2]);
                        vst1q_f32(out_ptr.add((f + 3) * head_size + oc), cols[3]);
                        oc += 4;
                    }
                }

                // Remaining `oc` (or non-multiple-of-4 `channels`): T=4 frames per `oc`.
                while oc < head_size {
                    let w_base = w_ptr.add(oc * kc);
                    let mut a0 = vdupq_n_f32(0.0);
                    let mut a1 = vdupq_n_f32(0.0);
                    let mut a2 = vdupq_n_f32(0.0);
                    let mut a3 = vdupq_n_f32(0.0);
                    let mut p0 = vdup_n_f32(0.0);
                    let mut p1 = vdup_n_f32(0.0);
                    let mut p2 = vdup_n_f32(0.0);
                    let mut p3 = vdup_n_f32(0.0);
                    let mut s0 = 0.0f32;
                    let mut s1 = 0.0f32;
                    let mut s2 = 0.0f32;
                    let mut s3 = 0.0f32;

                    for t in 0..kernel {
                        let wp = w_base.add(t * channels);
                        let h0 = hp_tile.add(t * channels);
                        let h1 = h0.add(channels);
                        let h2 = h1.add(channels);
                        let h3 = h2.add(channels);
                        let mut ic = 0usize;
                        while ic < ch4 {
                            let wv = vld1q_f32(wp.add(ic));
                            a0 = vfmaq_f32(a0, wv, vld1q_f32(h0.add(ic)));
                            a1 = vfmaq_f32(a1, wv, vld1q_f32(h1.add(ic)));
                            a2 = vfmaq_f32(a2, wv, vld1q_f32(h2.add(ic)));
                            a3 = vfmaq_f32(a3, wv, vld1q_f32(h3.add(ic)));
                            ic += 4;
                        }
                        if has_pair {
                            let wv = vld1_f32(wp.add(ic));
                            p0 = vfma_f32(p0, wv, vld1_f32(h0.add(ic)));
                            p1 = vfma_f32(p1, wv, vld1_f32(h1.add(ic)));
                            p2 = vfma_f32(p2, wv, vld1_f32(h2.add(ic)));
                            p3 = vfma_f32(p3, wv, vld1_f32(h3.add(ic)));
                            ic += 2;
                        }
                        if has_odd {
                            let ws = *wp.add(ic);
                            s0 = ws.mul_add(*h0.add(ic), s0);
                            s1 = ws.mul_add(*h1.add(ic), s1);
                            s2 = ws.mul_add(*h2.add(ic), s2);
                            s3 = ws.mul_add(*h3.add(ic), s3);
                        }
                    }

                    let mut y = [0.0f32; 4];
                    vst1q_f32(
                        y.as_mut_ptr(),
                        vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3)),
                    );
                    if has_pair {
                        y[0] += vaddv_f32(p0);
                        y[1] += vaddv_f32(p1);
                        y[2] += vaddv_f32(p2);
                        y[3] += vaddv_f32(p3);
                    }
                    if has_odd {
                        y[0] += s0;
                        y[1] += s1;
                        y[2] += s2;
                        y[3] += s3;
                    }
                    let b = *b_ptr.add(oc);
                    let sc = *s_ptr.add(oc);
                    *out_ptr.add(f * head_size + oc) = (y[0] + b) * sc;
                    *out_ptr.add((f + 1) * head_size + oc) = (y[1] + b) * sc;
                    *out_ptr.add((f + 2) * head_size + oc) = (y[2] + b) * sc;
                    *out_ptr.add((f + 3) * head_size + oc) = (y[3] + b) * sc;
                    oc += 1;
                }
                f += 4;
            }

            // Remaining frames (`nf % 4`).
            while f < nf {
                let hp_f = h_ptr.add((first_col + f) * channels);
                let out_f = out_ptr.add(f * head_size);
                for oc in 0..head_size {
                    let w_base = w_ptr.add(oc * kc);
                    let mut a = vdupq_n_f32(0.0);
                    let mut p = vdup_n_f32(0.0);
                    let mut s = 0.0f32;
                    for t in 0..kernel {
                        let wp = w_base.add(t * channels);
                        let ht = hp_f.add(t * channels);
                        let mut ic = 0usize;
                        while ic < ch4 {
                            a = vfmaq_f32(a, vld1q_f32(wp.add(ic)), vld1q_f32(ht.add(ic)));
                            ic += 4;
                        }
                        if has_pair {
                            p = vfma_f32(p, vld1_f32(wp.add(ic)), vld1_f32(ht.add(ic)));
                            ic += 2;
                        }
                        if has_odd {
                            s = (*wp.add(ic)).mul_add(*ht.add(ic), s);
                        }
                    }
                    let mut y = vaddvq_f32(a);
                    if has_pair {
                        y += vaddv_f32(p);
                    }
                    if has_odd {
                        y += s;
                    }
                    *out_f.add(oc) = (y + *b_ptr.add(oc)) * *s_ptr.add(oc);
                }
                f += 1;
            }
            return;
        }

        // Wrapped ring fallback: masked T=4 NEON.
        let mut f = 0usize;
        while f < n4 {
            let col_base = base.wrapping_add(f);
            for oc in 0..head_size {
                let w_base = w_ptr.add(oc * kc);
                let mut a0 = vdupq_n_f32(0.0);
                let mut a1 = vdupq_n_f32(0.0);
                let mut a2 = vdupq_n_f32(0.0);
                let mut a3 = vdupq_n_f32(0.0);
                let mut p0 = vdup_n_f32(0.0);
                let mut p1 = vdup_n_f32(0.0);
                let mut p2 = vdup_n_f32(0.0);
                let mut p3 = vdup_n_f32(0.0);
                let mut s0 = 0.0f32;
                let mut s1 = 0.0f32;
                let mut s2 = 0.0f32;
                let mut s3 = 0.0f32;

                for t in 0..kernel {
                    let back = kernel - 1 - t;
                    let c0 = col_base.wrapping_sub(back) & ring_mask;
                    let c1 = col_base.wrapping_add(1).wrapping_sub(back) & ring_mask;
                    let c2 = col_base.wrapping_add(2).wrapping_sub(back) & ring_mask;
                    let c3 = col_base.wrapping_add(3).wrapping_sub(back) & ring_mask;
                    let wp = w_base.add(t * channels);
                    let h0 = h_ptr.add(c0 * channels);
                    let h1 = h_ptr.add(c1 * channels);
                    let h2 = h_ptr.add(c2 * channels);
                    let h3 = h_ptr.add(c3 * channels);
                    let mut ic = 0usize;
                    while ic < ch4 {
                        let wv = vld1q_f32(wp.add(ic));
                        a0 = vfmaq_f32(a0, wv, vld1q_f32(h0.add(ic)));
                        a1 = vfmaq_f32(a1, wv, vld1q_f32(h1.add(ic)));
                        a2 = vfmaq_f32(a2, wv, vld1q_f32(h2.add(ic)));
                        a3 = vfmaq_f32(a3, wv, vld1q_f32(h3.add(ic)));
                        ic += 4;
                    }
                    if has_pair {
                        let wv = vld1_f32(wp.add(ic));
                        p0 = vfma_f32(p0, wv, vld1_f32(h0.add(ic)));
                        p1 = vfma_f32(p1, wv, vld1_f32(h1.add(ic)));
                        p2 = vfma_f32(p2, wv, vld1_f32(h2.add(ic)));
                        p3 = vfma_f32(p3, wv, vld1_f32(h3.add(ic)));
                        ic += 2;
                    }
                    if has_odd {
                        let ws = *wp.add(ic);
                        s0 = ws.mul_add(*h0.add(ic), s0);
                        s1 = ws.mul_add(*h1.add(ic), s1);
                        s2 = ws.mul_add(*h2.add(ic), s2);
                        s3 = ws.mul_add(*h3.add(ic), s3);
                    }
                }
                let mut y = [0.0f32; 4];
                vst1q_f32(
                    y.as_mut_ptr(),
                    vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3)),
                );
                if has_pair {
                    y[0] += vaddv_f32(p0);
                    y[1] += vaddv_f32(p1);
                    y[2] += vaddv_f32(p2);
                    y[3] += vaddv_f32(p3);
                }
                if has_odd {
                    y[0] += s0;
                    y[1] += s1;
                    y[2] += s2;
                    y[3] += s3;
                }
                let b = *b_ptr.add(oc);
                let sc = *s_ptr.add(oc);
                *out_ptr.add(f * head_size + oc) = (y[0] + b) * sc;
                *out_ptr.add((f + 1) * head_size + oc) = (y[1] + b) * sc;
                *out_ptr.add((f + 2) * head_size + oc) = (y[2] + b) * sc;
                *out_ptr.add((f + 3) * head_size + oc) = (y[3] + b) * sc;
            }
            f += 4;
        }

        while f < nf {
            let col_base = base.wrapping_add(f);
            let out_f = out_ptr.add(f * head_size);
            for oc in 0..head_size {
                let w_base = w_ptr.add(oc * kc);
                let mut a = vdupq_n_f32(0.0);
                let mut p = vdup_n_f32(0.0);
                let mut s = 0.0f32;
                for t in 0..kernel {
                    let col = col_base.wrapping_sub(kernel - 1 - t) & ring_mask;
                    let wp = w_base.add(t * channels);
                    let ht = h_ptr.add(col * channels);
                    let mut ic = 0usize;
                    while ic < ch4 {
                        a = vfmaq_f32(a, vld1q_f32(wp.add(ic)), vld1q_f32(ht.add(ic)));
                        ic += 4;
                    }
                    if has_pair {
                        p = vfma_f32(p, vld1_f32(wp.add(ic)), vld1_f32(ht.add(ic)));
                        ic += 2;
                    }
                    if has_odd {
                        s = (*wp.add(ic)).mul_add(*ht.add(ic), s);
                    }
                }
                let mut y = vaddvq_f32(a);
                if has_pair {
                    y += vaddv_f32(p);
                }
                if has_odd {
                    y += s;
                }
                *out_f.add(oc) = (y + *b_ptr.add(oc)) * *s_ptr.add(oc);
            }
            f += 1;
        }
    }
}

/// Native AArch64 NEON inter-array residual rechannel GEMM:
/// `layer_in[f, c] = sum_ic residual[f, ic] * rechannel_w[c, ic]`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn residual_rechannel_neon(
    residual: &[f32],
    rechannel_w: &[f32],
    layer_in: &mut [f32],
    nf: usize,
    src_channels: usize,
    channels: usize,
) {
    use core::arch::aarch64::{
        vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32, vpaddq_f32, vst1q_f32,
    };

    if nf == 0 || src_channels == 0 || channels == 0 {
        return;
    }
    let res_needed = match nf.checked_mul(src_channels) {
        Some(n) if n <= residual.len() => n,
        _ => return,
    };
    let w_needed = match channels.checked_mul(src_channels) {
        Some(n) if n <= rechannel_w.len() => n,
        _ => return,
    };
    let out_needed = match nf.checked_mul(channels) {
        Some(n) if n <= layer_in.len() => n,
        _ => return,
    };
    let _ = (res_needed, w_needed, out_needed);

    let r_ptr = residual.as_ptr();
    let w_ptr = rechannel_w.as_ptr();
    let out_ptr = layer_in.as_mut_ptr();
    let n4 = nf & !3;

    // SAFETY: all slice extents are validated above.
    unsafe {
        let mut f = 0usize;
        while f < n4 {
            let r0 = r_ptr.add(f * src_channels);
            let r1 = r0.add(src_channels);
            let r2 = r1.add(src_channels);
            let r3 = r2.add(src_channels);

            let mut c = 0usize;
            while c + 4 <= channels {
                let w0 = w_ptr.add(c * src_channels);
                let w1 = w0.add(src_channels);
                let w2 = w1.add(src_channels);
                let w3 = w2.add(src_channels);

                let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
                let mut ic = 0usize;
                while ic + 4 <= src_channels {
                    let rv0 = vld1q_f32(r0.add(ic));
                    let rv1 = vld1q_f32(r1.add(ic));
                    let rv2 = vld1q_f32(r2.add(ic));
                    let rv3 = vld1q_f32(r3.add(ic));

                    let wv0 = vld1q_f32(w0.add(ic));
                    acc[0][0] = vfmaq_f32(acc[0][0], wv0, rv0);
                    acc[0][1] = vfmaq_f32(acc[0][1], wv0, rv1);
                    acc[0][2] = vfmaq_f32(acc[0][2], wv0, rv2);
                    acc[0][3] = vfmaq_f32(acc[0][3], wv0, rv3);

                    let wv1 = vld1q_f32(w1.add(ic));
                    acc[1][0] = vfmaq_f32(acc[1][0], wv1, rv0);
                    acc[1][1] = vfmaq_f32(acc[1][1], wv1, rv1);
                    acc[1][2] = vfmaq_f32(acc[1][2], wv1, rv2);
                    acc[1][3] = vfmaq_f32(acc[1][3], wv1, rv3);

                    let wv2 = vld1q_f32(w2.add(ic));
                    acc[2][0] = vfmaq_f32(acc[2][0], wv2, rv0);
                    acc[2][1] = vfmaq_f32(acc[2][1], wv2, rv1);
                    acc[2][2] = vfmaq_f32(acc[2][2], wv2, rv2);
                    acc[2][3] = vfmaq_f32(acc[2][3], wv2, rv3);

                    let wv3 = vld1q_f32(w3.add(ic));
                    acc[3][0] = vfmaq_f32(acc[3][0], wv3, rv0);
                    acc[3][1] = vfmaq_f32(acc[3][1], wv3, rv1);
                    acc[3][2] = vfmaq_f32(acc[3][2], wv3, rv2);
                    acc[3][3] = vfmaq_f32(acc[3][3], wv3, rv3);
                    ic += 4;
                }

                let mut rows = [vdupq_n_f32(0.0); 4];
                for o in 0..4 {
                    let mut sum = vpaddq_f32(
                        vpaddq_f32(acc[o][0], acc[o][1]),
                        vpaddq_f32(acc[o][2], acc[o][3]),
                    );
                    if ic < src_channels {
                        let wp = w_ptr.add((c + o) * src_channels);
                        let mut tail = [0.0f32; 4];
                        let mut kk = ic;
                        while kk < src_channels {
                            let wk = *wp.add(kk);
                            tail[0] = wk.mul_add(*r0.add(kk), tail[0]);
                            tail[1] = wk.mul_add(*r1.add(kk), tail[1]);
                            tail[2] = wk.mul_add(*r2.add(kk), tail[2]);
                            tail[3] = wk.mul_add(*r3.add(kk), tail[3]);
                            kk += 1;
                        }
                        sum = vaddq_f32(sum, vld1q_f32(tail.as_ptr()));
                    }
                    rows[o] = sum;
                }

                let cols = transpose_4x4_neon(rows[0], rows[1], rows[2], rows[3]);
                vst1q_f32(out_ptr.add(f * channels + c), cols[0]);
                vst1q_f32(out_ptr.add((f + 1) * channels + c), cols[1]);
                vst1q_f32(out_ptr.add((f + 2) * channels + c), cols[2]);
                vst1q_f32(out_ptr.add((f + 3) * channels + c), cols[3]);
                c += 4;
            }

            while c < channels {
                let wp = w_ptr.add(c * src_channels);
                let mut a0 = vdupq_n_f32(0.0);
                let mut a1 = vdupq_n_f32(0.0);
                let mut a2 = vdupq_n_f32(0.0);
                let mut a3 = vdupq_n_f32(0.0);
                let mut ic = 0usize;
                while ic + 4 <= src_channels {
                    let wv = vld1q_f32(wp.add(ic));
                    a0 = vfmaq_f32(a0, wv, vld1q_f32(r0.add(ic)));
                    a1 = vfmaq_f32(a1, wv, vld1q_f32(r1.add(ic)));
                    a2 = vfmaq_f32(a2, wv, vld1q_f32(r2.add(ic)));
                    a3 = vfmaq_f32(a3, wv, vld1q_f32(r3.add(ic)));
                    ic += 4;
                }
                let mut y = [0.0f32; 4];
                vst1q_f32(
                    y.as_mut_ptr(),
                    vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3)),
                );
                while ic < src_channels {
                    let wk = *wp.add(ic);
                    y[0] = wk.mul_add(*r0.add(ic), y[0]);
                    y[1] = wk.mul_add(*r1.add(ic), y[1]);
                    y[2] = wk.mul_add(*r2.add(ic), y[2]);
                    y[3] = wk.mul_add(*r3.add(ic), y[3]);
                    ic += 1;
                }
                *out_ptr.add(f * channels + c) = y[0];
                *out_ptr.add((f + 1) * channels + c) = y[1];
                *out_ptr.add((f + 2) * channels + c) = y[2];
                *out_ptr.add((f + 3) * channels + c) = y[3];
                c += 1;
            }
            f += 4;
        }

        while f < nf {
            let rf = r_ptr.add(f * src_channels);
            let of = out_ptr.add(f * channels);
            for c in 0..channels {
                let wp = w_ptr.add(c * src_channels);
                let mut a = vdupq_n_f32(0.0);
                let mut ic = 0usize;
                while ic + 4 <= src_channels {
                    a = vfmaq_f32(a, vld1q_f32(wp.add(ic)), vld1q_f32(rf.add(ic)));
                    ic += 4;
                }
                let mut sum = vaddvq_f32(a);
                while ic < src_channels {
                    sum = (*wp.add(ic)).mul_add(*rf.add(ic), sum);
                    ic += 1;
                }
                *of.add(c) = sum;
            }
            f += 1;
        }
    }
}

impl WaveNetA2Dyn {
    /// Runs the per-layer loop for the cascade pipeline.
    /// Caller must pre-fill `self.layer_in` and initialize `self.head_accum`
    /// before calling this method. After return, `self.layer_in` contains
    /// the residual output (for cascading to next array) and
    /// `self.head_accum` contains the accumulated head (for head_conv or
    /// cascading to next array).
    #[inline(always)]
    pub(crate) fn cascade_layer_loop<M: SimdMath>(
        &mut self,
        nf: usize,
        input: &[f32],
        pos: usize,
        use_cond_dsp: bool,
        cond_size: usize,
        is_first_array: bool,
    ) {
        let head_wp = self.advance_head_ring(nf);

        #[cfg(target_arch = "aarch64")]
        {
            let cond_ch = cond_size.max(1);
            let cond_buf: &[f32] = if use_cond_dsp {
                &self.condition_dsp_output[..nf * cond_size]
            } else {
                &input[pos * cond_ch..(pos + nf) * cond_ch]
            };
            // SAFETY: NEON is baseline on aarch64 and `pack_condition_tiles_neon` validates
            // slice lengths before reading or writing.
            self.cond_packed_frames = unsafe {
                super::post_conv_neon::pack_condition_tiles_neon(
                    cond_buf,
                    &mut self.cond_packed_scratch,
                    nf,
                    cond_size,
                )
            };
        }

        for li in 0..self.num_layers {
            self.layer_forward_dispatch::<M>(
                li,
                nf,
                input,
                pos,
                head_wp,
                use_cond_dsp,
                cond_size,
                is_first_array,
                false, // The next array consumes even the last layer's residual.
            );
        }

        self.head_write_pos = (head_wp + nf) & self.head_ring_mask;
    }

    /// Finalizes the head convolution for cascade — uses the current
    /// head_write_pos (set by cascade_layer_loop).
    /// When head_size > 1, applies full Conv1D(CH→1, K=16, bias, head_scale)
    /// per output channel matching the C++ reference.
    #[inline(always)]
    pub(crate) fn cascade_head_finalize(&mut self, nf: usize, output: &mut [f32]) {
        let head_size = self.head_size;
        if head_size == 1 {
            if let Some(ref head) = self.head_conv {
                head.process(
                    &self.head_accum,
                    self.head_write_pos,
                    self.head_ring_mask,
                    nf,
                    output,
                );
            }
        } else {
            project_heads(
                &self.head_accum,
                &self.head_rechannel_w,
                &self.head_rechannel_b,
                &self.head_rechannel_scale,
                self.head_write_pos,
                self.head_ring_mask,
                head_size,
                self.head_accum_size,
                self.head_kernel_size,
                nf,
                output,
            );
        }
    }

    /// Writes mono input into `layer_in` with rechannel scaling.
    /// For the cascade: Array 0 receives mono input directly.
    #[inline(always)]
    pub(crate) fn cascade_write_mono_input(&mut self, input: &[f32], pos: usize, nf: usize) {
        let channels = self.channels;
        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::{
                vdupq_n_f32, vld1q_f32, vmulq_f32, vmulq_laneq_f32, vst1q_f32,
            };
            if channels > 0
                && pos.checked_add(nf).is_some_and(|end| end <= input.len())
                && self.rechannel_w_f32.len() >= channels
                && nf
                    .checked_mul(channels)
                    .is_some_and(|n| n <= self.layer_in.len())
            {
                // SAFETY: all slice bounds are validated above; NEON is baseline on aarch64.
                unsafe {
                    let in_ptr = input.as_ptr().add(pos);
                    let w_ptr = self.rechannel_w_f32.as_ptr();
                    let out_ptr = self.layer_in.as_mut_ptr();
                    let n4 = nf & !3;
                    let mut c = 0usize;
                    while c + 4 <= channels {
                        let wv = vld1q_f32(w_ptr.add(c));
                        let mut f = 0usize;
                        while f < n4 {
                            let xv = vld1q_f32(in_ptr.add(f));
                            vst1q_f32(out_ptr.add(f * channels + c), vmulq_laneq_f32::<0>(wv, xv));
                            vst1q_f32(
                                out_ptr.add((f + 1) * channels + c),
                                vmulq_laneq_f32::<1>(wv, xv),
                            );
                            vst1q_f32(
                                out_ptr.add((f + 2) * channels + c),
                                vmulq_laneq_f32::<2>(wv, xv),
                            );
                            vst1q_f32(
                                out_ptr.add((f + 3) * channels + c),
                                vmulq_laneq_f32::<3>(wv, xv),
                            );
                            f += 4;
                        }
                        while f < nf {
                            let xv = vdupq_n_f32(*in_ptr.add(f));
                            vst1q_f32(out_ptr.add(f * channels + c), vmulq_f32(wv, xv));
                            f += 1;
                        }
                        c += 4;
                    }
                    while c < channels {
                        let ws = *w_ptr.add(c);
                        for f in 0..nf {
                            *out_ptr.add(f * channels + c) = ws * *in_ptr.add(f);
                        }
                        c += 1;
                    }
                }
                return;
            }
        }
        for f in 0..nf {
            let base = f * channels;
            let x = input[pos + f];
            for c in 0..channels {
                self.layer_in[base + c] = self.rechannel_w_f32[c] * x;
            }
        }
    }

    /// Writes multi-channel residual from a previous array into `layer_in`
    /// with rechannel scaling. `residual` is `nf * src_channels` elements.
    #[inline(always)]
    pub(crate) fn cascade_write_residual_input(
        &mut self,
        residual: &[f32],
        nf: usize,
        src_channels: usize,
    ) {
        let channels = self.channels;
        let in_ch = self.input_channels;
        assert_eq!(in_ch, src_channels, "input_channels mismatch in cascade");
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is baseline on aarch64 and `residual_rechannel_neon`
            // validates all slice extents fail-closed before raw pointer access.
            unsafe {
                residual_rechannel_neon(
                    residual,
                    &self.rechannel_w_f32,
                    &mut self.layer_in,
                    nf,
                    src_channels,
                    channels,
                );
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        for f in 0..nf {
            let base = f * channels;
            let rbase = f * src_channels;
            for c in 0..channels {
                let mut sum = 0.0f32;
                for ic in 0..src_channels {
                    sum += residual[rbase + ic] * self.rechannel_w_f32[c * src_channels + ic];
                }
                self.layer_in[base + c] = sum;
            }
        }
    }

    /// Copies condition output into this array's `condition_dsp_output` buffer
    /// so that `layer_forward_dispatch` can use it.
    ///
    /// Fail-closed (F-10/H-05): this runs on the RT path and must never
    /// allocate or panic. The destination is pre-allocated to
    /// `condition_size × max_buffer_size`; the copied frame count is clamped to
    /// both the destination and source capacities so a hostile/host-provided
    /// `cond_buf` or oversized `nf` degrades gracefully instead of panicking.
    #[inline(always)]
    pub(crate) fn cascade_set_condition(&mut self, cond_buf: &[f32], nf: usize, cond_size: usize) {
        let dest = &mut self.condition_dsp_output;
        let cond_size = cond_size.max(1);
        let dest_frames = dest.len() / cond_size;
        let src_frames = cond_buf.len() / cond_size;
        let nf_copied = nf.min(dest_frames).min(src_frames);
        if nf_copied == nf {
            let n = nf_copied * cond_size;
            // When `condition_dsp` is present the caller passes the engine's own
            // `condition_dsp_output` as `cond_buf` — a self-copy. Skip it to
            // avoid overlapping `copy_from_slice` (UB contract violation).
            if !core::ptr::eq(cond_buf.as_ptr(), dest.as_ptr()) {
                dest[0..n].copy_from_slice(&cond_buf[0..n]);
            }
        } else if cond_size > 1 && cond_buf.len() >= nf && dest_frames >= nf {
            // Mono input broadcast across all condition channels when condition_dsp is absent (R-18).
            for f in 0..nf {
                let val = cond_buf[f];
                for c in 0..cond_size {
                    dest[f * cond_size + c] = val;
                }
            }
        } else if nf_copied > 0 {
            let n = nf_copied * cond_size;
            if !core::ptr::eq(cond_buf.as_ptr(), dest.as_ptr()) {
                dest[0..n].copy_from_slice(&cond_buf[0..n]);
            }
        }
    }

    /// Seeds this array's head_accum from the previous array's post-rechannel
    /// head output (computed by `cascade_head_finalize`).
    ///
    /// Copies `min(prev_head_size, self.head_accum_size)` channels per frame,
    /// zero-filling the remainder.
    #[inline(always)]
    pub(crate) fn cascade_seed_head_from_output(
        &mut self,
        prev_head_output: &[f32],
        nf: usize,
        prev_head_size: usize,
    ) {
        let copy_ch = prev_head_size.min(self.head_accum_size);
        // Match the layer loop's write position before seeding: wrapping after
        // this copy would leave the incoming head at the old ring position.
        let curr_wp = self.advance_head_ring(nf);
        let accum_ch = self.head_accum_size;
        let head_cap = self.head_ring_mask.saturating_add(1);
        let curr_head = &mut self.head_accum;
        if prev_head_size == accum_ch
            && curr_wp.saturating_add(nf) <= head_cap
            && let Some(total) = nf.checked_mul(accum_ch)
            && let Some(dst_start) = curr_wp.checked_mul(accum_ch)
            && dst_start.saturating_add(total) <= curr_head.len()
            && total <= prev_head_output.len()
        {
            curr_head[dst_start..dst_start + total].copy_from_slice(&prev_head_output[..total]);
            return;
        }
        for f in 0..nf {
            let prev_off = f * prev_head_size;
            let curr_off = ((curr_wp + f) & self.head_ring_mask) * accum_ch;
            for c in 0..copy_ch {
                curr_head[curr_off + c] = prev_head_output[prev_off + c];
            }
            for c in copy_ch..accum_ch {
                curr_head[curr_off + c] = 0.0;
            }
        }
    }
}
