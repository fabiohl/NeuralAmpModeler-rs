// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use super::FiLMLayer;

impl FiLMLayer {
    /// Native AArch64 NEON `_cond_to_scale_shift`: computes 4 output rows at a
    /// time sharing condition loads, with vectorized pairwise reduction.
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn cond_to_scale_shift_neon(&mut self, condition: &[f32]) {
        use core::arch::aarch64::{
            vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32, vmulq_f32, vpaddq_f32,
            vst1q_f32,
        };

        let g = self.config.groups as usize;
        if g == 0 {
            return;
        }
        let cond_per_group = self.cond_size / g;
        let out_per_group = if self.config.shift {
            self.channels * 2 / g
        } else {
            self.channels / g
        };
        let w_ptr = self.weights.as_ptr();
        let b_ptr = self.bias.as_ptr();
        let dst_ptr = self.scale_shift_buf.as_mut_ptr();
        let cond_base = condition.as_ptr();

        // SAFETY: `load()` validated `weights.len() >= g * out_per_group * cond_per_group`,
        // `bias.len() >= out_rows`, `scale_shift_buf.len() == channels * 2`, and caller
        // guarantees `condition.len() >= cond_size >= g * cond_per_group`.
        unsafe {
            for grp in 0..g {
                let c_ptr = cond_base.add(grp * cond_per_group);
                let w_offset = grp * out_per_group * cond_per_group;
                let out_base = grp * out_per_group;

                if cond_per_group == 1 {
                    let c0 = *c_ptr;
                    let cv = vdupq_n_f32(c0);
                    let zero = vdupq_n_f32(0.0);
                    let mut row = 0usize;
                    while row + 4 <= out_per_group {
                        let go = out_base + row;
                        let bv = vld1q_f32(b_ptr.add(go));
                        let wv = vld1q_f32(w_ptr.add(w_offset + row));
                        vst1q_f32(
                            dst_ptr.add(go),
                            vaddq_f32(bv, vaddq_f32(zero, vmulq_f32(wv, cv))),
                        );
                        row += 4;
                    }
                    while row < out_per_group {
                        let go = out_base + row;
                        let prod = *w_ptr.add(w_offset + row) * c0;
                        *dst_ptr.add(go) = *b_ptr.add(go) + (0.0f32 + prod);
                        row += 1;
                    }
                } else if cond_per_group >= 4 {
                    let mut row = 0usize;
                    while row + 4 <= out_per_group {
                        let go = out_base + row;
                        let w0 = w_ptr.add(w_offset + row * cond_per_group);
                        let w1 = w0.add(cond_per_group);
                        let w2 = w1.add(cond_per_group);
                        let w3 = w2.add(cond_per_group);

                        let mut a0 = vdupq_n_f32(0.0);
                        let mut a1 = vdupq_n_f32(0.0);
                        let mut a2 = vdupq_n_f32(0.0);
                        let mut a3 = vdupq_n_f32(0.0);
                        let mut k = 0usize;
                        while k + 4 <= cond_per_group {
                            let cv = vld1q_f32(c_ptr.add(k));
                            a0 = vfmaq_f32(a0, vld1q_f32(w0.add(k)), cv);
                            a1 = vfmaq_f32(a1, vld1q_f32(w1.add(k)), cv);
                            a2 = vfmaq_f32(a2, vld1q_f32(w2.add(k)), cv);
                            a3 = vfmaq_f32(a3, vld1q_f32(w3.add(k)), cv);
                            k += 4;
                        }
                        let mut sums = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
                        if k < cond_per_group {
                            let mut t = [0.0f32; 4];
                            while k < cond_per_group {
                                let ck = *c_ptr.add(k);
                                t[0] = (*w0.add(k)).mul_add(ck, t[0]);
                                t[1] = (*w1.add(k)).mul_add(ck, t[1]);
                                t[2] = (*w2.add(k)).mul_add(ck, t[2]);
                                t[3] = (*w3.add(k)).mul_add(ck, t[3]);
                                k += 1;
                            }
                            sums = vaddq_f32(sums, vld1q_f32(t.as_ptr()));
                        }
                        vst1q_f32(dst_ptr.add(go), vaddq_f32(vld1q_f32(b_ptr.add(go)), sums));
                        row += 4;
                    }
                    while row < out_per_group {
                        let go = out_base + row;
                        let wp = w_ptr.add(w_offset + row * cond_per_group);
                        let mut a0 = vdupq_n_f32(0.0);
                        let mut k = 0usize;
                        while k + 4 <= cond_per_group {
                            a0 = vfmaq_f32(a0, vld1q_f32(wp.add(k)), vld1q_f32(c_ptr.add(k)));
                            k += 4;
                        }
                        let mut sum = vaddvq_f32(a0);
                        while k < cond_per_group {
                            sum = (*wp.add(k)).mul_add(*c_ptr.add(k), sum);
                            k += 1;
                        }
                        *dst_ptr.add(go) = *b_ptr.add(go) + sum;
                        row += 1;
                    }
                } else {
                    // Small `cond_per_group` (0, 2, or 3).
                    for row in 0..out_per_group {
                        let go = out_base + row;
                        let wp = w_ptr.add(w_offset + row * cond_per_group);
                        let mut acc = 0.0f32;
                        for k in 0..cond_per_group {
                            acc += *wp.add(k) * *c_ptr.add(k);
                        }
                        *dst_ptr.add(go) = *b_ptr.add(go) + acc;
                    }
                }
            }

            if !self.config.shift {
                let zero = vdupq_n_f32(0.0);
                let mut c = self.channels;
                let end = self.channels * 2;
                while c + 4 <= end {
                    vst1q_f32(dst_ptr.add(c), zero);
                    c += 4;
                }
                while c < end {
                    *dst_ptr.add(c) = 0.0;
                    c += 1;
                }
            }
        }
    }

    /// Returns `(scale, shift)` slices when host-precomputed modulation is active
    /// and the scratch buffer covers both vectors.
    #[cfg(target_arch = "aarch64")]
    #[inline]
    pub(crate) fn precomputed_scale_shift(&self) -> Option<(&[f32], &[f32])> {
        if !self.precomputed_modulation || self.channels == 0 {
            return None;
        }
        let needed = self.channels.checked_mul(2)?;
        if self.scale_shift_buf.len() < needed {
            return None;
        }
        Some((
            &self.scale_shift_buf[..self.channels],
            &self.scale_shift_buf[self.channels..needed],
        ))
    }

    /// Chunk-batched AArch64 NEON FiLM application over `nf` contiguous frames
    /// of width `ch` (`data[..nf * ch]`).
    ///
    /// When host-precomputed modulation is active, hoists the constant `scale`
    /// and `shift` vectors into NEON registers once for the entire chunk.
    ///
    /// # Safety
    /// Caller must run on aarch64 (baseline NEON). Slice lengths are checked
    /// fail-closed before raw pointer access.
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn process_block_neon(
        &mut self,
        data: &mut [f32],
        cond_buf: &[f32],
        nf: usize,
        ch: usize,
    ) {
        use core::arch::aarch64::{
            vdupq_n_f32, vfmaq_f32, vld1q_f32, vld3q_f32, vst1q_f32, vst3q_f32,
        };

        let total = match nf.checked_mul(ch) {
            Some(n) if n > 0 && n <= data.len() => n,
            _ => return,
        };
        if ch > self.channels || self.scale_shift_buf.len() < self.channels * 2 {
            return;
        }

        if self.precomputed_modulation {
            let scale = self.scale_shift_buf.as_ptr();
            let shift = scale.wrapping_add(self.channels);
            let dst = data.as_mut_ptr();
            // SAFETY: `total == nf * ch <= data.len()`, `ch <= self.channels`, and
            // `self.scale_shift_buf.len() >= self.channels * 2`, so every scale/shift
            // and frame access below stays in bounds.
            unsafe {
                if ch == 3 {
                    let sc0 = vdupq_n_f32(*scale);
                    let sc1 = vdupq_n_f32(*scale.add(1));
                    let sc2 = vdupq_n_f32(*scale.add(2));
                    let sh0 = vdupq_n_f32(*shift);
                    let sh1 = vdupq_n_f32(*shift.add(1));
                    let sh2 = vdupq_n_f32(*shift.add(2));
                    let n4 = nf & !3;
                    let mut f = 0usize;
                    while f < n4 {
                        let p = dst.add(f * 3);
                        let mut v = vld3q_f32(p);
                        v.0 = vfmaq_f32(sh0, v.0, sc0);
                        v.1 = vfmaq_f32(sh1, v.1, sc1);
                        v.2 = vfmaq_f32(sh2, v.2, sc2);
                        vst3q_f32(p, v);
                        f += 4;
                    }
                    let s0 = *scale;
                    let s1 = *scale.add(1);
                    let s2 = *scale.add(2);
                    let b0 = *shift;
                    let b1 = *shift.add(1);
                    let b2 = *shift.add(2);
                    for f in n4..nf {
                        let p = dst.add(f * 3);
                        *p = (*p).mul_add(s0, b0);
                        *p.add(1) = (*p.add(1)).mul_add(s1, b1);
                        *p.add(2) = (*p.add(2)).mul_add(s2, b2);
                    }
                } else if ch == 4 {
                    let sc = vld1q_f32(scale);
                    let sh = vld1q_f32(shift);
                    let n4 = nf & !3;
                    let mut f = 0usize;
                    while f < n4 {
                        let p0 = dst.add(f * 4);
                        let p1 = p0.add(4);
                        let p2 = p0.add(8);
                        let p3 = p0.add(12);
                        vst1q_f32(p0, vfmaq_f32(sh, vld1q_f32(p0), sc));
                        vst1q_f32(p1, vfmaq_f32(sh, vld1q_f32(p1), sc));
                        vst1q_f32(p2, vfmaq_f32(sh, vld1q_f32(p2), sc));
                        vst1q_f32(p3, vfmaq_f32(sh, vld1q_f32(p3), sc));
                        f += 4;
                    }
                    for f in n4..nf {
                        let p = dst.add(f * 4);
                        vst1q_f32(p, vfmaq_f32(sh, vld1q_f32(p), sc));
                    }
                } else if ch == 8 {
                    let sc0 = vld1q_f32(scale);
                    let sc1 = vld1q_f32(scale.add(4));
                    let sh0 = vld1q_f32(shift);
                    let sh1 = vld1q_f32(shift.add(4));
                    for f in 0..nf {
                        let p = dst.add(f * 8);
                        vst1q_f32(p, vfmaq_f32(sh0, vld1q_f32(p), sc0));
                        vst1q_f32(p.add(4), vfmaq_f32(sh1, vld1q_f32(p.add(4)), sc1));
                    }
                } else {
                    for f in 0..nf {
                        let p = dst.add(f * ch);
                        let mut c = 0usize;
                        while c + 4 <= ch {
                            let v = vld1q_f32(p.add(c));
                            let sc = vld1q_f32(scale.add(c));
                            let sh = vld1q_f32(shift.add(c));
                            vst1q_f32(p.add(c), vfmaq_f32(sh, v, sc));
                            c += 4;
                        }
                        while c < ch {
                            *p.add(c) = (*p.add(c)).mul_add(*scale.add(c), *shift.add(c));
                            c += 1;
                        }
                    }
                }
            }
            return;
        }

        let cond_size = self.cond_size;
        let needed_cond = match nf.checked_mul(cond_size) {
            Some(n) if n <= cond_buf.len() => n,
            _ => return,
        };
        let _ = needed_cond;

        // Live FiLM fast paths for `groups == 1`: fuse projection + modulation
        // across 4-frame tiles in NEON registers with zero `scale_shift_buf` traffic.
        if self.config.groups == 1 && cond_size >= 1 {
            let has_shift = self.config.shift;
            let out_rows = if has_shift {
                match self.channels.checked_mul(2) {
                    Some(n) => n,
                    None => return,
                }
            } else {
                self.channels
            };
            let needed_w = match out_rows.checked_mul(cond_size) {
                Some(n) => n,
                None => return,
            };
            if self.weights.len() >= needed_w && self.bias.len() >= out_rows {
                if cond_size == 1 {
                    // SAFETY: all slice bounds (`data`, `cond_buf`, `weights`, `bias`)
                    // are validated above; NEON is baseline on aarch64.
                    unsafe {
                        self.process_block_live_cond1_neon(
                            data.as_mut_ptr(),
                            cond_buf.as_ptr(),
                            nf,
                            ch,
                        );
                    }
                    return;
                }
                if cond_size >= 4 && nf >= 4 {
                    // SAFETY: all slice bounds are validated above; NEON is baseline on aarch64.
                    unsafe {
                        self.process_block_live_multi_cond_neon(
                            data.as_mut_ptr(),
                            cond_buf.as_ptr(),
                            nf,
                            ch,
                            cond_size,
                        );
                    }
                    return;
                }
            }
        }

        for (f, frame) in data[..total].chunks_exact_mut(ch).enumerate() {
            let cond_slice = &cond_buf[f * cond_size..(f + 1) * cond_size];
            // SAFETY: `cond_slice` has length `self.cond_size` and `frame` has length `ch <= self.channels`.
            unsafe {
                self.cond_to_scale_shift_neon(cond_slice);
                self.apply_modulation(frame);
            }
        }
    }

    /// Fused live `cond_size == 1`, `groups == 1` block NEON kernel.
    ///
    /// Keeps scale/shift weights and biases in NEON registers across the entire
    /// chunk (`nf` frames) with zero `scale_shift_buf` memory round-trips.
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn process_block_live_cond1_neon(
        &self,
        dst: *mut f32,
        cond_ptr: *const f32,
        nf: usize,
        ch: usize,
    ) {
        use core::arch::aarch64::{
            vaddq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32, vld3q_f32, vmulq_f32, vmulq_laneq_f32,
            vst1q_f32, vst3q_f32,
        };

        let w_ptr = self.weights.as_ptr();
        let b_ptr = self.bias.as_ptr();
        let has_shift = self.config.shift;
        let full_ch = self.channels;
        let zero = vdupq_n_f32(0.0);

        // SAFETY: caller validated `data >= nf * ch`, `cond_buf >= nf`, `ch <= full_ch`,
        // `weights >= out_rows`, and `bias >= out_rows`.
        unsafe {
            if ch == 3 {
                let ws0 = vdupq_n_f32(*w_ptr);
                let ws1 = vdupq_n_f32(*w_ptr.add(1));
                let ws2 = vdupq_n_f32(*w_ptr.add(2));
                let bs0 = vdupq_n_f32(*b_ptr);
                let bs1 = vdupq_n_f32(*b_ptr.add(1));
                let bs2 = vdupq_n_f32(*b_ptr.add(2));

                let n4 = nf & !3;
                let mut f = 0usize;
                if has_shift {
                    let wt0 = vdupq_n_f32(*w_ptr.add(full_ch));
                    let wt1 = vdupq_n_f32(*w_ptr.add(full_ch + 1));
                    let wt2 = vdupq_n_f32(*w_ptr.add(full_ch + 2));
                    let bt0 = vdupq_n_f32(*b_ptr.add(full_ch));
                    let bt1 = vdupq_n_f32(*b_ptr.add(full_ch + 1));
                    let bt2 = vdupq_n_f32(*b_ptr.add(full_ch + 2));
                    while f < n4 {
                        let cv = vld1q_f32(cond_ptr.add(f));
                        let p = dst.add(f * 3);
                        let mut v = vld3q_f32(p);
                        let s0 = vaddq_f32(bs0, vaddq_f32(zero, vmulq_f32(ws0, cv)));
                        let s1 = vaddq_f32(bs1, vaddq_f32(zero, vmulq_f32(ws1, cv)));
                        let s2 = vaddq_f32(bs2, vaddq_f32(zero, vmulq_f32(ws2, cv)));
                        let t0 = vaddq_f32(bt0, vaddq_f32(zero, vmulq_f32(wt0, cv)));
                        let t1 = vaddq_f32(bt1, vaddq_f32(zero, vmulq_f32(wt1, cv)));
                        let t2 = vaddq_f32(bt2, vaddq_f32(zero, vmulq_f32(wt2, cv)));
                        v.0 = vfmaq_f32(t0, v.0, s0);
                        v.1 = vfmaq_f32(t1, v.1, s1);
                        v.2 = vfmaq_f32(t2, v.2, s2);
                        vst3q_f32(p, v);
                        f += 4;
                    }
                    while f < nf {
                        let c0 = *cond_ptr.add(f);
                        let p = dst.add(f * 3);
                        for k in 0..3 {
                            let s = *b_ptr.add(k) + (0.0f32 + *w_ptr.add(k) * c0);
                            let t =
                                *b_ptr.add(full_ch + k) + (0.0f32 + *w_ptr.add(full_ch + k) * c0);
                            *p.add(k) = (*p.add(k)).mul_add(s, t);
                        }
                        f += 1;
                    }
                } else {
                    while f < n4 {
                        let cv = vld1q_f32(cond_ptr.add(f));
                        let p = dst.add(f * 3);
                        let mut v = vld3q_f32(p);
                        let s0 = vaddq_f32(bs0, vaddq_f32(zero, vmulq_f32(ws0, cv)));
                        let s1 = vaddq_f32(bs1, vaddq_f32(zero, vmulq_f32(ws1, cv)));
                        let s2 = vaddq_f32(bs2, vaddq_f32(zero, vmulq_f32(ws2, cv)));
                        v.0 = vmulq_f32(v.0, s0);
                        v.1 = vmulq_f32(v.1, s1);
                        v.2 = vmulq_f32(v.2, s2);
                        vst3q_f32(p, v);
                        f += 4;
                    }
                    while f < nf {
                        let c0 = *cond_ptr.add(f);
                        let p = dst.add(f * 3);
                        for k in 0..3 {
                            let s = *b_ptr.add(k) + (0.0f32 + *w_ptr.add(k) * c0);
                            *p.add(k) *= s;
                        }
                        f += 1;
                    }
                }
                return;
            }

            // Channel-block outer (`c` by 4), frame-tiled T=4 inner: keeps all 4
            // weights/biases resident in NEON registers across every frame in the chunk.
            let n4 = nf & !3;
            let mut c = 0usize;
            while c + 4 <= ch {
                let w_sc = vld1q_f32(w_ptr.add(c));
                let b_sc = vld1q_f32(b_ptr.add(c));
                if has_shift {
                    let w_sh = vld1q_f32(w_ptr.add(full_ch + c));
                    let b_sh = vld1q_f32(b_ptr.add(full_ch + c));
                    let mut f = 0usize;
                    while f < n4 {
                        let cv = vld1q_f32(cond_ptr.add(f));
                        macro_rules! mod_lane {
                            ($j:literal) => {{
                                let p = dst.add((f + $j) * ch + c);
                                let s = vaddq_f32(
                                    b_sc,
                                    vaddq_f32(zero, vmulq_laneq_f32::<$j>(w_sc, cv)),
                                );
                                let t = vaddq_f32(
                                    b_sh,
                                    vaddq_f32(zero, vmulq_laneq_f32::<$j>(w_sh, cv)),
                                );
                                vst1q_f32(p, vfmaq_f32(t, vld1q_f32(p), s));
                            }};
                        }
                        mod_lane!(0);
                        mod_lane!(1);
                        mod_lane!(2);
                        mod_lane!(3);
                        f += 4;
                    }
                    while f < nf {
                        let cv = vdupq_n_f32(*cond_ptr.add(f));
                        let p = dst.add(f * ch + c);
                        let s = vaddq_f32(b_sc, vaddq_f32(zero, vmulq_f32(w_sc, cv)));
                        let t = vaddq_f32(b_sh, vaddq_f32(zero, vmulq_f32(w_sh, cv)));
                        vst1q_f32(p, vfmaq_f32(t, vld1q_f32(p), s));
                        f += 1;
                    }
                } else {
                    let mut f = 0usize;
                    while f < n4 {
                        let cv = vld1q_f32(cond_ptr.add(f));
                        macro_rules! mod_lane_noshift {
                            ($j:literal) => {{
                                let p = dst.add((f + $j) * ch + c);
                                let s = vaddq_f32(
                                    b_sc,
                                    vaddq_f32(zero, vmulq_laneq_f32::<$j>(w_sc, cv)),
                                );
                                vst1q_f32(p, vmulq_f32(vld1q_f32(p), s));
                            }};
                        }
                        mod_lane_noshift!(0);
                        mod_lane_noshift!(1);
                        mod_lane_noshift!(2);
                        mod_lane_noshift!(3);
                        f += 4;
                    }
                    while f < nf {
                        let cv = vdupq_n_f32(*cond_ptr.add(f));
                        let p = dst.add(f * ch + c);
                        let s = vaddq_f32(b_sc, vaddq_f32(zero, vmulq_f32(w_sc, cv)));
                        vst1q_f32(p, vmulq_f32(vld1q_f32(p), s));
                        f += 1;
                    }
                }
                c += 4;
            }

            while c < ch {
                let ws = *w_ptr.add(c);
                let bs = *b_ptr.add(c);
                if has_shift {
                    let wt = *w_ptr.add(full_ch + c);
                    let bt = *b_ptr.add(full_ch + c);
                    for f in 0..nf {
                        let c0 = *cond_ptr.add(f);
                        let s = bs + (0.0f32 + ws * c0);
                        let t = bt + (0.0f32 + wt * c0);
                        let p = dst.add(f * ch + c);
                        *p = (*p).mul_add(s, t);
                    }
                } else {
                    for f in 0..nf {
                        let c0 = *cond_ptr.add(f);
                        let s = bs + (0.0f32 + ws * c0);
                        let p = dst.add(f * ch + c);
                        *p *= s;
                    }
                }
                c += 1;
            }
        }
    }

    /// Fused live `cond_size >= 4`, `groups == 1` block NEON kernel.
    ///
    /// Tiles 4 frames × 4 channels simultaneously (4× weight reuse and 4× condition
    /// reuse), transposing the 4×4 projected scale/shift blocks in registers for
    /// contiguous 128-bit `data` modulation with zero `scale_shift_buf` traffic.
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn process_block_live_multi_cond_neon(
        &self,
        dst: *mut f32,
        cond_ptr: *const f32,
        nf: usize,
        ch: usize,
        cond_size: usize,
    ) {
        use core::arch::aarch64::{
            float32x4_t, vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32, vmulq_f32,
            vpaddq_f32, vreinterpretq_f32_f64, vreinterpretq_f64_f32, vst1q_f32, vtrn1q_f32,
            vtrn1q_f64, vtrn2q_f32, vtrn2q_f64,
        };

        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn dot_4x4(
            w_base: *const f32,
            b_base: *const f32,
            c0: *const f32,
            c1: *const f32,
            c2: *const f32,
            c3: *const f32,
            cond_size: usize,
        ) -> [float32x4_t; 4] {
            // SAFETY: caller validated all weight, bias, and condition pointer bounds.
            unsafe {
                let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
                let mut k = 0usize;
                while k + 4 <= cond_size {
                    let cv0 = vld1q_f32(c0.add(k));
                    let cv1 = vld1q_f32(c1.add(k));
                    let cv2 = vld1q_f32(c2.add(k));
                    let cv3 = vld1q_f32(c3.add(k));
                    for (r, row_acc) in acc.iter_mut().enumerate() {
                        let wv = vld1q_f32(w_base.add(r * cond_size + k));
                        row_acc[0] = vfmaq_f32(row_acc[0], wv, cv0);
                        row_acc[1] = vfmaq_f32(row_acc[1], wv, cv1);
                        row_acc[2] = vfmaq_f32(row_acc[2], wv, cv2);
                        row_acc[3] = vfmaq_f32(row_acc[3], wv, cv3);
                    }
                    k += 4;
                }
                let mut rows = [vdupq_n_f32(0.0); 4];
                for r in 0..4 {
                    let mut sum = vpaddq_f32(
                        vpaddq_f32(acc[r][0], acc[r][1]),
                        vpaddq_f32(acc[r][2], acc[r][3]),
                    );
                    if k < cond_size {
                        let wp = w_base.add(r * cond_size);
                        let mut t = [0.0f32; 4];
                        let mut kk = k;
                        while kk < cond_size {
                            let wk = *wp.add(kk);
                            t[0] = wk.mul_add(*c0.add(kk), t[0]);
                            t[1] = wk.mul_add(*c1.add(kk), t[1]);
                            t[2] = wk.mul_add(*c2.add(kk), t[2]);
                            t[3] = wk.mul_add(*c3.add(kk), t[3]);
                            kk += 1;
                        }
                        sum = vaddq_f32(sum, vld1q_f32(t.as_ptr()));
                    }
                    rows[r] = vaddq_f32(sum, vdupq_n_f32(*b_base.add(r)));
                }
                // Transpose `[row][frame]` → `[frame][row]`.
                let t0 = vtrn1q_f32(rows[0], rows[1]);
                let t1 = vtrn2q_f32(rows[0], rows[1]);
                let t2 = vtrn1q_f32(rows[2], rows[3]);
                let t3 = vtrn2q_f32(rows[2], rows[3]);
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
        }

        let w_ptr = self.weights.as_ptr();
        let b_ptr = self.bias.as_ptr();
        let has_shift = self.config.shift;
        let full_ch = self.channels;
        let n4 = nf & !3;

        // SAFETY: caller validated all slice bounds.
        unsafe {
            let mut f = 0usize;
            while f < n4 {
                let c0 = cond_ptr.add(f * cond_size);
                let c1 = c0.add(cond_size);
                let c2 = c1.add(cond_size);
                let c3 = c2.add(cond_size);

                let mut c = 0usize;
                while c + 4 <= ch {
                    let s_frames = dot_4x4(
                        w_ptr.add(c * cond_size),
                        b_ptr.add(c),
                        c0,
                        c1,
                        c2,
                        c3,
                        cond_size,
                    );
                    if has_shift {
                        let t_frames = dot_4x4(
                            w_ptr.add((full_ch + c) * cond_size),
                            b_ptr.add(full_ch + c),
                            c0,
                            c1,
                            c2,
                            c3,
                            cond_size,
                        );
                        for j in 0..4 {
                            let p = dst.add((f + j) * ch + c);
                            vst1q_f32(p, vfmaq_f32(t_frames[j], vld1q_f32(p), s_frames[j]));
                        }
                    } else {
                        for (j, &sf) in s_frames.iter().enumerate() {
                            let p = dst.add((f + j) * ch + c);
                            vst1q_f32(p, vmulq_f32(vld1q_f32(p), sf));
                        }
                    }
                    c += 4;
                }

                // Remaining channels (`ch % 4`), still T=4 frames sharing weights.
                while c < ch {
                    let ws_row = w_ptr.add(c * cond_size);
                    let mut a0 = vdupq_n_f32(0.0);
                    let mut a1 = vdupq_n_f32(0.0);
                    let mut a2 = vdupq_n_f32(0.0);
                    let mut a3 = vdupq_n_f32(0.0);
                    let mut k = 0usize;
                    while k + 4 <= cond_size {
                        let wv = vld1q_f32(ws_row.add(k));
                        a0 = vfmaq_f32(a0, wv, vld1q_f32(c0.add(k)));
                        a1 = vfmaq_f32(a1, wv, vld1q_f32(c1.add(k)));
                        a2 = vfmaq_f32(a2, wv, vld1q_f32(c2.add(k)));
                        a3 = vfmaq_f32(a3, wv, vld1q_f32(c3.add(k)));
                        k += 4;
                    }
                    let mut sv = [0.0f32; 4];
                    vst1q_f32(
                        sv.as_mut_ptr(),
                        vaddq_f32(
                            vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3)),
                            vdupq_n_f32(*b_ptr.add(c)),
                        ),
                    );
                    while k < cond_size {
                        let wk = *ws_row.add(k);
                        sv[0] = wk.mul_add(*c0.add(k), sv[0]);
                        sv[1] = wk.mul_add(*c1.add(k), sv[1]);
                        sv[2] = wk.mul_add(*c2.add(k), sv[2]);
                        sv[3] = wk.mul_add(*c3.add(k), sv[3]);
                        k += 1;
                    }
                    if has_shift {
                        let wt_row = w_ptr.add((full_ch + c) * cond_size);
                        let mut b0 = vdupq_n_f32(0.0);
                        let mut b1 = vdupq_n_f32(0.0);
                        let mut b2 = vdupq_n_f32(0.0);
                        let mut b3 = vdupq_n_f32(0.0);
                        let mut kk = 0usize;
                        while kk + 4 <= cond_size {
                            let wv = vld1q_f32(wt_row.add(kk));
                            b0 = vfmaq_f32(b0, wv, vld1q_f32(c0.add(kk)));
                            b1 = vfmaq_f32(b1, wv, vld1q_f32(c1.add(kk)));
                            b2 = vfmaq_f32(b2, wv, vld1q_f32(c2.add(kk)));
                            b3 = vfmaq_f32(b3, wv, vld1q_f32(c3.add(kk)));
                            kk += 4;
                        }
                        let mut tv = [0.0f32; 4];
                        vst1q_f32(
                            tv.as_mut_ptr(),
                            vaddq_f32(
                                vpaddq_f32(vpaddq_f32(b0, b1), vpaddq_f32(b2, b3)),
                                vdupq_n_f32(*b_ptr.add(full_ch + c)),
                            ),
                        );
                        while kk < cond_size {
                            let wk = *wt_row.add(kk);
                            tv[0] = wk.mul_add(*c0.add(kk), tv[0]);
                            tv[1] = wk.mul_add(*c1.add(kk), tv[1]);
                            tv[2] = wk.mul_add(*c2.add(kk), tv[2]);
                            tv[3] = wk.mul_add(*c3.add(kk), tv[3]);
                            kk += 1;
                        }
                        for j in 0..4 {
                            let p = dst.add((f + j) * ch + c);
                            *p = (*p).mul_add(sv[j], tv[j]);
                        }
                    } else {
                        for (j, &s) in sv.iter().enumerate() {
                            let p = dst.add((f + j) * ch + c);
                            *p *= s;
                        }
                    }
                    c += 1;
                }
                f += 4;
            }

            // Remaining frames (`nf % 4`).
            while f < nf {
                let cf = cond_ptr.add(f * cond_size);
                for c in 0..ch {
                    let ws_row = w_ptr.add(c * cond_size);
                    let mut a = vdupq_n_f32(0.0);
                    let mut k = 0usize;
                    while k + 4 <= cond_size {
                        a = vfmaq_f32(a, vld1q_f32(ws_row.add(k)), vld1q_f32(cf.add(k)));
                        k += 4;
                    }
                    let mut s = *b_ptr.add(c) + vaddvq_f32(a);
                    while k < cond_size {
                        s = (*ws_row.add(k)).mul_add(*cf.add(k), s);
                        k += 1;
                    }
                    let p = dst.add(f * ch + c);
                    if has_shift {
                        let wt_row = w_ptr.add((full_ch + c) * cond_size);
                        let mut b = vdupq_n_f32(0.0);
                        let mut kk = 0usize;
                        while kk + 4 <= cond_size {
                            b = vfmaq_f32(b, vld1q_f32(wt_row.add(kk)), vld1q_f32(cf.add(kk)));
                            kk += 4;
                        }
                        let mut t = *b_ptr.add(full_ch + c) + vaddvq_f32(b);
                        while kk < cond_size {
                            t = (*wt_row.add(kk)).mul_add(*cf.add(kk), t);
                            kk += 1;
                        }
                        *p = (*p).mul_add(s, t);
                    } else {
                        *p *= s;
                    }
                }
                f += 1;
            }
        }
    }
}
