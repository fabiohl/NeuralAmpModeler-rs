// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Feature-wise Linear Modulation (FiLM) module for the NAM A2 architecture.
//!
//! FiLM enables the model to adapt its behavior based on external
//! conditioning signals, applying per-channel scale and shift:
//!
//! `output[c] = input[c] * scale[c] + shift[c]`
//!
//! The `_cond_to_scale_shift` operation (C++ `NAM/film.h:28-85`) maps
//! the condition vector to per-channel scale+shift via a Conv1x1
//! implemented as a dense GEMV (matrix-vector multiply with AVX2 FMA).
//!
//! # RT-Safety
//! - The `scale_shift_buf` is pre-allocated in `load()` — zero allocation
//!   on the hot-path.
//! - The `apply_modulation` inner loop uses `chunks_exact_mut` with no
//!   internal branches.
//! - All SIMD operates on 64-byte aligned `AlignedVec` buffers.
//!
//! # Source of truth
//! - `NAM/film.h:28-85` (`_cond_to_scale_shift` via Conv1x1 / Dense)
//! - `NeuralAmpModelerCore/NAM/film.cpp` (per-channel modulation)

pub(crate) mod modulation;
pub use modulation::FiLMModulationError;

use crate::common::diagnostics::NamErrorCode;
use crate::math::common::AlignedVec;

#[cfg(any(not(target_arch = "aarch64"), test))]
use crate::arch::simd::*;

/// Configuration for a FiLM layer or operation.
///
/// Corresponds to the `_FiLMParams` struct in C++.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FiLMConfig {
    /// Whether FiLM is active at this location.
    pub active: bool,
    /// Whether to apply both scale and shift (true) or only scale (false).
    pub shift: bool,
    /// Number of groups for grouped convolution in the conditioning submodule.
    pub groups: u32,
}

impl Default for FiLMConfig {
    fn default() -> Self {
        Self {
            active: false,
            shift: true,
            groups: 1,
        }
    }
}

/// Concrete FiLM layer — `_cond_to_scale_shift` + per-channel modulation.
///
/// # Weight layout
/// Row-major `[out_rows][cond_size]` where:
/// - When `groups == 1`: `out_rows = channels * (shift ? 2 : 1)`.
///   First `channels` rows produce `scale`; next `channels` rows produce `shift`.
/// - When `groups > 1`: weights are partitioned into `groups` independent blocks,
///   each of size `out_per_group * (cond_size / groups)`.
///
/// The `scale_shift_buf` always has `channels * 2` elements — when `shift == false`
/// the second half remains zero so the modulation step stays branch-free.
#[derive(Clone)]
#[repr(align(64))]
pub struct FiLMLayer {
    /// FiLM configuration (active, shift, groups).
    pub config: FiLMConfig,
    /// Dimension of the conditioning vector.
    pub cond_size: usize,
    /// Number of feature channels to modulate.
    pub channels: usize,
    /// Row-major weight matrix for `_cond_to_scale_shift`.
    pub weights: AlignedVec<f32>,
    /// Bias vector, indexed by global output channel.
    pub bias: AlignedVec<f32>,
    /// Pre-allocated scratch buffer: `[scale[..channels], shift[..channels]]`.
    scale_shift_buf: AlignedVec<f32>,
    // Set only after a complete, validated host modulation update.
    precomputed_modulation: bool,
}

impl FiLMLayer {
    /// Returns the number of heap bytes owned by this FiLM modulation layer.
    ///
    /// Covers the modulation weight matrix, the bias vector and the
    /// pre-allocated scale/shift scratch buffer.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.weights.memory_bytes() + self.bias.memory_bytes() + self.scale_shift_buf.memory_bytes()
    }

    /// Allocates a FiLM layer with the given topology and copies in the weights.
    ///
    /// `weights` must hold at least `groups * out_per_group * cond_per_group`
    /// elements — the exact extent walked by [`FiLMLayer::process`] via
    /// `get_unchecked` (see `cond_to_scale_shift`). The constructor owns this
    /// invariant so the hot-path reader never depends on caller discipline
    /// (pattern: `A2HeadConv::new_with_kernel`).
    ///
    /// # Buffers
    /// `scale_shift_buf` is pre-allocated here — no heap traffic on the DSP
    /// hot-path.
    ///
    /// # Errors
    /// Returns [`NamErrorCode::InvalidModelTopology`] for `groups == 0`
    /// (division by zero in the grouped reader; defense-in-depth — the JSON
    /// parser already rejects it, but `FiLMConfig` is a plain public struct)
    /// and [`NamErrorCode::WeightCountMismatch`] when `weights` cannot cover
    /// the row layout above (count overflow included).
    pub fn load(
        config: FiLMConfig,
        cond_size: usize,
        channels: usize,
        weights: Vec<f32>,
        bias: Vec<f32>,
    ) -> Result<Self, NamErrorCode> {
        // Mirror of the `cond_to_scale_shift` row layout (truncated per-group
        // divisions included), so the check proves exactly what the hot-path
        // reads — no more, no less.
        let groups = config.groups as usize;
        if groups == 0 {
            return Err(NamErrorCode::InvalidModelTopology);
        }
        let cond_per_group = cond_size / groups;
        let out_rows = if config.shift {
            channels.checked_mul(2)
        } else {
            Some(channels)
        };
        let needed_rows = out_rows
            .map(|rows| rows / groups)
            .and_then(|rows| rows.checked_mul(cond_per_group))
            .and_then(|rows| rows.checked_mul(groups));
        let Some(needed_rows) = needed_rows else {
            return Err(NamErrorCode::WeightCountMismatch);
        };
        if weights.len() < needed_rows {
            return Err(NamErrorCode::WeightCountMismatch);
        }
        let expected_bias = if config.shift { channels * 2 } else { channels };
        let mut bias_padded = bias;
        if bias_padded.len() < expected_bias {
            bias_padded.resize(expected_bias, 0.0);
        }
        Ok(Self {
            config,
            cond_size,
            channels,
            weights: AlignedVec::from_vec(weights)?,
            bias: AlignedVec::from_vec(bias_padded)?,
            scale_shift_buf: AlignedVec::new(channels * 2, 0.0f32)?,
            precomputed_modulation: false,
        })
    }

    /// Processes FiLM modulation over the input buffer.
    ///
    /// 1. `_cond_to_scale_shift`: maps `condition` → `scale[..channels]` +
    ///    `shift[..channels]` via a dense GEMV with AVX2 FMA.
    /// 2. Per-channel modulation: `input[c] = input[c] * scale[c] + shift[c]`.
    ///
    /// With [`Self::set_precomputed_modulation`] active, step 1 is skipped and
    /// the installed scale/shift vectors are reused across samples and blocks.
    ///
    /// # Safety
    /// `condition.len()` must be ≥ `self.cond_size`.
    /// `input.len()` may be ≤ `self.channels` (e.g. activation_post_film on
    /// bottleneck-sized slice when bottleneck < channels).
    /// The CPU must support the crate's architecture baseline: x86-64-v3
    /// (AVX2+FMA) or aarch64 NEON. `.cargo/config.toml` targets x86-64-v3 on
    /// x86, but this method does not runtime-check the host ISA.
    ///
    /// `#[inline]` (relaxed, LLVM-decided) rather than `#[inline(always)]`:
    /// `process_frame_dyn` calls this up to 8× per frame for the grouped-FiLM
    /// A2 topologies, and force-inlining the full `cond_to_scale_shift` +
    /// `apply_modulation` body at every site bloats the per-frame kernel past
    /// the µop-cache, regressing the end-to-end A2-Dynamic FiLM benches by
    /// ~30-45% (measured). The relaxed hint lets LLVM inline where hot and
    /// keep a single out-of-line body where the aggregate call count dominates.
    #[inline]
    pub unsafe fn process(&mut self, input: &mut [f32], condition: &[f32]) {
        debug_assert!(
            condition.len() >= self.cond_size,
            "FiLM process: condition slice length ({}) must be >= cond_size ({})",
            condition.len(),
            self.cond_size
        );
        if !self.precomputed_modulation {
            // SAFETY: `condition.len() >= self.cond_size` is the caller contract
            // above; `cond_to_scale_shift` only reads `cond_size` lanes of
            // `condition` and stays within the `weights`/`bias` buffers whose
            // extents were validated by `load()`. ISA: the x86 build requires a
            // CPU compatible with x86-64-v3 (AVX2+FMA); aarch64 uses baseline
            // NEON. The call does not check runtime CPU support.
            unsafe { self.cond_to_scale_shift(condition) };
        }
        // SAFETY: `apply_modulation` restricts its work to
        // `input.len().min(channels)` and reads only `scale_shift_buf`, which is
        // sized to `channels * 2` at `load()`; it is sound for any `input` slice.
        // ISA: its `_mm256_*` intrinsics are covered by the same x86-64-v3
        // baseline / aarch64 NEON lowering described above.
        unsafe { self.apply_modulation(input) };
    }

    // ── _cond_to_scale_shift ──────────────────────────────────────────

    #[inline(always)]
    unsafe fn cond_to_scale_shift(&mut self, condition: &[f32]) {
        debug_assert!(
            condition.len() >= self.cond_size,
            "FiLM cond_to_scale_shift: condition slice length ({}) must be >= cond_size ({})",
            condition.len(),
            self.cond_size
        );
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is baseline on aarch64 and `cond_to_scale_shift_neon`
            // mirrors the exact same group/row layout validated in `load()`.
            unsafe {
                self.cond_to_scale_shift_neon(condition);
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let g = self.config.groups as usize;
            let cond_per_group = self.cond_size / g;
            let out_per_group = if self.config.shift {
                self.channels * 2 / g
            } else {
                self.channels / g
            };

            if cond_per_group == 1 {
                for grp in 0..g {
                    let base = grp * out_per_group;
                    // SAFETY: `load()` guarantees `weights` covers `g * out_per_group`
                    // rows of one tap, `bias` covers `out_rows >= base + out_per_group`,
                    // `scale_shift_buf` covers `2 * channels >= out_rows`, and
                    // `condition` covers `g` taps (`cond_size >= g` since `cond_per_group == 1`).
                    unsafe {
                        fma_rows_avx2(
                            self.weights.as_ptr().add(base),
                            self.bias.as_ptr().add(base),
                            *condition.get_unchecked(grp),
                            self.scale_shift_buf.as_mut_ptr().add(base),
                            out_per_group,
                        );
                    }
                }
            } else {
                for grp in 0..g {
                    // SAFETY: `process` requires `condition.len() >= cond_size` and
                    // `grp < g`, so `grp * cond_per_group .. (grp + 1) * cond_per_group`
                    // lies within `cond_size` (truncated `cond_per_group` keeps the
                    // upper bound ≤ `cond_size`).
                    let cond_slice = unsafe {
                        condition.get_unchecked(grp * cond_per_group..(grp + 1) * cond_per_group)
                    };
                    let w_offset = grp * out_per_group * cond_per_group;

                    for row in 0..out_per_group {
                        // Conv1x1 groups partition all output rows; scale/shift are
                        // split only after projection, not within each group.
                        let global_out = grp * out_per_group + row;

                        // SAFETY: `load()` sizes `bias` to at least `channels` (or
                        // `2 * channels` when shifting) and `global_out < out_rows`, so
                        // this read is in bounds.
                        let mut sum = unsafe { *self.bias.get_unchecked(global_out) };
                        let w_start = w_offset + row * cond_per_group;
                        // SAFETY: `load()` guarantees `weights.len() >= groups *
                        // out_per_group * cond_per_group` (same truncated-division
                        // layout), so `w_start + cond_per_group` ≤ that extent for
                        // every `grp < g`, `row < out_per_group`.
                        let w_row = unsafe {
                            self.weights
                                .get_unchecked(w_start..w_start + cond_per_group)
                        };
                        // SAFETY: `cond_slice` and `w_row` both hold `cond_per_group`
                        // elements. Short taps use masked AVX2 lanes (no tail reads past
                        // the slice); long taps use the bit-pinned `dot_product_avx2`.
                        sum += unsafe {
                            if cond_per_group < 8 {
                                dot_masked_avx2(w_row, cond_slice)
                            } else {
                                dot_product_avx2(w_row, cond_slice)
                            }
                        };
                        // SAFETY: `scale_shift_buf` always has `channels * 2` elements
                        // and `global_out < out_rows <= 2 * channels`.
                        unsafe { *self.scale_shift_buf.get_unchecked_mut(global_out) = sum };
                    }
                }
            }

            if !self.config.shift {
                for c in self.channels..self.channels * 2 {
                    // SAFETY: `scale_shift_buf` has `channels * 2` elements, so
                    // `c < channels * 2` is in bounds.
                    unsafe { *self.scale_shift_buf.get_unchecked_mut(c) = 0.0 };
                }
            }
        }
    }

    /// Native AArch64 NEON `_cond_to_scale_shift`: computes 4 output rows at a
    /// time sharing condition loads, with vectorized pairwise reduction.
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn cond_to_scale_shift_neon(&mut self, condition: &[f32]) {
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

    // ── Per-channel modulation ────────────────────────────────────────

    /// `input[c] *= scale[c]; input[c] += shift[c]` — AVX2 8-wide on x86-64, NEON 4-wide on aarch64.
    ///
    /// Uses [`as_chunks_mut`](core::slice::slice::as_chunks_mut) for the SIMD
    /// block, yielding fixed-width chunks with compile-time guaranteed width.
    /// The remainder tail uses safe indexing — bounds are guaranteed by the
    /// chunk decomposition.
    #[inline(always)]
    unsafe fn apply_modulation(&mut self, input: &mut [f32]) {
        let scale = &self.scale_shift_buf[..self.channels];
        let shift = &self.scale_shift_buf[self.channels..self.channels * 2];
        let limit = input.len().min(self.channels);

        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::{vfmaq_f32, vld1q_f32, vst1q_f32};
            let (in_chunks, in_rem) = input[..limit].as_chunks_mut::<4>();
            let (scale_chunks, _) = scale[..limit].as_chunks::<4>();
            let (shift_chunks, _) = shift[..limit].as_chunks::<4>();
            for i in 0..in_chunks.len() {
                // SAFETY: `in_chunks`, `scale_chunks`, and `shift_chunks` all hold
                // `limit / 4` initialized 4-f32 chunks; NEON is baseline on aarch64.
                unsafe {
                    let v_in = vld1q_f32(in_chunks[i].as_ptr());
                    let v_scale = vld1q_f32(scale_chunks[i].as_ptr());
                    let v_shift = vld1q_f32(shift_chunks[i].as_ptr());
                    vst1q_f32(in_chunks[i].as_mut_ptr(), vfmaq_f32(v_shift, v_in, v_scale));
                }
            }
            let off = in_chunks.len() * 4;
            for c in 0..in_rem.len() {
                input[off + c] = input[off + c].mul_add(scale[off + c], shift[off + c]);
            }
        }

        #[cfg(not(target_arch = "aarch64"))]
        {
            let (in_chunks, in_rem) = input[..limit].as_chunks_mut::<8>();
            let (scale_chunks, _) = scale[..limit].as_chunks::<8>();
            let (shift_chunks, _) = shift[..limit].as_chunks::<8>();

            for i in 0..in_chunks.len() {
                // SAFETY: `in_chunks`, `scale_chunks`, and `shift_chunks` all have
                // `limit / 8` elements of exactly 8 f32 lanes, so each load reads 8
                // initialized values and the store targets the same 8-lane mutable
                // chunk. `loadu`/`storeu` accept unaligned addresses. ISA: callers must
                // use an x86-64-v3-compatible CPU (AVX2+FMA). This function does not
                // runtime-check CPU support.
                unsafe {
                    let v_in = _mm256_loadu_ps(in_chunks[i].as_ptr());
                    let v_scale = _mm256_loadu_ps(scale_chunks[i].as_ptr());
                    let v_shift = _mm256_loadu_ps(shift_chunks[i].as_ptr());
                    _mm256_storeu_ps(
                        in_chunks[i].as_mut_ptr(),
                        _mm256_fmadd_ps(v_in, v_scale, v_shift),
                    );
                }
            }

            let off = in_chunks.len() * 8;
            let rem = in_rem.len();
            if rem > 0 {
                // SAFETY: `off + rem == limit <= min(input.len(), channels)`, and `scale` /
                // `shift` cover `channels` lanes. The masked loads/store touch only the
                // first `rem` lanes, so no lane past `limit` is read or written.
                unsafe {
                    let mask = tail_mask_avx2(rem);
                    let dst = input.as_mut_ptr().add(off);
                    let v_in = _mm256_maskload_ps(dst, mask);
                    let v_scale = _mm256_maskload_ps(scale.as_ptr().add(off), mask);
                    let v_shift = _mm256_maskload_ps(shift.as_ptr().add(off), mask);
                    _mm256_maskstore_ps(dst, mask, _mm256_fmadd_ps(v_in, v_scale, v_shift));
                }
            }
        }
    }

    /// Chunk-batched x86-64-v3 (AVX2+FMA) FiLM application over `nf` contiguous frames
    /// of width `ch` (`data[..nf * ch]`); x86 counterpart of [`Self::process_block_neon`].
    ///
    /// - Host-precomputed modulation: scale/shift are loaded into YMM registers once per
    ///   8-channel chunk and reused across all `nf` frames; `scale_shift_buf` is not mutated.
    /// - Live `groups == 1 && cond_size == 1`: projection and modulation are fused per
    ///   frame in registers, with no `scale_shift_buf` traffic.
    /// - Other live shapes: per-frame `cond_to_scale_shift` followed by `apply_modulation`.
    ///
    /// # Safety
    /// The CPU must support AVX2+FMA (x86-64-v3); `#[target_feature]` does not check it.
    /// Slice lengths are validated fail-closed before raw pointer access.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn process_block_avx2(
        &mut self,
        data: &mut [f32],
        cond_buf: &[f32],
        nf: usize,
        ch: usize,
    ) {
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
            // SAFETY: `total == nf * ch <= data.len()`, `ch <= self.channels`, and
            // `scale_shift_buf` covers `2 * channels`, so every scale/shift/frame access
            // stays in bounds.
            unsafe {
                modulate_precomputed_avx2(data.as_mut_ptr(), nf, ch, scale, shift);
            }
            return;
        }

        let cond_size = self.cond_size;
        match nf.checked_mul(cond_size) {
            Some(n) if n <= cond_buf.len() => {}
            _ => return,
        }

        let out_rows = if self.config.shift {
            self.channels.checked_mul(2)
        } else {
            Some(self.channels)
        };
        if let Some(out_rows) = out_rows
            && self.config.groups == 1
            && cond_size == 1
            && self.weights.len() >= out_rows
            && self.bias.len() >= out_rows
        {
            // SAFETY: `nf <= cond_buf.len()` (`cond_size == 1`), `data` covers `nf * ch`,
            // `weights`/`bias` cover `out_rows`, and `ch <= self.channels`.
            unsafe {
                self.process_block_live_cond1_avx2(data.as_mut_ptr(), cond_buf.as_ptr(), nf, ch);
            }
            return;
        }

        for (f, frame) in data[..total].chunks_exact_mut(ch).enumerate() {
            let cond_slice = &cond_buf[f * cond_size..(f + 1) * cond_size];
            // SAFETY: `cond_slice` has length `self.cond_size` and `frame` has length `ch <= self.channels`.
            unsafe {
                self.cond_to_scale_shift(cond_slice);
                self.apply_modulation(frame);
            }
        }
    }
}

/// Applies one FiLM stage over a contiguous `[nf][ch]` block (`data[..nf * ch]`)
/// with the widest available block kernel for the target.
///
/// This is the single source of truth for "batch one FiLM slot across the whole
/// block": on `x86_64` it dispatches to [`FiLMLayer::process_block_avx2`], on
/// `aarch64` to [`FiLMLayer::process_block_neon`], and on any other target it
/// falls back to the per-frame [`FiLMLayer::process`] loop. All three are
/// bit-exact with one another, so callers never diverge per ISA. Every block
/// kernel validates its own slice lengths fail-closed.
///
/// # Safety
/// The CPU must provide the target's block-kernel ISA (`x86_64`: AVX2+FMA;
/// `aarch64`: NEON baseline). `data` must cover `nf * ch` values, `cond` must
/// hold `nf` frames of the layer's `cond_size` condition channels, and
/// `ch <= film.channels()`.
#[inline]
pub(crate) unsafe fn film_block_apply(
    film: &mut FiLMLayer,
    data: &mut [f32],
    cond: &[f32],
    nf: usize,
    ch: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: caller contract — AVX2+FMA target and validated lengths;
        // `process_block_avx2` re-checks slice extents fail-closed.
        unsafe { film.process_block_avx2(data, cond, nf, ch) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: caller contract — NEON baseline and validated lengths;
        // `process_block_neon` re-checks slice extents fail-closed.
        unsafe { film.process_block_neon(data, cond, nf, ch) };
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        for f in 0..nf {
            let cond_slice = &cond[f * film.cond_size..(f + 1) * film.cond_size];
            // SAFETY: caller contract — `cond` holds `nf` condition frames and
            // `data` covers `nf * ch` values with `ch <= film.channels`.
            unsafe { film.process(&mut data[f * ch..(f + 1) * ch], cond_slice) };
        }
    }
}

impl FiLMLayer {
    /// Fused live `cond_size == 1`, `groups == 1` x86-64-v3 kernel: per 8-channel chunk the
    /// scale/shift weights and biases stay in YMM registers while `nf` frames are modulated.
    ///
    /// # Safety
    /// AVX2+FMA must be available. `dst` covers `nf * ch` values (row stride `ch`),
    /// `cond_ptr` covers `nf` values, `weights`/`bias` cover `2 * channels` when shifting
    /// (`channels` otherwise), and `ch <= channels`.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn process_block_live_cond1_avx2(
        &self,
        dst: *mut f32,
        cond_ptr: *const f32,
        nf: usize,
        ch: usize,
    ) {
        let w_ptr = self.weights.as_ptr();
        let b_ptr = self.bias.as_ptr();
        let has_shift = self.config.shift;
        let full_ch = self.channels;

        // SAFETY: the caller's extents cover every weight, bias, condition, and frame
        // element accessed below (`full_ch + c < 2 * full_ch` only when `has_shift`).
        unsafe {
            let zero = _mm256_setzero_ps();
            let mut c = 0usize;
            while c + 8 <= ch {
                let ws = _mm256_loadu_ps(w_ptr.add(c));
                let bs = _mm256_loadu_ps(b_ptr.add(c));
                let (wt, bt) = if has_shift {
                    (
                        _mm256_loadu_ps(w_ptr.add(full_ch + c)),
                        _mm256_loadu_ps(b_ptr.add(full_ch + c)),
                    )
                } else {
                    (zero, zero)
                };
                for f in 0..nf {
                    let cv = _mm256_set1_ps(*cond_ptr.add(f));
                    let sc = _mm256_fmadd_ps(ws, cv, bs);
                    let sh = if has_shift {
                        _mm256_fmadd_ps(wt, cv, bt)
                    } else {
                        zero
                    };
                    let p = dst.add(f * ch + c);
                    _mm256_storeu_ps(p, _mm256_fmadd_ps(_mm256_loadu_ps(p), sc, sh));
                }
                c += 8;
            }
            while c < ch {
                let ws = *w_ptr.add(c);
                let bs = *b_ptr.add(c);
                let (wt, bt) = if has_shift {
                    (*w_ptr.add(full_ch + c), *b_ptr.add(full_ch + c))
                } else {
                    (0.0, 0.0)
                };
                for f in 0..nf {
                    let cv = *cond_ptr.add(f);
                    let sc = bs + ws * cv;
                    let sh = if has_shift { bt + wt * cv } else { 0.0 };
                    let p = dst.add(f * ch + c);
                    *p = *p * sc + sh;
                }
                c += 1;
            }
        }
    }
}

/// Applies `dst[f][c] = dst[f][c] * scale[c] + shift[c]` for `nf` frames of width `ch`,
/// holding each 8-channel scale/shift pair in YMM registers across all frames.
///
/// # Safety
/// AVX2+FMA must be available. `dst` covers `nf * ch` values (row stride `ch`), and
/// `scale`/`shift` each cover `ch` values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn modulate_precomputed_avx2(
    dst: *mut f32,
    nf: usize,
    ch: usize,
    scale: *const f32,
    shift: *const f32,
) {
    // SAFETY: the caller's extents cover every frame, scale and shift lane accessed below.
    unsafe {
        let mut c = 0usize;
        while c + 8 <= ch {
            let sc = _mm256_loadu_ps(scale.add(c));
            let sh = _mm256_loadu_ps(shift.add(c));
            for f in 0..nf {
                let p = dst.add(f * ch + c);
                _mm256_storeu_ps(p, _mm256_fmadd_ps(_mm256_loadu_ps(p), sc, sh));
            }
            c += 8;
        }
        while c < ch {
            let sc = *scale.add(c);
            let sh = *shift.add(c);
            for f in 0..nf {
                let p = dst.add(f * ch + c);
                *p = *p * sc + sh;
            }
            c += 1;
        }
    }
}

/// Lane mask selecting the first `n` (`1..=7`) f32 lanes of a YMM register.
///
/// # Safety
/// AVX2 must be available (x86-64-v3 build baseline).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn tail_mask_avx2(n: usize) -> __m256i {
    // SAFETY: register-only intrinsics; AVX2 is guaranteed by the build baseline.
    unsafe {
        _mm256_cmpgt_epi32(
            _mm256_set1_epi32(n as i32),
            _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
        )
    }
}

/// Horizontal sum of the 8 f32 lanes of a YMM register.
///
/// # Safety
/// AVX2 must be available (x86-64-v3 build baseline).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hsum256_avx2(v: __m256) -> f32 {
    // SAFETY: register-only intrinsics; AVX2 is guaranteed by the build baseline.
    unsafe {
        let s128 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let shuf = _mm_movehdup_ps(s128);
        let sums = _mm_add_ps(s128, shuf);
        _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(sums, sums)))
    }
}

/// Dot product of two equal-length slices shorter than 8 lanes, using one masked
/// AVX2 load per operand. Masked-off lanes are never read.
///
/// # Safety
/// AVX2+FMA must be available. `a.len() == b.len() < 8`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn dot_masked_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    if n == 0 {
        return 0.0;
    }
    debug_assert!(n < 8 && b.len() == n);
    // SAFETY: `n` is in `1..8`, so the mask selects only lanes `< n`, which lie inside
    // `a` and `b`; the masked loads do not touch the remaining lanes.
    unsafe {
        let mask = tail_mask_avx2(n);
        let prod = _mm256_mul_ps(
            _mm256_maskload_ps(a.as_ptr(), mask),
            _mm256_maskload_ps(b.as_ptr(), mask),
        );
        hsum256_avx2(prod)
    }
}

/// `out[i] = w[i] * c + b[i]` for `i < n`, 8 lanes per step with a masked tail.
/// Used by the single-tap (`cond_per_group == 1`) `_cond_to_scale_shift` path.
///
/// # Safety
/// AVX2+FMA must be available. `w`, `b`, and `out` must each be valid for `n` f32
/// lanes (reads from `w`/`b`, writes to `out`); `out` must not alias `w` or `b`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn fma_rows_avx2(w: *const f32, b: *const f32, c: f32, out: *mut f32, n: usize) {
    // SAFETY: caller contract above; every full-width access is at `i + 8 <= n` and the
    // tail uses a lane mask limited to `n - i` lanes.
    unsafe {
        let cv = _mm256_set1_ps(c);
        let mut i = 0usize;
        while i + 8 <= n {
            let v = _mm256_fmadd_ps(_mm256_loadu_ps(w.add(i)), cv, _mm256_loadu_ps(b.add(i)));
            _mm256_storeu_ps(out.add(i), v);
            i += 8;
        }
        let rem = n - i;
        if rem > 0 {
            let mask = tail_mask_avx2(rem);
            let v = _mm256_fmadd_ps(
                _mm256_maskload_ps(w.add(i), mask),
                cv,
                _mm256_maskload_ps(b.add(i), mask),
            );
            _mm256_maskstore_ps(out.add(i), mask, v);
        }
    }
}

// ── FilmBlock: mutable FiLM references for block-level dispatch ──────────

/// Bundle of mutable references to the 8 FiLM insertion points in an A2 layer.
///
/// Used by `layer_forward_ch{3,8}_block` to conditionally apply FiLM
/// at the correct positions in the signal chain without per-point parameter
/// explosion.
///
/// Callers must hoist presence tests out of per-frame loops: each `Option`
/// is fixed at load time, so `film.is_active(mask)` is evaluated once per
/// block and the per-frame path becomes a single predictable `u8` test
/// (see `layer_forward_ch8_block` / `layer_forward_ch3_block`). This keeps
/// the hot loop linear in the I-cache and avoids re-testing 8 pointers
/// per frame.
pub struct FilmBlock<'a> {
    /// FiLM before dilated convolution.
    pub conv_pre_film: Option<&'a mut FiLMLayer>,
    /// FiLM after dilated convolution.
    pub conv_post_film: Option<&'a mut FiLMLayer>,
    /// FiLM before input mixin (same insertion point as conv_post_film).
    pub input_mixin_pre_film: Option<&'a mut FiLMLayer>,
    /// FiLM after input mixin, before activation.
    pub input_mixin_post_film: Option<&'a mut FiLMLayer>,
    /// FiLM before activation (same insertion point as input_mixin_post_film).
    pub activation_pre_film: Option<&'a mut FiLMLayer>,
    /// FiLM after activation.
    pub activation_post_film: Option<&'a mut FiLMLayer>,
    /// FiLM after layer 1x1 residual.
    pub layer1x1_post_film: Option<&'a mut FiLMLayer>,
    /// FiLM after head 1x1 (reserved for future general A2 engine).
    pub head1x1_post_film: Option<&'a mut FiLMLayer>,
}

impl<'a> FilmBlock<'a> {
    /// Creates an empty `FilmBlock` with all fields set to `None`.
    /// Useful for tests and for the fast-path when no FiLM is active.
    pub fn empty() -> Self {
        Self {
            conv_pre_film: None,
            conv_post_film: None,
            input_mixin_pre_film: None,
            input_mixin_post_film: None,
            activation_pre_film: None,
            activation_post_film: None,
            layer1x1_post_film: None,
            head1x1_post_film: None,
        }
    }

    /// Pre-computed per-insertion-point presence mask for one block dispatch.
    ///
    /// Bit assignment (LSB-first): 0 = `conv_post`, 1 = `mixin_pre`,
    /// 2 = `mixin_post`, 3 = `act_pre`, 4 = `act_post`, 5 = `l1x1_post`.
    /// `conv_pre` is intentionally excluded: it runs once per layer in
    /// `layer_forward_dispatch`, before the block kernel is entered.
    ///
    /// The mask is a plain `u8` snapshot evaluated once per block, so the
    /// per-frame loops below test a single predictable integer instead of
    /// 5-6 `Option` discriminants. Bit-exact: presence is load-time fixed,
    /// no allocation, no behaviour change.
    #[inline(always)]
    pub fn active_mask(&self) -> u8 {
        (self.conv_post_film.is_some() as u8)
            | ((self.input_mixin_pre_film.is_some() as u8) << 1)
            | ((self.input_mixin_post_film.is_some() as u8) << 2)
            | ((self.activation_pre_film.is_some() as u8) << 3)
            | ((self.activation_post_film.is_some() as u8) << 4)
            | ((self.layer1x1_post_film.is_some() as u8) << 5)
    }
}

impl super::layer::A2Layer {
    /// Returns a [`FilmBlock`] with mutable references to all 8 FiLM insertion points.
    #[inline]
    pub fn film_block(&mut self) -> FilmBlock<'_> {
        FilmBlock {
            conv_pre_film: self.conv_pre_film.as_mut(),
            conv_post_film: self.conv_post_film.as_mut(),
            input_mixin_pre_film: self.input_mixin_pre_film.as_mut(),
            input_mixin_post_film: self.input_mixin_post_film.as_mut(),
            activation_pre_film: self.activation_pre_film.as_mut(),
            activation_post_film: self.activation_post_film.as_mut(),
            layer1x1_post_film: self.layer1x1_post_film.as_mut(),
            head1x1_post_film: self.head1x1_post_film.as_mut(),
        }
    }
}

// ── AVX2 dot product ───────────────────────────────────────────────────

/// Dot product `sum(a[i] * b[i])` — AVX2+FMA, 8-wide.
///
/// Uses dual accumulator and horizontal reduction matching the
/// `convolve_mono_avx2` pattern.
// KEEP IN SYNC WITH: `src/math/gemm/dot_basic.rs::dot_product_avx2`
//
// Architectural Rationale for Duplication (F-PERF-34):
// - FiLM operates on condition vectors where `cond_per_group` is small (typically 1..8).
// - This specialized kernel uses 2 accumulators (16-wide unroll), naive scalar tail,
//   and `#[inline(always)]` to inline directly into `FiLMLayer::process` without register
//   spilling or call overhead.
// - In contrast, `gemm::dot_basic::dot_product_avx2` targets large GEMM matrices,
//   employing 4 accumulators (32-wide unroll) and Kahan compensated summation in the tail.
// - Parity is verified in `film_test.rs::test_dot_product_avx2_identity_with_gemm`.
/// # Safety
/// `a` and `b` must have equal lengths (the routine reads the full slices),
/// and the CPU must support the crate's x86-64-v3 baseline (AVX2+FMA) or the
/// aarch64 NEON baseline. `.cargo/config.toml` selects x86-64-v3; this function
/// performs no runtime CPU check.
#[cfg(any(not(target_arch = "aarch64"), test))]
#[inline(always)]
unsafe fn dot_product_avx2(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len();

    // Tiny-vector fast path: for `len < 8` the AVX2 loops never execute and the
    // horizontal reduction below would sum two zero vectors (a pure-waste fixed
    // cost paid on every grouped-FiLM row). A direct left-to-right scalar
    // accumulation is bit-identical: the reduction of the zero accumulators is
    // exactly `+0.0`, and `0.0 + x == x` for every finite `x` (including `-0.0`
    // products, which normalize to `+0.0` — the same value the reduction yields).
    if len < 8 {
        let mut out = 0.0f32;
        let mut i = 0;
        while i < len {
            // SAFETY: `i < len == a.len()` and callers pass `b` with
            // `b.len() == a.len()`, so both unchecked reads are in bounds.
            out += unsafe { *a.get_unchecked(i) * *b.get_unchecked(i) };
            i += 1;
        }
        return out;
    }

    // SAFETY: the caller's documented x86-64-v3 (AVX2+FMA) / aarch64 NEON
    // precondition guarantees the ISA; this initializes a register only.
    let mut sum0 = unsafe { _mm256_setzero_ps() };
    // SAFETY: same documented ISA precondition; this initializes a register only.
    let mut sum1 = unsafe { _mm256_setzero_ps() };
    let mut i = 0;

    while i + 16 <= len {
        // SAFETY: `i + 16 <= len`, so `i` and `i + 8` are each valid for an
        // 8-f32 unaligned load from both `a` and `b` (equal lengths). ISA:
        // caller must provide x86-64-v3 (AVX2+FMA) or aarch64 NEON; no runtime
        // ISA check is performed here.
        unsafe {
            let ha0 = _mm256_loadu_ps(a.as_ptr().add(i));
            let hb0 = _mm256_loadu_ps(b.as_ptr().add(i));
            sum0 = _mm256_fmadd_ps(ha0, hb0, sum0);

            let ha1 = _mm256_loadu_ps(a.as_ptr().add(i + 8));
            let hb1 = _mm256_loadu_ps(b.as_ptr().add(i + 8));
            sum1 = _mm256_fmadd_ps(ha1, hb1, sum1);
        }

        i += 16;
    }

    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`, so an 8-f32 unaligned load from both `a` and
        // `b` (equal lengths) stays in bounds. ISA: caller must provide
        // x86-64-v3 (AVX2+FMA) or aarch64 NEON; no runtime check is performed.
        unsafe {
            let ha = _mm256_loadu_ps(a.as_ptr().add(i));
            let hb = _mm256_loadu_ps(b.as_ptr().add(i));
            sum0 = _mm256_fmadd_ps(ha, hb, sum0);
        }
        i += 8;
    }

    // SAFETY: the documented x86-64-v3 (AVX2+FMA) / aarch64 NEON precondition
    // guarantees the ISA; this only adds register values and accesses no memory.
    let sum = unsafe { _mm256_add_ps(sum0, sum1) };
    // SAFETY: same documented ISA precondition; this extracts a register lane
    // and accesses no memory.
    let hi128 = unsafe { _mm256_extractf128_ps(sum, 1) };
    // SAFETY: same documented ISA precondition; this is a register-only cast.
    let lo128 = unsafe { _mm256_castps256_ps128(sum) };
    // SAFETY: same documented ISA precondition; this only adds register values.
    let s128 = unsafe { _mm_add_ps(lo128, hi128) };
    // SAFETY: same documented ISA precondition; this shuffles a register only.
    let shuf = unsafe { _mm_movehdup_ps(s128) };
    // SAFETY: same documented ISA precondition; this only adds register values.
    let sums = unsafe { _mm_add_ps(s128, shuf) };
    // SAFETY: same documented ISA precondition; this shuffles register lanes only.
    let shuf2 = unsafe { _mm_movehl_ps(sums, sums) };
    // SAFETY: same documented ISA precondition; this only adds register values.
    let r = unsafe { _mm_add_ss(sums, shuf2) };
    // SAFETY: same documented ISA precondition; this extracts a scalar from a register.
    let mut out = unsafe { _mm_cvtss_f32(r) };

    while i < len {
        // SAFETY: `i < len == a.len()` and `b.len() == a.len()`, so both
        // unchecked tail reads are in bounds.
        out += unsafe { *a.get_unchecked(i) * *b.get_unchecked(i) };
        i += 1;
    }

    out
}

#[cfg(test)]
#[path = "film_test.rs"]
mod tests;
