// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use super::FiLMLayer;
use crate::arch::simd::*;

impl FiLMLayer {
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
pub(super) unsafe fn tail_mask_avx2(n: usize) -> __m256i {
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
pub(super) unsafe fn dot_masked_avx2(a: &[f32], b: &[f32]) -> f32 {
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
pub(super) unsafe fn fma_rows_avx2(w: *const f32, b: *const f32, c: f32, out: *mut f32, n: usize) {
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
pub(super) unsafe fn dot_product_avx2(a: &[f32], b: &[f32]) -> f32 {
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
