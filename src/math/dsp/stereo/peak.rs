// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! AVX2 and scalar stereo peak absolute value kernels.

use crate::arch::simd::*;

/// Computes the peak absolute value of both stereo channels via AVX2.
/// Returns `(max(|L_i|), max(|R_i|))`
///
/// The function body is safe; the `&[f32]` references guarantee slice validity
/// and the `_mm256_*` intrinsics are valid because AVX2 is always available at
/// the `x86-64-v3` baseline.
///
/// # Safety
///
/// Calling this function from code whose own codegen does not enable the
/// `avx2` target feature (via its own `#[target_feature]` attribute or
/// inlining) is an unsafe operation and requires an `unsafe` block.
#[inline]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub fn compute_peak_abs_stereo_avx2(left: &[f32], right: &[f32]) -> (f32, f32) {
    let len = core::cmp::min(left.len(), right.len());
    if len == 0 {
        return (0.0, 0.0);
    }

    let mut i = 0;
    let mut peak_l = 0.0f32;
    let mut peak_r = 0.0f32;

    // SAFETY: every raw-pointer access below is in-bounds of the valid
    // `left`/`right` slices (guarded by the `while i + 8 <= len` bounds); the
    // AVX2 instructions are enabled by this function's `#[target_feature]`
    // attribute, which the `x86-64-v3` baseline guarantees at runtime.
    unsafe {
        let mut max_l = _mm256_setzero_ps();
        let mut max_r = _mm256_setzero_ps();
        let sign_mask = _mm256_set1_ps(-0.0f32);

        while i + 8 <= len {
            let vl = _mm256_loadu_ps(left.as_ptr().add(i));
            let vr = _mm256_loadu_ps(right.as_ptr().add(i));
            let abs_l = _mm256_andnot_ps(sign_mask, vl);
            let abs_r = _mm256_andnot_ps(sign_mask, vr);
            // Operand order `(abs, max)` matches scalar `if abs > max { max = abs }`:
            // on x86 MAXPS returns the second operand when either is NaN, preserving
            // the running finite peak instead of letting a later lane erase it.
            max_l = _mm256_max_ps(abs_l, max_l);
            max_r = _mm256_max_ps(abs_r, max_r);
            i += 8;
        }

        // Horizontal max for left channel
        let hi_l = _mm256_extractf128_ps(max_l, 1);
        let lo_l = _mm256_castps256_ps128(max_l);
        let m128_l = _mm_max_ps(lo_l, hi_l);
        let shuf_l = _mm_shuffle_ps(m128_l, m128_l, 0xEE);
        let m64_l = _mm_max_ps(m128_l, shuf_l);
        let shuf2_l = _mm_shuffle_ps(m64_l, m64_l, 0x55);
        let m32_l = _mm_max_ps(m64_l, shuf2_l);
        _mm_store_ss(&mut peak_l, m32_l);

        // Horizontal max for right channel
        let hi_r = _mm256_extractf128_ps(max_r, 1);
        let lo_r = _mm256_castps256_ps128(max_r);
        let m128_r = _mm_max_ps(lo_r, hi_r);
        let shuf_r = _mm_shuffle_ps(m128_r, m128_r, 0xEE);
        let m64_r = _mm_max_ps(m128_r, shuf_r);
        let shuf2_r = _mm_shuffle_ps(m64_r, m64_r, 0x55);
        let m32_r = _mm_max_ps(m64_r, shuf2_r);
        _mm_store_ss(&mut peak_r, m32_r);
    }

    while i < len {
        let al = left[i].abs();
        let ar = right[i].abs();
        if al > peak_l {
            peak_l = al;
        }
        if ar > peak_r {
            peak_r = ar;
        }
        i += 1;
    }

    (peak_l, peak_r)
}

/// Computes the peak absolute value of both stereo channels via AVX-512.
///
/// The function body is safe (and only compiled with the opt-in `avx512`
/// feature); the `&[f32]` references guarantee slice validity, and the
/// `_mm512_*` intrinsics are only valid because AVX-512F is verified by the
/// SIMD dispatch before this path is reachable.
///
/// # Safety
///
/// Calling this function from code whose own codegen does not enable the
/// `avx512f` target feature (via its own `#[target_feature]` attribute or
/// inlining) is an unsafe operation and requires an `unsafe` block; the caller
/// must guarantee the CPU supports AVX-512F.
#[cfg(nam_avx512)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "avx512", target_arch = "x86_64"))))]
#[inline]
#[target_feature(enable = "avx512f")]
pub fn compute_peak_abs_stereo_avx512(left: &[f32], right: &[f32]) -> (f32, f32) {
    let len = core::cmp::min(left.len(), right.len());
    if len == 0 {
        return (0.0, 0.0);
    }

    let mut i = 0;

    // SAFETY: every raw-pointer access below is in-bounds of the valid
    // `left`/`right` slices (guarded by the `while i + 16 <= len` bounds);
    // AVX-512F is enabled by this function's `#[target_feature]` and verified
    // at dispatch time.
    let (mut peak_l, mut peak_r) = unsafe {
        let mut max_l = _mm512_setzero_ps();
        let mut max_r = _mm512_setzero_ps();
        let sign_mask = _mm512_set1_ps(-0.0f32);

        while i + 16 <= len {
            let vl = _mm512_loadu_ps(left.as_ptr().add(i));
            let vr = _mm512_loadu_ps(right.as_ptr().add(i));
            let abs_l = _mm512_andnot_ps(sign_mask, vl);
            let abs_r = _mm512_andnot_ps(sign_mask, vr);
            // Operand order `(abs, max)` preserves the running finite peak on NaN lanes.
            max_l = _mm512_max_ps(abs_l, max_l);
            max_r = _mm512_max_ps(abs_r, max_r);
            i += 16;
        }

        (_mm512_reduce_max_ps(max_l), _mm512_reduce_max_ps(max_r))
    };

    while i < len {
        let al = left[i].abs();
        let ar = right[i].abs();
        if al > peak_l {
            peak_l = al;
        }
        if ar > peak_r {
            peak_r = ar;
        }
        i += 1;
    }

    (peak_l, peak_r)
}
