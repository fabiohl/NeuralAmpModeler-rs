// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Optimized Softsign activation kernels.

use crate::arch::simd::*;
use crate::math::activations::kernel_macro::activation_simd_avx2;
#[cfg(nam_avx512)]
use crate::math::activations::kernel_macro::activation_simd_avx512;

/// Vector approximation of `Softsign(x) = x / (1 + |x|)` using AVX2.
///
/// Uses `_mm256_rcp_ps` with a Newton-Raphson iteration for ~24-bit precision.
///
/// # Safety
/// Requires AVX2 and FMA support.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn simd_softsign_avx2(x: __m256) -> __m256 {
    let one = _mm256_set1_ps(1.0);
    let two = _mm256_set1_ps(2.0);
    let sign_mask = _mm256_set1_ps(-0.0);
    let huge = _mm256_set1_ps(1.0e19);
    let max_val = _mm256_set1_ps(f32::MAX);
    // abs_x = x & 0x7FFFFFFF
    let abs_x = _mm256_andnot_ps(sign_mask, x);
    let den = _mm256_add_ps(one, abs_x);

    // Reciprocal with double Newton-Raphson (saturates f32)
    let mut res = _mm256_rcp_ps(den);
    res = _mm256_mul_ps(res, _mm256_fnmadd_ps(den, res, two));
    res = _mm256_mul_ps(res, _mm256_fnmadd_ps(den, res, two));

    let y = _mm256_mul_ps(x, res);
    // For finite |x| > 1e19, 1 + |x| loses 1.0 (or overflows to +inf near f32::MAX)
    // and rcp(den) can underflow/flush to 0 under FTZ/DAZ; exact softsign is copysign(1.0, x).
    let is_huge_finite = _mm256_and_ps(
        _mm256_cmp_ps(abs_x, huge, _CMP_GT_OQ),
        _mm256_cmp_ps(abs_x, max_val, _CMP_LE_OQ),
    );
    let signed_one = _mm256_or_ps(_mm256_and_ps(x, sign_mask), one);
    _mm256_blendv_ps(y, signed_one, is_huge_finite)
}

/// Vector approximation of `Softsign(x)` (Dual, 16 floats).
///
/// # Safety
/// Requires AVX2 and FMA support.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn simd_softsign_dual_avx2(x1: __m256, x2: __m256) -> (__m256, __m256) {
    let one = _mm256_set1_ps(1.0);
    let two = _mm256_set1_ps(2.0);
    let zero_minus = _mm256_set1_ps(-0.0);
    let huge = _mm256_set1_ps(1.0e19);
    let max_val = _mm256_set1_ps(f32::MAX);

    let abs_x1 = _mm256_andnot_ps(zero_minus, x1);
    let abs_x2 = _mm256_andnot_ps(zero_minus, x2);
    let den1 = _mm256_add_ps(one, abs_x1);
    let den2 = _mm256_add_ps(one, abs_x2);

    let mut res1 = _mm256_rcp_ps(den1);
    let mut res2 = _mm256_rcp_ps(den2);

    // 1st NR iteration
    res1 = _mm256_mul_ps(res1, _mm256_fnmadd_ps(den1, res1, two));
    res2 = _mm256_mul_ps(res2, _mm256_fnmadd_ps(den2, res2, two));
    // 2nd NR iteration: saturates f32 mantissa
    res1 = _mm256_mul_ps(res1, _mm256_fnmadd_ps(den1, res1, two));
    res2 = _mm256_mul_ps(res2, _mm256_fnmadd_ps(den2, res2, two));

    let y1 = _mm256_mul_ps(x1, res1);
    let y2 = _mm256_mul_ps(x2, res2);
    let huge1 = _mm256_and_ps(
        _mm256_cmp_ps(abs_x1, huge, _CMP_GT_OQ),
        _mm256_cmp_ps(abs_x1, max_val, _CMP_LE_OQ),
    );
    let huge2 = _mm256_and_ps(
        _mm256_cmp_ps(abs_x2, huge, _CMP_GT_OQ),
        _mm256_cmp_ps(abs_x2, max_val, _CMP_LE_OQ),
    );
    let signed_one1 = _mm256_or_ps(_mm256_and_ps(x1, zero_minus), one);
    let signed_one2 = _mm256_or_ps(_mm256_and_ps(x2, zero_minus), one);
    (
        _mm256_blendv_ps(y1, signed_one1, huge1),
        _mm256_blendv_ps(y2, signed_one2, huge2),
    )
}

/// Vector approximation of `Softsign(x) = x / (1 + |x|)` using AVX-512.
///
/// # Safety
/// Requires AVX-512F, AVX-512VL and AVX-512DQ support.
#[cfg(nam_avx512)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "avx512", target_arch = "x86_64"))))]
#[cfg_attr(
    target_arch = "x86_64",
    target_feature(enable = "avx512f,avx512vl,avx512dq")
)]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn simd_softsign_avx512(x: __m512) -> __m512 {
    let one = _mm512_set1_ps(1.0);
    let two = _mm512_set1_ps(2.0);
    let sign_mask = _mm512_set1_ps(-0.0);
    let huge = _mm512_set1_ps(1.0e19);
    let max_val = _mm512_set1_ps(f32::MAX);

    // _mm512_andnot_ps requires AVX-512DQ. With the feature enabled in context, the call is safe.
    let abs_x = _mm512_andnot_ps(sign_mask, x);
    let den = _mm512_add_ps(one, abs_x);

    // Reciprocal with double Newton-Raphson (saturates f32)
    let mut res = _mm512_rcp14_ps(den);
    res = _mm512_mul_ps(res, _mm512_fnmadd_ps(den, res, two));
    res = _mm512_mul_ps(res, _mm512_fnmadd_ps(den, res, two));

    let y = _mm512_mul_ps(x, res);
    let is_huge_finite = _mm512_cmp_ps_mask(abs_x, huge, _CMP_GT_OQ)
        & _mm512_cmp_ps_mask(abs_x, max_val, _CMP_LE_OQ);
    let signed_one = _mm512_or_ps(_mm512_and_ps(x, sign_mask), one);
    _mm512_mask_blend_ps(is_huge_finite, y, signed_one)
}

/// Applies Softsign activation to a slice of f32 using AVX2 optimization.
///
/// # Safety
/// Requires AVX2 and FMA support.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn softsign_slice_avx2(slice: &mut [f32]) {
    let mut i = 0;
    let len = slice.len();

    // SAFETY: `activation_simd_avx2!` runs the dual body while `i + 16 <= len`
    // (offsets `i`/`i + 8`) and the single body while `i + 8 <= len`, so every
    // 8-lane load/store stays within `slice`; `loadu`/`storeu` need no alignment.
    unsafe {
        activation_simd_avx2!(
            i,
            len,
            {
                let x1 = _mm256_loadu_ps(slice.as_ptr().add(i));
                let x2 = _mm256_loadu_ps(slice.as_ptr().add(i + 8));
                let (y1, y2) = simd_softsign_dual_avx2(x1, x2);
                _mm256_storeu_ps(slice.as_mut_ptr().add(i), y1);
                _mm256_storeu_ps(slice.as_mut_ptr().add(i + 8), y2);
            },
            {
                let x = _mm256_loadu_ps(slice.as_ptr().add(i));
                let y = simd_softsign_avx2(x);
                _mm256_storeu_ps(slice.as_mut_ptr().add(i), y);
            }
        );
    }

    for item in slice.iter_mut().skip(i) {
        *item /= 1.0 + item.abs();
    }
}

/// Applies Softsign activation to a slice of f32 using AVX-512 optimization.
///
/// # Safety
/// Requires AVX-512F, AVX-512VL and AVX-512DQ support.
#[cfg(nam_avx512)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "avx512", target_arch = "x86_64"))))]
#[cfg_attr(
    target_arch = "x86_64",
    target_feature(enable = "avx512f,avx512vl,avx512dq")
)]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn softsign_slice_avx512(slice: &mut [f32]) {
    let mut i = 0;
    let len = slice.len();

    // SAFETY: `activation_simd_avx512!` runs its body while `i + 16 <= len` (it
    // loads/stores only at offset `i`), so the 16-lane access stays within
    // `slice`; `loadu`/`storeu` need no alignment.
    unsafe {
        activation_simd_avx512!(i, len, {
            let x = _mm512_loadu_ps(slice.as_ptr().add(i));
            let y = simd_softsign_avx512(x);
            _mm512_storeu_ps(slice.as_mut_ptr().add(i), y);
        });
    }

    for item in slice.iter_mut().skip(i) {
        *item /= 1.0 + item.abs();
    }
}

/// Scalar version of `softsign` (x / (1 + |x|)).
#[inline(always)]
pub fn softsign(x: f32) -> f32 {
    x / (1.0 + x.abs())
}
