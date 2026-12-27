// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Polynomial Sigmoid activation kernels (f32 native weights + degree-6 Taylor exp), AVX2/FMA.
//!
//! Uses an exp-based formula with a degree-6 Taylor minimax polynomial
//! and integer range-reduction (`k = round(x·log₂e)`, `r = x − k·ln 2`).
//!
//! ```text
//! σ(x) = 1 / (1 + e⁻ˣ)
//! ```
//!
//! - Max absolute error (sigmoid): ≤ 2.1e-7 vs `f32::exp` reference on [-20, 20].
//! - Throughput (sigmoid): ~17 SIMD ops (1 exp + 1 div + add + clamp).
//!
//! Coefficients in `crate::math::constants` (`POLY_*`).

#[cfg(nam_avx512)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "avx512", target_arch = "x86_64"))))]
pub use super::high_fidelity_avx512::*;
use crate::arch::simd::*;
use crate::math::constants::*;

// ══════════════════════════════════════════════════════════════════════════════
// Internal — polynomial SIMD exp kernel (degree-6 Taylor, range reduction)
// ══════════════════════════════════════════════════════════════════════════════

/// Native AArch64 NEON 4-wide degree-6 Taylor `exp(x)` with integer range
/// reduction `x = k·ln2 + r`.
///
/// # Safety
/// Caller must run on aarch64 (baseline NEON). Input must be clamped to
/// `[-20, 20]` to avoid exponent overflow.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn simd_exp_poly_neon(
    x: core::arch::aarch64::float32x4_t,
) -> core::arch::aarch64::float32x4_t {
    use core::arch::aarch64::{
        vaddq_f32, vaddq_s32, vcvtq_s32_f32, vdupq_n_f32, vdupq_n_s32, vfmaq_f32, vfmsq_f32,
        vmulq_f32, vreinterpretq_f32_s32, vrndnq_f32, vshlq_n_s32,
    };

    let log2e = vdupq_n_f32(POLY_LOG2_E);
    let ln2 = vdupq_n_f32(POLY_LN2);
    let c6 = vdupq_n_f32(POLY_EXP_C6);
    let c5 = vdupq_n_f32(POLY_EXP_C5);
    let c4 = vdupq_n_f32(POLY_EXP_C4);
    let c3 = vdupq_n_f32(POLY_EXP_C3);
    let c2 = vdupq_n_f32(POLY_EXP_C2);
    let one = vdupq_n_f32(1.0);
    let bias = vdupq_n_s32(127);

    let k_f = vrndnq_f32(vmulq_f32(x, log2e));
    let r = vfmsq_f32(x, k_f, ln2);

    // Estrin evaluation of degree-6 Taylor polynomial: halves serial FMA depth (3 vs 6).
    let r2 = vmulq_f32(r, r);
    let r4 = vmulq_f32(r2, r2);
    let p01 = vaddq_f32(one, r);
    let p23 = vfmaq_f32(c2, c3, r);
    let p45 = vfmaq_f32(c4, c5, r);
    let p0123 = vfmaq_f32(p01, p23, r2);
    let p456 = vfmaq_f32(p45, c6, r2);
    let p = vfmaq_f32(p0123, p456, r4);

    let k_i = vcvtq_s32_f32(k_f);
    let exp_bits = vshlq_n_s32::<23>(vaddq_s32(k_i, bias));
    let scale = vreinterpretq_f32_s32(exp_bits);
    vmulq_f32(p, scale)
}

/// Native AArch64 NEON 4-wide polynomial `sigmoid(x) = 1 / (1 + e⁻ˣ)`.
///
/// Uses native `fmin`/`fmax` clamps (NaN-propagating, matching x86 `minps`/`maxps`)
/// and pipelined `vrecpeq_f32` + 2 Newton-Raphson steps (`vrecpsq_f32` + `vmulq_f32`)
/// to avoid Cortex-A72's non-pipelined `fdiv.4s` stall while saturating the 24-bit
/// f32 mantissa (`<= 2.1e-7` max error on `[-20, 20]`).
///
/// # Safety
/// Caller must run on aarch64 (baseline NEON).
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn simd_sigmoid_poly_neon(
    x: core::arch::aarch64::float32x4_t,
) -> core::arch::aarch64::float32x4_t {
    use core::arch::aarch64::{
        vaddq_f32, vdupq_n_f32, vmaxq_f32, vminq_f32, vmulq_f32, vnegq_f32, vrecpeq_f32,
        vrecpsq_f32,
    };

    let clamp_lo = vdupq_n_f32(-POLY_ACTIVATION_CLAMP);
    let clamp_hi = vdupq_n_f32(POLY_ACTIVATION_CLAMP);
    let one = vdupq_n_f32(1.0);
    let zero = vdupq_n_f32(0.0);

    let x = vmaxq_f32(clamp_lo, vminq_f32(clamp_hi, x));
    // SAFETY: NEON is baseline on aarch64 and `x` is clamped to `[-20, 20]`.
    let exp_neg_x = unsafe { simd_exp_poly_neon(vnegq_f32(x)) };
    let den = vaddq_f32(one, exp_neg_x);

    let mut r = vrecpeq_f32(den);
    r = vmulq_f32(r, vrecpsq_f32(den, r));
    r = vmulq_f32(r, vrecpsq_f32(den, r));
    vmaxq_f32(zero, vminq_f32(one, r))
}

/// Polynomial `exp(x)` for `__m256` — degree-6 Taylor polynomial with integer
/// range reduction `x = k·ln2 + r`.
///
/// # Safety
/// The caller must guarantee AVX2 and FMA support.  Input clamped to
/// [-20, 20] to prevent overflow (`k ∈ [-29, 29]`, poses no int32 overflow).
#[cfg(not(target_arch = "aarch64"))]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn simd_exp_poly_avx2(x: __m256) -> __m256 {
    let log2e = _mm256_set1_ps(POLY_LOG2_E);
    let ln2 = _mm256_set1_ps(POLY_LN2);
    let c6 = _mm256_set1_ps(POLY_EXP_C6);
    let c5 = _mm256_set1_ps(POLY_EXP_C5);
    let c4 = _mm256_set1_ps(POLY_EXP_C4);
    let c3 = _mm256_set1_ps(POLY_EXP_C3);
    let c2 = _mm256_set1_ps(POLY_EXP_C2);
    let one = _mm256_set1_ps(1.0f32);
    let bias = _mm256_set1_epi32(127);

    let k_f = _mm256_round_ps(
        _mm256_mul_ps(x, log2e),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
    );
    let r = _mm256_fnmadd_ps(k_f, ln2, x);

    let p = _mm256_fmadd_ps(c6, r, c5);
    let p = _mm256_fmadd_ps(p, r, c4);
    let p = _mm256_fmadd_ps(p, r, c3);
    let p = _mm256_fmadd_ps(p, r, c2);
    let p = _mm256_fmadd_ps(p, r, one);
    let p = _mm256_fmadd_ps(p, r, one);

    let k_i = _mm256_cvtps_epi32(k_f);
    let exp_bits = _mm256_slli_epi32(_mm256_add_epi32(k_i, bias), 23);
    let scale = _mm256_castsi256_ps(exp_bits);
    _mm256_mul_ps(p, scale)
}

// ══════════════════════════════════════════════════════════════════════════════
// Public — polynomial Sigmoid kernels
// ══════════════════════════════════════════════════════════════════════════════

/// Polynomial `sigmoid(x)` for `__m256` — exp-based, branchless (AVX2/FMA).
///
/// Formula: `σ(x) = 1 / (1 + e⁻ˣ)`.
/// Input clamped to [-20, 20] for overflow safety, output clamped to [0, 1].
///
/// # Safety
/// The caller must guarantee AVX2 and FMA support.
#[inline]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn simd_sigmoid_poly_avx2(x: __m256) -> __m256 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { __m256(simd_sigmoid_poly_neon(x.0), simd_sigmoid_poly_neon(x.1)) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let clamp_lo = _mm256_set1_ps(-POLY_ACTIVATION_CLAMP);
        let clamp_hi = _mm256_set1_ps(POLY_ACTIVATION_CLAMP);
        let one = _mm256_set1_ps(1.0f32);
        let zero = _mm256_set1_ps(0.0f32);

        let x = _mm256_max_ps(clamp_lo, _mm256_min_ps(clamp_hi, x));
        let neg_x = _mm256_sub_ps(zero, x);
        // SAFETY: `simd_exp_poly_avx2` requires AVX2+FMA, guaranteed by this `unsafe
        // fn`'s `#[target_feature]` and caller contract.
        let exp_neg_x = unsafe { simd_exp_poly_avx2(neg_x) };
        let den = _mm256_add_ps(one, exp_neg_x);
        let sig = _mm256_div_ps(one, den);
        _mm256_max_ps(zero, _mm256_min_ps(one, sig))
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// Slice-level functions
// ══════════════════════════════════════════════════════════════════════════════

/// Applies polynomial Sigmoid activation to a slice of f32 using AVX2.
///
/// # Safety
/// Requires AVX2 and FMA support.
#[inline]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn sigmoid_poly_slice_avx2(slice: &mut [f32]) {
    let mut i = 0;
    let len = slice.len();

    while i + 8 <= len {
        // SAFETY: loop guard `i + 8 <= len`, so the 8-lane load/store at offset
        // `i` stays within `slice`; `loadu`/`storeu` need no alignment.
        unsafe {
            let x = _mm256_loadu_ps(slice.as_ptr().add(i));
            let y = simd_sigmoid_poly_avx2(x);
            _mm256_storeu_ps(slice.as_mut_ptr().add(i), y);
        }
        i += 8;
    }

    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{vld1q_f32, vst1q_f32};
        while i + 4 <= len {
            // SAFETY: loop guard `i + 4 <= len` keeps the 4-lane load/store in bounds.
            unsafe {
                let x = vld1q_f32(slice.as_ptr().add(i));
                let y = simd_sigmoid_poly_neon(x);
                vst1q_f32(slice.as_mut_ptr().add(i), y);
            }
            i += 4;
        }
    }

    for item in slice.iter_mut().skip(i) {
        *item = scalar_sigmoid_poly(*item);
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// Scalar polynomial sigmoid (degree-6 Taylor, range reduction)
// ══════════════════════════════════════════════════════════════════════════════

/// Scalar polynomial `exp(x)` — degree-6 Taylor polynomial with integer
/// range reduction `x = k·ln2 + r`.  Matches `simd_exp_poly_avx2` logic.
///
/// Input must be pre-clamped to [-POLY_ACTIVATION_CLAMP, POLY_ACTIVATION_CLAMP].
#[inline]
fn scalar_exp_poly_inner(x: f32) -> f32 {
    let k_f64 = (x as f64) * (POLY_LOG2_E as f64);
    let k = k_f64.round_ties_even() as f32;
    let r = (-k).mul_add(POLY_LN2, x);

    let p = POLY_EXP_C6.mul_add(r, POLY_EXP_C5);
    let p = p.mul_add(r, POLY_EXP_C4);
    let p = p.mul_add(r, POLY_EXP_C3);
    let p = p.mul_add(r, POLY_EXP_C2);
    let p = p.mul_add(r, 1.0);
    let p = p.mul_add(r, 1.0);

    let scale = f32::from_bits(((k as i32 + 127_i32) as u32) << 23);
    p * scale
}

/// Scalar polynomial `sigmoid(x)` — exp-based, using degree-6 Taylor.
/// Formula: `σ(x) = 1 / (1 + e⁻ˣ)`.
/// Max absolute error: ≤ 2.1e-7 vs `f32::exp` reference on [-20, 20].
#[inline]
pub fn scalar_sigmoid_poly(x: f32) -> f32 {
    let x = x.clamp(-POLY_ACTIVATION_CLAMP, POLY_ACTIVATION_CLAMP);
    let exp_neg_x = scalar_exp_poly_inner(-x);
    (1.0 / (1.0 + exp_neg_x)).clamp(0.0, 1.0)
}

#[cfg(test)]
#[path = "high_fidelity_test.rs"]
mod high_fidelity_test;
