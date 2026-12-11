// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
//! Fused kernels for LSTM gates (AVX2 and AVX-512).

use crate::arch::simd::*;
use crate::math::activations::ActivationPrecision;
use crate::math::activations::activation_precision;
#[cfg(not(target_arch = "aarch64"))]
use crate::math::activations::sigmoid::high_fidelity::simd_sigmoid_poly_avx2;
#[cfg(nam_avx512)]
use crate::math::activations::sigmoid::high_fidelity::simd_sigmoid_poly_avx512;
#[cfg(nam_avx512)]
use crate::math::activations::sigmoid::simd_sigmoid_avx512;
use crate::math::activations::sigmoid::{simd_sigmoid_avx2, simd_sigmoid_dual_avx2};
#[cfg(not(target_arch = "aarch64"))]
use crate::math::activations::tanh::high_fidelity::simd_tanh_poly_avx2;
#[cfg(nam_avx512)]
use crate::math::activations::tanh::high_fidelity::simd_tanh_poly_avx512;
use crate::math::activations::tanh::simd_tanh_avx2;
#[cfg(nam_avx512)]
use crate::math::activations::tanh::simd_tanh_avx512;

/// Fused kernel for LSTM gates (AVX2) — Standard (exact-grade) accuracy path.
/// Uses polynomial exp-based tanh/sigmoid approximations with Kahan
/// compensated summation for the cell state.
///
/// # Safety
/// Requires AVX2 and FMA support.
#[inline]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn fused_lstm_gates_avx2_hf(
    gf: __m256,
    gi: __m256,
    gg: __m256,
    go: __m256,
    cs: __m256,
    cs_err: __m256,
) -> (__m256, __m256, __m256) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe {
            let (c0, e0, h0) = fused_lstm_gates_neon_hf(gf.0, gi.0, gg.0, go.0, cs.0, cs_err.0);
            let (c1, e1, h1) = fused_lstm_gates_neon_hf(gf.1, gi.1, gg.1, go.1, cs.1, cs_err.1);
            (__m256(c0, c1), __m256(e0, e1), __m256(h0, h1))
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        // SAFETY: this `unsafe fn` is `#[target_feature]` and callers guarantee
        // AVX2+FMA, which also covers `simd_sigmoid_poly_avx2`.
        let sig_f = unsafe { simd_sigmoid_poly_avx2(gf) };
        // SAFETY: `simd_sigmoid_poly_avx2` needs the same AVX2+FMA support
        // guaranteed by this `unsafe fn`'s `#[target_feature]` and caller contract.
        let sig_i = unsafe { simd_sigmoid_poly_avx2(gi) };
        // SAFETY: `simd_sigmoid_poly_avx2` needs the same AVX2+FMA support
        // guaranteed by this `unsafe fn`'s `#[target_feature]` and caller contract.
        let sig_o = unsafe { simd_sigmoid_poly_avx2(go) };
        // SAFETY: `simd_tanh_poly_avx2` needs the same AVX2+FMA support guaranteed
        // by this `unsafe fn`'s `#[target_feature]` and caller contract.
        let tanh_g = unsafe { simd_tanh_poly_avx2(gg) };

        let (new_cs, new_cs_err) = {
            let f_cs = _mm256_mul_ps(sig_f, cs);
            let f_err = _mm256_mul_ps(sig_f, cs_err);
            let i_g = _mm256_mul_ps(sig_i, tanh_g);
            let y = _mm256_sub_ps(i_g, f_err);
            let new_cs = _mm256_add_ps(f_cs, y);
            let new_cs_err = _mm256_sub_ps(_mm256_sub_ps(new_cs, f_cs), y);
            (new_cs, new_cs_err)
        };

        // SAFETY: `simd_tanh_poly_avx2` and `_mm256_mul_ps` require AVX2+FMA, guaranteed
        // by this `unsafe fn`'s `#[target_feature]` and caller contract.
        let hidden = unsafe { _mm256_mul_ps(sig_o, simd_tanh_poly_avx2(new_cs)) };

        (new_cs, new_cs_err, hidden)
    }
}

/// Fused kernel for LSTM gates (AVX2) — Fast (production) accuracy path.
/// Uses Padé tanh + minimax sigmoid with interleaved dual-sigmoid and
/// Kahan compensated summation for the cell state.
///
/// # Safety
/// Requires AVX2 and FMA support.
#[inline]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn fused_lstm_gates_avx2_std(
    gf: __m256,
    gi: __m256,
    gg: __m256,
    go: __m256,
    cs: __m256,
    cs_err: __m256,
) -> (__m256, __m256, __m256) {
    // SAFETY: this `unsafe fn` is `#[target_feature]` (AVX2+FMA on x86_64, NEON on aarch64) and
    // callers guarantee AVX2+FMA, which also covers `simd_sigmoid_dual_avx2`.
    let (sig_f, sig_i) = unsafe { simd_sigmoid_dual_avx2(gf, gi) };
    // SAFETY: `simd_sigmoid_avx2` needs the same AVX2+FMA support guaranteed by
    // this `unsafe fn`'s `#[target_feature]` and caller contract.
    let sig_o = unsafe { simd_sigmoid_avx2(go) };
    // SAFETY: `simd_tanh_avx2` needs the same AVX2+FMA support guaranteed by
    // this `unsafe fn`'s `#[target_feature]` and caller contract.
    let tanh_g = unsafe { simd_tanh_avx2(gg) };

    let (new_cs, new_cs_err) = {
        let f_cs = _mm256_mul_ps(sig_f, cs);
        let f_err = _mm256_mul_ps(sig_f, cs_err);
        let i_g = _mm256_mul_ps(sig_i, tanh_g);
        let y = _mm256_sub_ps(i_g, f_err);
        let new_cs = _mm256_add_ps(f_cs, y);
        let new_cs_err = _mm256_sub_ps(_mm256_sub_ps(new_cs, f_cs), y);
        (new_cs, new_cs_err)
    };

    // SAFETY: `simd_tanh_avx2` and `_mm256_mul_ps` require AVX2+FMA, guaranteed
    // by this `unsafe fn`'s `#[target_feature]` (AVX2+FMA on x86_64, NEON on aarch64) and caller contract.
    let hidden = unsafe { _mm256_mul_ps(sig_o, simd_tanh_avx2(new_cs)) };

    (new_cs, new_cs_err, hidden)
}

/// Fused kernel for LSTM gates (AVX2).
/// Thin dispatch wrapper — prefer `_hf` / `_std` variants in hot paths.
///
/// # Safety
/// Requires AVX2 and FMA support.
#[inline]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn fused_lstm_gates_avx2(
    gf: __m256,
    gi: __m256,
    gg: __m256,
    go: __m256,
    cs: __m256,
    cs_err: __m256,
) -> (__m256, __m256, __m256) {
    if activation_precision() == ActivationPrecision::Standard {
        // SAFETY: `fused_lstm_gates_avx2_hf` requires AVX2+FMA, guaranteed by
        // this `unsafe fn`'s `#[target_feature]` (AVX2+FMA on x86_64, NEON on aarch64) and caller
        // contract.
        unsafe { fused_lstm_gates_avx2_hf(gf, gi, gg, go, cs, cs_err) }
    } else {
        // SAFETY: `fused_lstm_gates_avx2_std` requires the same AVX2+FMA support
        // guaranteed by this `unsafe fn`'s `#[target_feature]` and caller contract.
        unsafe { fused_lstm_gates_avx2_std(gf, gi, gg, go, cs, cs_err) }
    }
}

/// Fused kernel for LSTM gates (AVX-512) — Standard (exact-grade) accuracy path.
/// Uses polynomial exp-based tanh/sigmoid approximations with Kahan
/// compensated summation for the cell state.
///
/// # Safety
/// Requires AVX-512F and AVX-512VL support.
#[cfg(nam_avx512)]
#[cfg_attr(docsrs, doc(cfg(feature = "avx512")))]
#[inline]
#[target_feature(enable = "avx512f,avx512vl")]
pub unsafe fn fused_lstm_gates_avx512_hf(
    gf: __m512,
    gi: __m512,
    gg: __m512,
    go: __m512,
    cs: __m512,
    cs_err: __m512,
) -> (__m512, __m512, __m512) {
    // SAFETY: this `unsafe fn` is `#[target_feature(enable = "avx512f,avx512vl")]`
    // and callers guarantee AVX-512F/VL, which also covers
    // `simd_sigmoid_poly_avx512`.
    let sig_f = unsafe { simd_sigmoid_poly_avx512(gf) };
    // SAFETY: `simd_sigmoid_poly_avx512` needs the same AVX-512F/VL support
    // guaranteed by this `unsafe fn`'s `#[target_feature]` and caller contract.
    let sig_i = unsafe { simd_sigmoid_poly_avx512(gi) };
    // SAFETY: `simd_sigmoid_poly_avx512` needs the same AVX-512F/VL support
    // guaranteed by this `unsafe fn`'s `#[target_feature]` and caller contract.
    let sig_o = unsafe { simd_sigmoid_poly_avx512(go) };
    // SAFETY: `simd_tanh_poly_avx512` needs the same AVX-512F/VL support
    // guaranteed by this `unsafe fn`'s `#[target_feature]` and caller contract.
    let tanh_g = unsafe { simd_tanh_poly_avx512(gg) };

    let (new_cs, new_cs_err) = {
        let f_cs = _mm512_mul_ps(sig_f, cs);
        let f_err = _mm512_mul_ps(sig_f, cs_err);
        let i_g = _mm512_mul_ps(sig_i, tanh_g);
        let y = _mm512_sub_ps(i_g, f_err);
        let new_cs = _mm512_add_ps(f_cs, y);
        let new_cs_err = _mm512_sub_ps(_mm512_sub_ps(new_cs, f_cs), y);
        (new_cs, new_cs_err)
    };

    // SAFETY: `simd_tanh_poly_avx512` and `_mm512_mul_ps` require AVX-512F/VL,
    // guaranteed by this `unsafe fn`'s `#[target_feature(enable = "avx512f,avx512vl")]` and caller
    // contract.
    let hidden = unsafe { _mm512_mul_ps(sig_o, simd_tanh_poly_avx512(new_cs)) };

    (new_cs, new_cs_err, hidden)
}

/// Fused kernel for LSTM gates (AVX-512, research opt-in) — Fast accuracy path.
/// Uses Padé tanh + minimax sigmoid with Kahan compensated summation
/// for the cell state.
///
/// # Safety
/// Requires AVX-512F and AVX-512VL support.
#[cfg(nam_avx512)]
#[cfg_attr(docsrs, doc(cfg(feature = "avx512")))]
#[inline]
#[target_feature(enable = "avx512f,avx512vl")]
pub unsafe fn fused_lstm_gates_avx512_std(
    gf: __m512,
    gi: __m512,
    gg: __m512,
    go: __m512,
    cs: __m512,
    cs_err: __m512,
) -> (__m512, __m512, __m512) {
    // SAFETY: this `unsafe fn` is `#[target_feature(enable = "avx512f,avx512vl")]`
    // and callers guarantee AVX-512F/VL, which also covers `simd_sigmoid_avx512`.
    let sig_f = unsafe { simd_sigmoid_avx512(gf) };
    // SAFETY: `simd_sigmoid_avx512` needs the same AVX-512F/VL support
    // guaranteed by this `unsafe fn`'s `#[target_feature]` and caller contract.
    let sig_i = unsafe { simd_sigmoid_avx512(gi) };
    // SAFETY: `simd_sigmoid_avx512` needs the same AVX-512F/VL support
    // guaranteed by this `unsafe fn`'s `#[target_feature]` and caller contract.
    let sig_o = unsafe { simd_sigmoid_avx512(go) };
    // SAFETY: `simd_tanh_avx512` needs the same AVX-512F/VL support guaranteed
    // by this `unsafe fn`'s `#[target_feature]` and caller contract.
    let tanh_g = unsafe { simd_tanh_avx512(gg) };

    let (new_cs, new_cs_err) = {
        let f_cs = _mm512_mul_ps(sig_f, cs);
        let f_err = _mm512_mul_ps(sig_f, cs_err);
        let i_g = _mm512_mul_ps(sig_i, tanh_g);
        let y = _mm512_sub_ps(i_g, f_err);
        let new_cs = _mm512_add_ps(f_cs, y);
        let new_cs_err = _mm512_sub_ps(_mm512_sub_ps(new_cs, f_cs), y);
        (new_cs, new_cs_err)
    };

    // SAFETY: `simd_tanh_avx512` and `_mm512_mul_ps` require AVX-512F/VL,
    // guaranteed by this `unsafe fn`'s `#[target_feature(enable = "avx512f,avx512vl")]` and caller
    // contract.
    let hidden = unsafe { _mm512_mul_ps(sig_o, simd_tanh_avx512(new_cs)) };

    (new_cs, new_cs_err, hidden)
}

/// Fused kernel for LSTM gates (AVX-512).
/// Thin dispatch wrapper — prefer `_hf` / `_std` variants in hot paths.
///
/// # Safety
/// Requires AVX-512F and AVX-512VL support.
#[cfg(nam_avx512)]
#[cfg_attr(docsrs, doc(cfg(feature = "avx512")))]
#[inline]
#[target_feature(enable = "avx512f,avx512vl")]
pub unsafe fn fused_lstm_gates_avx512(
    gf: __m512,
    gi: __m512,
    gg: __m512,
    go: __m512,
    cs: __m512,
    cs_err: __m512,
) -> (__m512, __m512, __m512) {
    if activation_precision() == ActivationPrecision::Standard {
        // SAFETY: `fused_lstm_gates_avx512_hf` requires AVX-512F/VL, guaranteed
        // by this `unsafe fn`'s `#[target_feature(enable = "avx512f,avx512vl")]`
        // and caller contract.
        unsafe { fused_lstm_gates_avx512_hf(gf, gi, gg, go, cs, cs_err) }
    } else {
        // SAFETY: `fused_lstm_gates_avx512_std` requires the same AVX-512F/VL
        // support guaranteed by this `unsafe fn`'s `#[target_feature]` and caller
        // contract.
        unsafe { fused_lstm_gates_avx512_std(gf, gi, gg, go, cs, cs_err) }
    }
}

/// Fused 4-wide AArch64 NEON LSTM gate kernel (`Standard` precision).
///
/// Interleaves the four independent gate exponentials (`-gf`, `-gi`, `-go`, `+gg`)
/// and their 2-step Newton-Raphson reciprocals so all shared polynomial constants
/// stay in registers and Cortex-A72's FMA latency is fully hidden.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
unsafe fn fused_lstm_gates_neon_hf(
    gf: core::arch::aarch64::float32x4_t,
    gi: core::arch::aarch64::float32x4_t,
    gg: core::arch::aarch64::float32x4_t,
    go: core::arch::aarch64::float32x4_t,
    cs: core::arch::aarch64::float32x4_t,
    cs_err: core::arch::aarch64::float32x4_t,
) -> (
    core::arch::aarch64::float32x4_t,
    core::arch::aarch64::float32x4_t,
    core::arch::aarch64::float32x4_t,
) {
    use crate::math::activations::tanh::high_fidelity::simd_tanh_poly_neon;
    use core::arch::aarch64::vmulq_f32;

    let (sig_o, new_cs, new_cs_err) =
        // SAFETY: NEON is baseline on aarch64.
        unsafe { fused_lstm_gates_neon_hf_cell(gf, gi, gg, go, cs, cs_err) };
    // SAFETY: NEON is baseline on aarch64.
    let hidden = vmulq_f32(sig_o, unsafe { simd_tanh_poly_neon(new_cs) });
    (new_cs, new_cs_err, hidden)
}

/// Fused 4-wide AArch64 NEON LSTM gate kernel (`Fast` precision).
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
unsafe fn fused_lstm_gates_neon_std(
    gf: core::arch::aarch64::float32x4_t,
    gi: core::arch::aarch64::float32x4_t,
    gg: core::arch::aarch64::float32x4_t,
    go: core::arch::aarch64::float32x4_t,
    cs: core::arch::aarch64::float32x4_t,
    cs_err: core::arch::aarch64::float32x4_t,
) -> (
    core::arch::aarch64::float32x4_t,
    core::arch::aarch64::float32x4_t,
    core::arch::aarch64::float32x4_t,
) {
    use crate::math::activations::sigmoid::production::simd_sigmoid_neon;
    use crate::math::activations::tanh::production::simd_tanh_neon;
    use core::arch::aarch64::{vaddq_f32, vmulq_f32, vsubq_f32};

    // SAFETY: NEON is baseline on aarch64.
    let (sig_f, sig_i, sig_o, tanh_g) = unsafe {
        (
            simd_sigmoid_neon(gf),
            simd_sigmoid_neon(gi),
            simd_sigmoid_neon(go),
            simd_tanh_neon(gg),
        )
    };

    let f_cs = vmulq_f32(sig_f, cs);
    let f_err = vmulq_f32(sig_f, cs_err);
    let i_g = vmulq_f32(sig_i, tanh_g);
    let y = vsubq_f32(i_g, f_err);
    let new_cs = vaddq_f32(f_cs, y);
    let new_cs_err = vsubq_f32(vsubq_f32(new_cs, f_cs), y);

    // SAFETY: NEON is baseline on aarch64.
    let hidden = vmulq_f32(sig_o, unsafe { simd_tanh_neon(new_cs) });
    (new_cs, new_cs_err, hidden)
}

/// 2-way interleaved 4-wide NEON `tanh(x)` polynomial (Standard precision).
///
/// Interleaves two independent 4-lane vectors through the Estrin degree-6
/// `exp(x)` polynomial and 2-step Newton-Raphson reciprocal, hiding Cortex-A72
/// FMA and `vrecps` pipeline latency on the final `tanh(c_t)` step.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
unsafe fn simd_tanh_poly_neon_x2(
    x0: core::arch::aarch64::float32x4_t,
    x1: core::arch::aarch64::float32x4_t,
) -> (
    core::arch::aarch64::float32x4_t,
    core::arch::aarch64::float32x4_t,
) {
    use crate::math::constants::{
        POLY_ACTIVATION_CLAMP, POLY_EXP_C2, POLY_EXP_C3, POLY_EXP_C4, POLY_EXP_C5, POLY_EXP_C6,
        POLY_LN2, POLY_LOG2_E,
    };
    use core::arch::aarch64::{
        vaddq_f32, vaddq_s32, vcvtq_s32_f32, vdupq_n_f32, vdupq_n_s32, vfmaq_f32, vfmsq_f32,
        vmaxq_f32, vminq_f32, vmulq_f32, vrecpeq_f32, vrecpsq_f32, vreinterpretq_f32_s32,
        vrndnq_f32, vshlq_n_s32, vsubq_f32,
    };

    let lo = vdupq_n_f32(-POLY_ACTIVATION_CLAMP);
    let hi = vdupq_n_f32(POLY_ACTIVATION_CLAMP);
    let log2e = vdupq_n_f32(POLY_LOG2_E);
    let ln2 = vdupq_n_f32(POLY_LN2);
    let one = vdupq_n_f32(1.0);
    let neg_one = vdupq_n_f32(-1.0);
    let c2 = vdupq_n_f32(POLY_EXP_C2);
    let c3 = vdupq_n_f32(POLY_EXP_C3);
    let c4 = vdupq_n_f32(POLY_EXP_C4);
    let c5 = vdupq_n_f32(POLY_EXP_C5);
    let c6 = vdupq_n_f32(POLY_EXP_C6);
    let bias = vdupq_n_s32(127);

    let a0 = vmaxq_f32(lo, vminq_f32(hi, x0));
    let a1 = vmaxq_f32(lo, vminq_f32(hi, x1));

    let k0 = vrndnq_f32(vmulq_f32(a0, log2e));
    let k1 = vrndnq_f32(vmulq_f32(a1, log2e));

    let r0 = vfmsq_f32(a0, k0, ln2);
    let r1 = vfmsq_f32(a1, k1, ln2);

    let r2_0 = vmulq_f32(r0, r0);
    let r2_1 = vmulq_f32(r1, r1);

    let p01_0 = vaddq_f32(one, r0);
    let p01_1 = vaddq_f32(one, r1);
    let p23_0 = vfmaq_f32(c2, c3, r0);
    let p23_1 = vfmaq_f32(c2, c3, r1);
    let p45_0 = vfmaq_f32(c4, c5, r0);
    let p45_1 = vfmaq_f32(c4, c5, r1);

    let p0123_0 = vfmaq_f32(p01_0, p23_0, r2_0);
    let p0123_1 = vfmaq_f32(p01_1, p23_1, r2_1);
    let p456_0 = vfmaq_f32(p45_0, c6, r2_0);
    let p456_1 = vfmaq_f32(p45_1, c6, r2_1);

    let r4_0 = vmulq_f32(r2_0, r2_0);
    let r4_1 = vmulq_f32(r2_1, r2_1);

    let p0 = vfmaq_f32(p0123_0, p456_0, r4_0);
    let p1 = vfmaq_f32(p0123_1, p456_1, r4_1);

    let s0 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(k0), bias)));
    let s1 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(k1), bias)));

    let e0 = vmulq_f32(p0, s0);
    let e1 = vmulq_f32(p1, s1);

    let u2_0 = vmulq_f32(e0, e0);
    let u2_1 = vmulq_f32(e1, e1);

    let d0 = vaddq_f32(u2_0, one);
    let d1 = vaddq_f32(u2_1, one);
    let n0 = vsubq_f32(u2_0, one);
    let n1 = vsubq_f32(u2_1, one);

    let mut rec0 = vrecpeq_f32(d0);
    let mut rec1 = vrecpeq_f32(d1);
    rec0 = vmulq_f32(rec0, vrecpsq_f32(d0, rec0));
    rec1 = vmulq_f32(rec1, vrecpsq_f32(d1, rec1));
    rec0 = vmulq_f32(rec0, vrecpsq_f32(d0, rec0));
    rec1 = vmulq_f32(rec1, vrecpsq_f32(d1, rec1));

    let t0 = vmaxq_f32(neg_one, vminq_f32(one, vmulq_f32(n0, rec0)));
    let t1 = vmaxq_f32(neg_one, vminq_f32(one, vmulq_f32(n1, rec1)));
    (t0, t1)
}

/// Evaluates the 4-way interleaved gate activations and Kahan cell update for 4
/// lanes (`Standard` precision), returning `(sig_o, new_cs, new_cs_err)` so
/// pairs of chunks can interleave the final `tanh(new_cs)`.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
unsafe fn fused_lstm_gates_neon_hf_cell(
    gf: core::arch::aarch64::float32x4_t,
    gi: core::arch::aarch64::float32x4_t,
    gg: core::arch::aarch64::float32x4_t,
    go: core::arch::aarch64::float32x4_t,
    cs: core::arch::aarch64::float32x4_t,
    cs_err: core::arch::aarch64::float32x4_t,
) -> (
    core::arch::aarch64::float32x4_t,
    core::arch::aarch64::float32x4_t,
    core::arch::aarch64::float32x4_t,
) {
    use crate::math::constants::{
        POLY_ACTIVATION_CLAMP, POLY_EXP_C2, POLY_EXP_C3, POLY_EXP_C4, POLY_EXP_C5, POLY_EXP_C6,
        POLY_LN2, POLY_LOG2_E,
    };
    use core::arch::aarch64::{
        vaddq_f32, vaddq_s32, vcvtq_s32_f32, vdupq_n_f32, vdupq_n_s32, vfmaq_f32, vfmsq_f32,
        vmaxq_f32, vminq_f32, vmulq_f32, vnegq_f32, vrecpeq_f32, vrecpsq_f32,
        vreinterpretq_f32_s32, vrndnq_f32, vshlq_n_s32, vsubq_f32,
    };

    let clamp_lo = vdupq_n_f32(-POLY_ACTIVATION_CLAMP);
    let clamp_hi = vdupq_n_f32(POLY_ACTIVATION_CLAMP);
    let log2e = vdupq_n_f32(POLY_LOG2_E);
    let ln2 = vdupq_n_f32(POLY_LN2);
    let c2 = vdupq_n_f32(POLY_EXP_C2);
    let c3 = vdupq_n_f32(POLY_EXP_C3);
    let c4 = vdupq_n_f32(POLY_EXP_C4);
    let c5 = vdupq_n_f32(POLY_EXP_C5);
    let c6 = vdupq_n_f32(POLY_EXP_C6);
    let bias = vdupq_n_s32(127);
    let one = vdupq_n_f32(1.0);
    let zero = vdupq_n_f32(0.0);
    let neg_one = vdupq_n_f32(-1.0);

    let af = vnegq_f32(vmaxq_f32(clamp_lo, vminq_f32(clamp_hi, gf)));
    let ai = vnegq_f32(vmaxq_f32(clamp_lo, vminq_f32(clamp_hi, gi)));
    let ao = vnegq_f32(vmaxq_f32(clamp_lo, vminq_f32(clamp_hi, go)));
    let ag = vmaxq_f32(clamp_lo, vminq_f32(clamp_hi, gg));

    let kf = vrndnq_f32(vmulq_f32(af, log2e));
    let ki = vrndnq_f32(vmulq_f32(ai, log2e));
    let ko = vrndnq_f32(vmulq_f32(ao, log2e));
    let kg = vrndnq_f32(vmulq_f32(ag, log2e));

    let rf = vfmsq_f32(af, kf, ln2);
    let ri = vfmsq_f32(ai, ki, ln2);
    let ro = vfmsq_f32(ao, ko, ln2);
    let rg = vfmsq_f32(ag, kg, ln2);

    let r2f = vmulq_f32(rf, rf);
    let r2i = vmulq_f32(ri, ri);
    let r2o = vmulq_f32(ro, ro);
    let r2g = vmulq_f32(rg, rg);

    let p01f = vaddq_f32(one, rf);
    let p01i = vaddq_f32(one, ri);
    let p01o = vaddq_f32(one, ro);
    let p01g = vaddq_f32(one, rg);

    let p23f = vfmaq_f32(c2, c3, rf);
    let p23i = vfmaq_f32(c2, c3, ri);
    let p23o = vfmaq_f32(c2, c3, ro);
    let p23g = vfmaq_f32(c2, c3, rg);

    let p45f = vfmaq_f32(c4, c5, rf);
    let p45i = vfmaq_f32(c4, c5, ri);
    let p45o = vfmaq_f32(c4, c5, ro);
    let p45g = vfmaq_f32(c4, c5, rg);

    let p0123f = vfmaq_f32(p01f, p23f, r2f);
    let p0123i = vfmaq_f32(p01i, p23i, r2i);
    let p0123o = vfmaq_f32(p01o, p23o, r2o);
    let p0123g = vfmaq_f32(p01g, p23g, r2g);

    let p456f = vfmaq_f32(p45f, c6, r2f);
    let p456i = vfmaq_f32(p45i, c6, r2i);
    let p456o = vfmaq_f32(p45o, c6, r2o);
    let p456g = vfmaq_f32(p45g, c6, r2g);

    let r4f = vmulq_f32(r2f, r2f);
    let r4i = vmulq_f32(r2i, r2i);
    let r4o = vmulq_f32(r2o, r2o);
    let r4g = vmulq_f32(r2g, r2g);

    let pf = vfmaq_f32(p0123f, p456f, r4f);
    let pi = vfmaq_f32(p0123i, p456i, r4i);
    let po = vfmaq_f32(p0123o, p456o, r4o);
    let pg = vfmaq_f32(p0123g, p456g, r4g);

    let sf = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(kf), bias)));
    let si = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(ki), bias)));
    let so = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(ko), bias)));
    let sg = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(kg), bias)));

    let ef = vmulq_f32(pf, sf);
    let ei = vmulq_f32(pi, si);
    let eo = vmulq_f32(po, so);
    let eg = vmulq_f32(pg, sg);

    let u2g = vmulq_f32(eg, eg);
    let df = vaddq_f32(one, ef);
    let di = vaddq_f32(one, ei);
    let do_ = vaddq_f32(one, eo);
    let dg = vaddq_f32(u2g, one);
    let num_g = vsubq_f32(u2g, one);

    let mut rec_f = vrecpeq_f32(df);
    let mut rec_i = vrecpeq_f32(di);
    let mut rec_o = vrecpeq_f32(do_);
    let mut rec_g = vrecpeq_f32(dg);

    rec_f = vmulq_f32(rec_f, vrecpsq_f32(df, rec_f));
    rec_i = vmulq_f32(rec_i, vrecpsq_f32(di, rec_i));
    rec_o = vmulq_f32(rec_o, vrecpsq_f32(do_, rec_o));
    rec_g = vmulq_f32(rec_g, vrecpsq_f32(dg, rec_g));

    rec_f = vmulq_f32(rec_f, vrecpsq_f32(df, rec_f));
    rec_i = vmulq_f32(rec_i, vrecpsq_f32(di, rec_i));
    rec_o = vmulq_f32(rec_o, vrecpsq_f32(do_, rec_o));
    rec_g = vmulq_f32(rec_g, vrecpsq_f32(dg, rec_g));

    let sig_f = vmaxq_f32(zero, vminq_f32(one, rec_f));
    let sig_i = vmaxq_f32(zero, vminq_f32(one, rec_i));
    let sig_o = vmaxq_f32(zero, vminq_f32(one, rec_o));
    let tanh_g = vmaxq_f32(neg_one, vminq_f32(one, vmulq_f32(num_g, rec_g)));

    let f_cs = vmulq_f32(sig_f, cs);
    let f_err = vmulq_f32(sig_f, cs_err);
    let i_g = vmulq_f32(sig_i, tanh_g);
    let y = vsubq_f32(i_g, f_err);
    let new_cs = vaddq_f32(f_cs, y);
    let new_cs_err = vsubq_f32(vsubq_f32(new_cs, f_cs), y);

    (sig_o, new_cs, new_cs_err)
}

/// Fused kernel for dynamic LSTM gate processing via AArch64 NEON with caller-hoisted precision.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn fused_lstm_gates_dyn_neon_with_precision(
    gates: &mut [f32],
    cell_state: &mut [f32],
    cell_error: &mut [f32],
    hidden_state: &mut [f32],
    hidden_size: usize,
    is_hf: bool,
) {
    use core::arch::aarch64::{vld1q_f32, vmulq_f32, vst1q_f32};
    let gates_needed = match hidden_size.checked_mul(4) {
        Some(n) => n,
        None => return,
    };
    if gates.len() < gates_needed
        || cell_state.len() < hidden_size
        || cell_error.len() < hidden_size
        || hidden_state.len() < hidden_size
    {
        return;
    }
    let gp = gates.as_ptr();
    let cp = cell_state.as_mut_ptr();
    let ep = cell_error.as_mut_ptr();
    let hp = hidden_state.as_mut_ptr();
    let mut j = 0usize;
    if is_hf {
        while j + 8 <= hidden_size {
            // SAFETY: bounds validated above (`j + 8 <= hidden_size`).
            unsafe {
                let (sig_o0, new_cs0, new_ce0) = fused_lstm_gates_neon_hf_cell(
                    vld1q_f32(gp.add(j + hidden_size)),
                    vld1q_f32(gp.add(j)),
                    vld1q_f32(gp.add(j + 2 * hidden_size)),
                    vld1q_f32(gp.add(j + 3 * hidden_size)),
                    vld1q_f32(cp.add(j)),
                    vld1q_f32(ep.add(j)),
                );
                let (sig_o1, new_cs1, new_ce1) = fused_lstm_gates_neon_hf_cell(
                    vld1q_f32(gp.add(j + 4 + hidden_size)),
                    vld1q_f32(gp.add(j + 4)),
                    vld1q_f32(gp.add(j + 4 + 2 * hidden_size)),
                    vld1q_f32(gp.add(j + 4 + 3 * hidden_size)),
                    vld1q_f32(cp.add(j + 4)),
                    vld1q_f32(ep.add(j + 4)),
                );
                let (tanh0, tanh1) = simd_tanh_poly_neon_x2(new_cs0, new_cs1);
                vst1q_f32(cp.add(j), new_cs0);
                vst1q_f32(ep.add(j), new_ce0);
                vst1q_f32(hp.add(j), vmulq_f32(sig_o0, tanh0));
                vst1q_f32(cp.add(j + 4), new_cs1);
                vst1q_f32(ep.add(j + 4), new_ce1);
                vst1q_f32(hp.add(j + 4), vmulq_f32(sig_o1, tanh1));
            }
            j += 8;
        }
        while j + 4 <= hidden_size {
            // SAFETY: bounds validated above (`j + 4 <= hidden_size`).
            unsafe {
                let (new_cs, new_cs_err, hidden) = fused_lstm_gates_neon_hf(
                    vld1q_f32(gp.add(j + hidden_size)),
                    vld1q_f32(gp.add(j)),
                    vld1q_f32(gp.add(j + 2 * hidden_size)),
                    vld1q_f32(gp.add(j + 3 * hidden_size)),
                    vld1q_f32(cp.add(j)),
                    vld1q_f32(ep.add(j)),
                );
                vst1q_f32(cp.add(j), new_cs);
                vst1q_f32(ep.add(j), new_cs_err);
                vst1q_f32(hp.add(j), hidden);
            }
            j += 4;
        }
    } else {
        while j + 4 <= hidden_size {
            // SAFETY: bounds validated above (`j + 4 <= hidden_size`).
            unsafe {
                let (new_cs, new_cs_err, hidden) = fused_lstm_gates_neon_std(
                    vld1q_f32(gp.add(j + hidden_size)),
                    vld1q_f32(gp.add(j)),
                    vld1q_f32(gp.add(j + 2 * hidden_size)),
                    vld1q_f32(gp.add(j + 3 * hidden_size)),
                    vld1q_f32(cp.add(j)),
                    vld1q_f32(ep.add(j)),
                );
                vst1q_f32(cp.add(j), new_cs);
                vst1q_f32(ep.add(j), new_cs_err);
                vst1q_f32(hp.add(j), hidden);
            }
            j += 4;
        }
    }
    if j < hidden_size {
        let tail_len = hidden_size - j;
        let mut t_gf = [0.0f32; 4];
        let mut t_gi = [0.0f32; 4];
        let mut t_gg = [0.0f32; 4];
        let mut t_go = [0.0f32; 4];
        let mut t_cs = [0.0f32; 4];
        let mut t_ce = [0.0f32; 4];
        let mut o_cs = [0.0f32; 4];
        let mut o_ce = [0.0f32; 4];
        let mut o_hs = [0.0f32; 4];
        // SAFETY: `tail_len < 4` and `j + tail_len == hidden_size`.
        unsafe {
            for k in 0..tail_len {
                t_gi[k] = *gp.add(j + k);
                t_gf[k] = *gp.add(j + k + hidden_size);
                t_gg[k] = *gp.add(j + k + 2 * hidden_size);
                t_go[k] = *gp.add(j + k + 3 * hidden_size);
                t_cs[k] = *cp.add(j + k);
                t_ce[k] = *ep.add(j + k);
            }
            let (ncs, nce, nhs) = if is_hf {
                fused_lstm_gates_neon_hf(
                    vld1q_f32(t_gf.as_ptr()),
                    vld1q_f32(t_gi.as_ptr()),
                    vld1q_f32(t_gg.as_ptr()),
                    vld1q_f32(t_go.as_ptr()),
                    vld1q_f32(t_cs.as_ptr()),
                    vld1q_f32(t_ce.as_ptr()),
                )
            } else {
                fused_lstm_gates_neon_std(
                    vld1q_f32(t_gf.as_ptr()),
                    vld1q_f32(t_gi.as_ptr()),
                    vld1q_f32(t_gg.as_ptr()),
                    vld1q_f32(t_go.as_ptr()),
                    vld1q_f32(t_cs.as_ptr()),
                    vld1q_f32(t_ce.as_ptr()),
                )
            };
            vst1q_f32(o_cs.as_mut_ptr(), ncs);
            vst1q_f32(o_ce.as_mut_ptr(), nce);
            vst1q_f32(o_hs.as_mut_ptr(), nhs);
            for k in 0..tail_len {
                *cp.add(j + k) = o_cs[k];
                *ep.add(j + k) = o_ce[k];
                *hp.add(j + k) = o_hs[k];
            }
        }
    }
}

/// Fused kernel for dynamic LSTM gate processing via AVX2.
///
/// # Safety
/// Requires AVX2 and FMA support. `gates` must have length at least `4 * hidden_size`.
/// `cell_state`, `cell_error`, and `hidden_state` must have length at least `hidden_size`.
/// Output buffers must not alias `gates`.
#[inline]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn fused_lstm_gates_dyn_avx2(
    gates: &mut [f32],
    cell_state: &mut [f32],
    cell_error: &mut [f32],
    hidden_state: &mut [f32],
    hidden_size: usize,
) {
    let is_hf = activation_precision() == ActivationPrecision::Standard;

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64 and slice bounds are validated inside.
        unsafe {
            fused_lstm_gates_dyn_neon_with_precision(
                gates,
                cell_state,
                cell_error,
                hidden_state,
                hidden_size,
                is_hf,
            );
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut j = 0;
        while j + 8 <= hidden_size {
            // SAFETY: Pointer offsets `j + 8 <= hidden_size` ensure all raw pointer reads
            // and writes stay within `gates` (length >= 4 * hidden_size), `cell_state`,
            // `cell_error`, and `hidden_state` (length >= hidden_size). `_mm256_loadu_ps`
            // and `_mm256_storeu_ps` perform unaligned 32-byte accesses, so 32-byte alignment
            // is not required. Slices do not alias. AVX2+FMA are guaranteed by caller contract.
            unsafe {
                let gi = _mm256_loadu_ps(gates.as_ptr().add(j));
                let gf = _mm256_loadu_ps(gates.as_ptr().add(j + hidden_size));
                let gg = _mm256_loadu_ps(gates.as_ptr().add(j + 2 * hidden_size));
                let go = _mm256_loadu_ps(gates.as_ptr().add(j + 3 * hidden_size));
                let cs = _mm256_loadu_ps(cell_state.as_ptr().add(j));
                let cs_err = _mm256_loadu_ps(cell_error.as_ptr().add(j));

                let (new_cs, new_cs_err, hidden) = if is_hf {
                    fused_lstm_gates_avx2_hf(gf, gi, gg, go, cs, cs_err)
                } else {
                    fused_lstm_gates_avx2_std(gf, gi, gg, go, cs, cs_err)
                };

                _mm256_storeu_ps(cell_state.as_mut_ptr().add(j), new_cs);
                _mm256_storeu_ps(cell_error.as_mut_ptr().add(j), new_cs_err);
                _mm256_storeu_ps(hidden_state.as_mut_ptr().add(j), hidden);
            }

            j += 8;
        }
        if j < hidden_size {
            // SAFETY: caller guarantees AVX2+FMA; tail shares the same feature set.
            unsafe {
                fused_lstm_gates_dyn_tail(
                    gates,
                    cell_state,
                    cell_error,
                    hidden_state,
                    hidden_size,
                    is_hf,
                    j,
                );
            }
        }
    }
}

/// AVX2 tail for dynamic LSTM gates — processes remainders (<8 elements) using
/// a stack-buffer pattern that loads into `__m256` with neutral padding lanes,
/// matching the approach in `src/models/lstm/layer_kernels.rs:89-130`.
///
/// Also re-used by the AVX-512 path for remainders <16 (processes up to one
/// 8-wide chunk via AVX2 before falling to the stack-buffer tail).
///
/// Replacement for the previous scalar tail — the `Standard` and `Fast` paths
/// share the same buffer-and-dispatch structure.
#[cfg(not(target_arch = "aarch64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn fused_lstm_gates_dyn_tail(
    gates: &mut [f32],
    cell_state: &mut [f32],
    cell_error: &mut [f32],
    hidden_state: &mut [f32],
    hidden_size: usize,
    is_hf: bool,
    mut j: usize,
) {
    let gp = gates.as_mut_ptr();
    let cp = cell_state.as_ptr();
    let ep = cell_error.as_ptr();

    while j + 8 <= hidden_size {
        // SAFETY: Pointer offsets `j + 8 <= hidden_size` ensure all raw pointer reads
        // and writes stay within `gates` (stride >= 4 * hidden_size) and state buffers.
        // `_mm256_loadu_ps` and `_mm256_storeu_ps` handle unaligned 32-byte transfers.
        // AVX2+FMA are guaranteed by `#[target_feature]` (AVX2+FMA on x86_64, NEON on aarch64) and caller contract.
        unsafe {
            let gi = _mm256_loadu_ps(gp.add(j));
            let gf = _mm256_loadu_ps(gp.add(j + hidden_size));
            let gg = _mm256_loadu_ps(gp.add(j + 2 * hidden_size));
            let go = _mm256_loadu_ps(gp.add(j + 3 * hidden_size));
            let cs = _mm256_loadu_ps(cp.add(j));
            let cs_err = _mm256_loadu_ps(ep.add(j));

            let (new_cs, new_cs_err, hidden) = if is_hf {
                fused_lstm_gates_avx2_hf(gf, gi, gg, go, cs, cs_err)
            } else {
                fused_lstm_gates_avx2_std(gf, gi, gg, go, cs, cs_err)
            };

            _mm256_storeu_ps(cell_state.as_mut_ptr().add(j), new_cs);
            _mm256_storeu_ps(cell_error.as_mut_ptr().add(j), new_cs_err);
            _mm256_storeu_ps(hidden_state.as_mut_ptr().add(j), hidden);
        }

        j += 8;
    }

    if j < hidden_size {
        let tail_len = hidden_size - j;
        let mut temp_gf = [0.0f32; 8];
        let mut temp_gi = [0.0f32; 8];
        let mut temp_gg = [0.0f32; 8];
        let mut temp_go = [0.0f32; 8];
        let mut temp_cs = [0.0f32; 8];
        let mut temp_ce = [0.0f32; 8];

        // SAFETY: `k < tail_len = hidden_size - j`, so `j + k < hidden_size`.
        // All offsets stay strictly within `gates` (size >= 4 * hidden_size) and state buffers.
        unsafe {
            for k in 0..tail_len {
                temp_gf[k] = *gp.add(j + k + hidden_size);
                temp_gi[k] = *gp.add(j + k);
                temp_gg[k] = *gp.add(j + k + 2 * hidden_size);
                temp_go[k] = *gp.add(j + k + 3 * hidden_size);
                temp_cs[k] = *cp.add(j + k);
                temp_ce[k] = *ep.add(j + k);
            }
        }

        let mut out_cs = [0.0f32; 8];
        let mut out_ce = [0.0f32; 8];
        let mut out_hs = [0.0f32; 8];

        // SAFETY: `temp_*` and `out_*` are stack buffers of 8 elements;
        // `_mm256_loadu_ps` and `_mm256_storeu_ps` access exactly 8 floats.
        // AVX2+FMA are guaranteed by `#[target_feature]` (AVX2+FMA on x86_64, NEON on aarch64) and caller contract.
        unsafe {
            let gf_v = _mm256_loadu_ps(temp_gf.as_ptr());
            let gi_v = _mm256_loadu_ps(temp_gi.as_ptr());
            let gg_v = _mm256_loadu_ps(temp_gg.as_ptr());
            let go_v = _mm256_loadu_ps(temp_go.as_ptr());
            let cs_v = _mm256_loadu_ps(temp_cs.as_ptr());
            let ce_v = _mm256_loadu_ps(temp_ce.as_ptr());

            let (new_cs_v, new_ce_v, hidden_v) = if is_hf {
                fused_lstm_gates_avx2_hf(gf_v, gi_v, gg_v, go_v, cs_v, ce_v)
            } else {
                fused_lstm_gates_avx2_std(gf_v, gi_v, gg_v, go_v, cs_v, ce_v)
            };

            _mm256_storeu_ps(out_cs.as_mut_ptr(), new_cs_v);
            _mm256_storeu_ps(out_ce.as_mut_ptr(), new_ce_v);
            _mm256_storeu_ps(out_hs.as_mut_ptr(), hidden_v);
        }

        let cp_mut = cell_state.as_mut_ptr();
        let ep_mut = cell_error.as_mut_ptr();
        let hp_mut = hidden_state.as_mut_ptr();
        // SAFETY: `k < tail_len = hidden_size - j`, so `j + k < hidden_size`.
        // Writes stay within bounds of valid mutable slice pointers.
        unsafe {
            for k in 0..tail_len {
                *cp_mut.add(j + k) = out_cs[k];
                *ep_mut.add(j + k) = out_ce[k];
                *hp_mut.add(j + k) = out_hs[k];
            }
        }
    }
}

/// Fused kernel to update the memory (state) of an LSTM network.
/// This function decides what the network should "forget" from the past and what to "learn" from the present,
/// updating the values all at once for 16 memory cells.
///
/// # Safety
/// Requires AVX-512F and AVX-512VL support. `gates` must have length at least `4 * hidden_size`.
/// `cell_state`, `cell_error`, and `hidden_state` must have length at least `hidden_size`.
/// Output buffers must not alias `gates`.
#[cfg(nam_avx512)]
#[cfg_attr(docsrs, doc(cfg(feature = "avx512")))]
#[inline]
#[target_feature(enable = "avx512f,avx512vl")]
pub unsafe fn fused_lstm_gates_dyn_avx512(
    gates: &mut [f32],
    cell_state: &mut [f32],
    cell_error: &mut [f32],
    hidden_state: &mut [f32],
    hidden_size: usize,
) {
    let is_hf = activation_precision() == ActivationPrecision::Standard;
    let mut j = 0;
    while j + 16 <= hidden_size {
        // SAFETY: Pointer offsets `j + 16 <= hidden_size` ensure all raw pointer reads
        // and writes stay within `gates` (length >= 4 * hidden_size), `cell_state`,
        // `cell_error`, and `hidden_state` (length >= hidden_size). `_mm512_loadu_ps`
        // and `_mm512_storeu_ps` perform unaligned 64-byte accesses, so 64-byte alignment
        // is not required. Slices do not alias. AVX-512F/VL are guaranteed by caller contract.
        unsafe {
            // Load the 4 decisions (forget, learn, etc.) for 16 cells.
            let gi = _mm512_loadu_ps(gates.as_ptr().add(j));
            let gf = _mm512_loadu_ps(gates.as_ptr().add(j + hidden_size));
            let gg = _mm512_loadu_ps(gates.as_ptr().add(j + 2 * hidden_size));
            let go = _mm512_loadu_ps(gates.as_ptr().add(j + 3 * hidden_size));
            let cs = _mm512_loadu_ps(cell_state.as_ptr().add(j));
            let cs_err = _mm512_loadu_ps(cell_error.as_ptr().add(j));

            // Perform the memory computation in a fused manner.
            let (new_cs, new_cs_err, hidden) = if is_hf {
                fused_lstm_gates_avx512_hf(gf, gi, gg, go, cs, cs_err)
            } else {
                fused_lstm_gates_avx512_std(gf, gi, gg, go, cs, cs_err)
            };

            _mm512_storeu_ps(cell_state.as_mut_ptr().add(j), new_cs);
            _mm512_storeu_ps(cell_error.as_mut_ptr().add(j), new_cs_err);
            _mm512_storeu_ps(hidden_state.as_mut_ptr().add(j), hidden);
        }

        j += 16;
    }
    if j < hidden_size {
        // SAFETY: AVX-512 implies AVX2+FMA; tail requires only AVX2+FMA.
        unsafe {
            fused_lstm_gates_dyn_tail(
                gates,
                cell_state,
                cell_error,
                hidden_state,
                hidden_size,
                is_hf,
                j,
            );
        }
    }
}
