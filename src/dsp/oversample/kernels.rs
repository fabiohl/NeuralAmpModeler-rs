// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Polyphase deinterleave/reinterleave kernels for the SRI oversampling bank.
//!
//! A sample-rate-independent (SRI) model is obtained by decomposing the
//! oversampled stream into its `M` congruence classes and running one native
//! model per class (see [`super::sri`]). These kernels move samples between the
//! interleaved oversampled layout and the `M` contiguous phase planes without
//! allocating, so the RT callback can perform the transform in place over
//! pre-allocated scratch buffers.
//!
//! Layout convention (identical for both factors):
//!
//! ```text
//! interleaved  = [x[0], x[1], x[2], x[3], ...]
//! x2 phases    = p0 = [x[0], x[2], x[4], ...], p1 = [x[1], x[3], x[5], ...]
//! x4 phases    = p0 = [x[0], x[4], x[8], ...], p1 = [x[1], x[5], ...],
//!                p2 = [x[2], x[6], ...],      p3 = [x[3], x[7], ...]
//! ```
//!
//! The AVX2 body keeps the loads/stores contiguous across the 256-bit lanes;
//! the tail is scalar. On aarch64 the project's NEON shim exposes the same
//! `__m256` surface and per-lane operation order, so the kernels compile
//! unchanged.
//!
//! The `x4` kernels use a full 4x4 transpose: 16 interleaved samples are read
//! with two 256-bit loads, transposed with four 128-bit unpack pairs and four
//! lane-crossing 128-bit moves, and written as four 128-bit stores (one per
//! phase plane). That replaces the previous broadcast-plus-scalar-store scheme
//! (4x `_mm256_shuffle_ps` and 8 scalar writes per 8 samples) with 4 vector
//! stores per 16 samples, doubling the store throughput and removing the
//! scalar write tail.

#[cfg(target_arch = "x86_64")]
use crate::arch::simd::*;
#[cfg(target_arch = "aarch64")]
use crate::arch::simd::*;

/// Deinterleaves an `x2` oversampled stream into two contiguous phase planes.
///
/// Writes `min(interleaved.len() / 2, p0.len(), p1.len())` samples per phase.
#[inline]
pub fn deinterleave_x2(interleaved: &[f32], p0: &mut [f32], p1: &mut [f32]) {
    let n = (interleaved.len() / 2).min(p0.len()).min(p1.len());
    if n == 0 {
        return;
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        // 8 interleaved samples -> 4 even + 4 odd per iteration.
        let mut i = 0;
        let mut k = 0;
        // SAFETY: the loop bound `i + 8 <= n * 2` keeps every 256-bit load and
        // every 128-bit store within `interleaved`, `p0` and `p1` (which are
        // each at least `n` long, and `i / 2 + 4 <= n`).
        unsafe {
            while i + 8 <= n * 2 {
                let x = _mm256_loadu_ps(interleaved.as_ptr().add(i));
                // even lanes (0,2,4,6) and odd lanes (1,3,5,7)
                let even = _mm256_shuffle_ps(x, x, 0x88);
                let odd = _mm256_shuffle_ps(x, x, 0xDD);
                let even_lo = _mm256_castps256_ps128(even);
                let even_hi = _mm256_extractf128_ps(even, 1);
                let odd_lo = _mm256_castps256_ps128(odd);
                let odd_hi = _mm256_extractf128_ps(odd, 1);
                // [lo0, lo1, hi0, hi1] == the four consecutive phase samples.
                let even_pack = _mm_shuffle_ps(even_lo, even_hi, 0x44);
                let odd_pack = _mm_shuffle_ps(odd_lo, odd_hi, 0x44);
                _mm_storeu_ps(p0.as_mut_ptr().add(k), even_pack);
                _mm_storeu_ps(p1.as_mut_ptr().add(k), odd_pack);
                i += 8;
                k += 4;
            }
        }
        while k < n {
            p0[k] = interleaved[2 * k];
            p1[k] = interleaved[2 * k + 1];
            k += 1;
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        for k in 0..n {
            p0[k] = interleaved[2 * k];
            p1[k] = interleaved[2 * k + 1];
        }
    }
}

/// Reinterleaves two contiguous phase planes into one `x2` oversampled stream.
///
/// Writes `2 * min(p0.len(), p1.len())` samples into `interleaved`.
#[inline]
pub fn reinterleave_x2(p0: &[f32], p1: &[f32], interleaved: &mut [f32]) {
    let n = p0.len().min(p1.len()).min(interleaved.len() / 2);
    if n == 0 {
        return;
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        let mut k = 0;
        let mut i = 0;
        // SAFETY: `k + 8 <= n` keeps both 256-bit phase loads and the two
        // 256-bit stores (`i + 16 <= 2 * n <= interleaved.len()`) in bounds.
        unsafe {
            while k + 8 <= n {
                let a = _mm256_loadu_ps(p0.as_ptr().add(k));
                let b = _mm256_loadu_ps(p1.as_ptr().add(k));
                // Per-lane unpack pairs the phases as [a0,b0,a1,b1 | a4,b4,a5,b5]
                // and [a2,b2,a3,b3 | a6,b6,a7,b7]; a lane-crossing permute then
                // yields the two contiguous interleaved halves.
                let lo = _mm256_unpacklo_ps(a, b);
                let hi = _mm256_unpackhi_ps(a, b);
                let out0 = _mm256_permute2f128_ps(lo, hi, 0x20);
                let out1 = _mm256_permute2f128_ps(lo, hi, 0x31);
                _mm256_storeu_ps(interleaved.as_mut_ptr().add(i), out0);
                _mm256_storeu_ps(interleaved.as_mut_ptr().add(i + 8), out1);
                k += 8;
                i += 16;
            }
        }
        while k < n {
            interleaved[2 * k] = p0[k];
            interleaved[2 * k + 1] = p1[k];
            k += 1;
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        for k in 0..n {
            interleaved[2 * k] = p0[k];
            interleaved[2 * k + 1] = p1[k];
        }
    }
}

/// Deinterleaves an `x4` oversampled stream into four contiguous phase planes.
///
/// Writes `min(interleaved.len() / 4, p0..p3 lengths)` samples per phase.
#[inline]
pub fn deinterleave_x4(
    interleaved: &[f32],
    p0: &mut [f32],
    p1: &mut [f32],
    p2: &mut [f32],
    p3: &mut [f32],
) {
    let n = (interleaved.len() / 4)
        .min(p0.len())
        .min(p1.len())
        .min(p2.len())
        .min(p3.len());
    if n == 0 {
        return;
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        let mut i = 0;
        let mut k = 0;
        // SAFETY: `i + 16 <= n * 4` keeps both 256-bit loads inside
        // `interleaved`; the four 128-bit stores write `p0..p3` at offset `k`,
        // and `k + 4 <= n` keeps them inside the phase planes.
        unsafe {
            while i + 16 <= n * 4 {
                // 16 interleaved samples = 4 frames x 4 phases.
                let v0 = _mm256_loadu_ps(interleaved.as_ptr().add(i));
                let v1 = _mm256_loadu_ps(interleaved.as_ptr().add(i + 8));
                let r0 = _mm256_castps256_ps128(v0);
                let r1 = _mm256_extractf128_ps(v0, 1);
                let r2 = _mm256_castps256_ps128(v1);
                let r3 = _mm256_extractf128_ps(v1, 1);
                // 4x4 transpose: interleave the two halves of each 256-bit
                // register, then join the low/high halves of the result.
                let t0 = _mm_unpacklo_ps(r0, r1);
                let t1 = _mm_unpackhi_ps(r0, r1);
                let t2 = _mm_unpacklo_ps(r2, r3);
                let t3 = _mm_unpackhi_ps(r2, r3);
                _mm_storeu_ps(p0.as_mut_ptr().add(k), _mm_movelh_ps(t0, t2));
                _mm_storeu_ps(p1.as_mut_ptr().add(k), _mm_movehl_ps(t2, t0));
                _mm_storeu_ps(p2.as_mut_ptr().add(k), _mm_movelh_ps(t1, t3));
                _mm_storeu_ps(p3.as_mut_ptr().add(k), _mm_movehl_ps(t3, t1));
                i += 16;
                k += 4;
            }
        }
        while k < n {
            p0[k] = interleaved[4 * k];
            p1[k] = interleaved[4 * k + 1];
            p2[k] = interleaved[4 * k + 2];
            p3[k] = interleaved[4 * k + 3];
            k += 1;
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        for k in 0..n {
            p0[k] = interleaved[4 * k];
            p1[k] = interleaved[4 * k + 1];
            p2[k] = interleaved[4 * k + 2];
            p3[k] = interleaved[4 * k + 3];
        }
    }
}

/// Reinterleaves four contiguous phase planes into one `x4` oversampled stream.
///
/// Writes `4 * min(p0..p3 lengths)` samples into `interleaved`.
#[inline]
pub fn reinterleave_x4(p0: &[f32], p1: &[f32], p2: &[f32], p3: &[f32], interleaved: &mut [f32]) {
    let n = p0
        .len()
        .min(p1.len())
        .min(p2.len())
        .min(p3.len())
        .min(interleaved.len() / 4);
    if n == 0 {
        return;
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        let mut k = 0;
        let mut i = 0;
        // SAFETY: `k + 4 <= n` keeps the four 128-bit phase loads inside
        // `p0..p3`; the four 128-bit stores write `interleaved` at offset `i`,
        // and `i + 16 <= 4 * n <= interleaved.len()` keeps them in bounds.
        unsafe {
            while k + 4 <= n {
                // Inverse 4x4 transpose: pair the phases, then split each pair
                // back into its even/odd interleaved groups.
                let a = _mm_loadu_ps(p0.as_ptr().add(k));
                let b = _mm_loadu_ps(p1.as_ptr().add(k));
                let c = _mm_loadu_ps(p2.as_ptr().add(k));
                let d = _mm_loadu_ps(p3.as_ptr().add(k));
                let t0 = _mm_unpacklo_ps(a, b);
                let t1 = _mm_unpackhi_ps(a, b);
                let t2 = _mm_unpacklo_ps(c, d);
                let t3 = _mm_unpackhi_ps(c, d);
                _mm_storeu_ps(interleaved.as_mut_ptr().add(i), _mm_movelh_ps(t0, t2));
                _mm_storeu_ps(interleaved.as_mut_ptr().add(i + 4), _mm_movehl_ps(t2, t0));
                _mm_storeu_ps(interleaved.as_mut_ptr().add(i + 8), _mm_movelh_ps(t1, t3));
                _mm_storeu_ps(interleaved.as_mut_ptr().add(i + 12), _mm_movehl_ps(t3, t1));
                k += 4;
                i += 16;
            }
        }
        while k < n {
            interleaved[4 * k] = p0[k];
            interleaved[4 * k + 1] = p1[k];
            interleaved[4 * k + 2] = p2[k];
            interleaved[4 * k + 3] = p3[k];
            k += 1;
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        for k in 0..n {
            interleaved[4 * k] = p0[k];
            interleaved[4 * k + 1] = p1[k];
            interleaved[4 * k + 2] = p2[k];
            interleaved[4 * k + 3] = p3[k];
        }
    }
}

#[cfg(test)]
#[path = "kernels_test.rs"]
mod kernels_test;
