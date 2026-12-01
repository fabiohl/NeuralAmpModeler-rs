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
        // SAFETY: `i + 8 <= n * 4` keeps the 256-bit load in bounds; the two
        // scalar stores per phase stay within `[..n]`.
        unsafe {
            while i + 8 <= n * 4 {
                let x = _mm256_loadu_ps(interleaved.as_ptr().add(i));
                let a = _mm256_shuffle_ps(x, x, 0x00);
                let b = _mm256_shuffle_ps(x, x, 0x55);
                let c = _mm256_shuffle_ps(x, x, 0xAA);
                let d = _mm256_shuffle_ps(x, x, 0xFF);
                store_pair(p0.as_mut_ptr().add(k), a);
                store_pair(p1.as_mut_ptr().add(k), b);
                store_pair(p2.as_mut_ptr().add(k), c);
                store_pair(p3.as_mut_ptr().add(k), d);
                i += 8;
                k += 2;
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

/// Stores the first two lanes of `v` (which repeat the phase values).
#[inline(always)]
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
unsafe fn store_pair(dst: *mut f32, v: __m256) {
    // SAFETY: caller guarantees two writable floats at `dst`.
    unsafe {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps(v, 1);
        // The shuffle replicates the phase sample across its 128-bit lane, so
        // lane 0 of each half holds the two consecutive phase samples.
        core::ptr::write(dst, _mm_cvtss_f32(lo));
        core::ptr::write(dst.add(1), _mm_cvtss_f32(hi));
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
    // The interleave is a pure permutation; the compiler auto-vectorises it
    // into contiguous 128-bit stores. Keeping it scalar here avoids a
    // lane-crossing gather that would be slower than the store pattern below.
    for k in 0..n {
        interleaved[4 * k] = p0[k];
        interleaved[4 * k + 1] = p1[k];
        interleaved[4 * k + 2] = p2[k];
        interleaved[4 * k + 3] = p3[k];
    }
}

#[cfg(test)]
#[path = "kernels_test.rs"]
mod kernels_test;
