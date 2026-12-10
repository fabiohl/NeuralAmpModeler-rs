// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! A2 Head convolution (k=16, bias, head_scale).
//!
//! Implements the head rechannel convolution from `a2_fast.cpp:722-743`:
//! `Conv1D(Bottleneck → 1, K=16, bias)` read from ring with tail-mirror,
//! followed by multiplication by `head_scale`.
//!
//! ## Data layout
//!
//! - Weights: `[K][Channels]` column-major per tap (Channels f32 values per tap).
//! - Head history ring buffer: `[Channels][cols]` column-major.
//! - Ring access: `col & ring_mask` (pow2 ring, mask = size - 1).
//!
//! ## Source of truth
//!
//! - `NAM/wavenet/a2_fast.cpp:117-136` (member declarations)
//! - `NAM/wavenet/a2_fast.cpp:262-275` (weight loading order)
//! - `NAM/wavenet/a2_fast.cpp:716-745` (`_head_forward`)

use crate::arch::simd::*;
use crate::math::common::AlignedVec;
use crate::math::common::hsum_avx2;

/// Head convolution for the A2 WaveNet architecture.
///
/// Applies `Conv1D(Bottleneck → 1, K=16, bias)` over the head history ring buffer
/// and multiplies the result by `head_scale`.
///
/// The head history accumulates the post-activation outputs from all 23 layers
/// (first layer assigns, subsequent layers add). This struct applies a final
/// causal convolution over that accumulator to produce the output signal.
#[derive(Clone)]
pub struct A2HeadConv {
    /// Head weights: `[KERNEL_SIZE][Channels]` f32, stored column-major per tap.
    /// At tap `k`, weight for channel `c` is at index `k * num_channels + c`.
    pub head_w: AlignedVec<f32>,
    /// Head bias (single scalar).
    pub head_b: f32,
    /// Head scale (multiplied after convolution).
    pub head_scale: f32,
    /// Number of channels = bottleneck size (3 for Lite, 8 for Full).
    pub num_channels: usize,
    /// Kernel size of the head convolution (= 16 for A2).
    pub kernel_size: usize,
}

impl A2HeadConv {
    /// A2 canonical head kernel size.
    pub const HEAD_KERNEL_SIZE: usize = 16;

    /// Creates a new `A2HeadConv` from pre-loaded weights.
    ///
    /// `head_w` must contain exactly `HEAD_KERNEL_SIZE * num_channels` f32 values,
    /// stored column-major per tap as loaded by `_load_weights` (see `a2_fast.cpp:262-275`).
    pub fn new(head_w: AlignedVec<f32>, head_b: f32, head_scale: f32, num_channels: usize) -> Self {
        Self::new_with_kernel(
            head_w,
            head_b,
            head_scale,
            num_channels,
            Self::HEAD_KERNEL_SIZE,
        )
    }

    /// Creates a new `A2HeadConv` with a non-standard kernel size.
    ///
    /// Legacy models may have `head_kernel_size = 1` (1×1 rechannel, no temporal
    /// context). The SIMD fast-paths require `kernel_size == 16`; for other sizes,
    /// the scalar fallback is used.
    pub fn new_with_kernel(
        head_w: AlignedVec<f32>,
        head_b: f32,
        head_scale: f32,
        num_channels: usize,
        kernel_size: usize,
    ) -> Self {
        assert_eq!(
            head_w.len(),
            kernel_size * num_channels,
            "head_w must have kernel_size * num_channels elements"
        );
        Self {
            head_w,
            head_b,
            head_scale,
            num_channels,
            kernel_size,
        }
    }

    /// Processes a block of `num_frames` through the head convolution.
    ///
    /// `head_history` is a contiguous col-major buffer (`Channels` rows × N columns).
    /// Ring access uses `col & ring_mask` (pow2 ring). `head_write_pos` is the position
    /// where the *next* batch of frames will be written (already advanced past this batch).
    ///
    /// # Panics
    /// Debug: asserts that `output` has at least `num_frames` elements.
    #[inline(always)]
    pub fn process(
        &self,
        head_history: &[f32],
        head_write_pos: usize,
        ring_mask: usize,
        num_frames: usize,
        output: &mut [f32],
    ) {
        assert!(
            output.len() >= num_frames,
            "output slice smaller than num_frames"
        );
        assert!(
            head_history.len() >= (ring_mask + 1) * self.num_channels,
            "head_history buffer smaller than ring buffer capacity"
        );

        // Dispatch to SIMD kernels when the canonical A2 kernel size is active.
        if self.kernel_size == Self::HEAD_KERNEL_SIZE {
            match self.num_channels {
                8 => {
                    // SAFETY: the x86-64-v3 build target requires a compatible
                    // runtime CPU (AVX2+FMA); this wrapper does not CPUID-check.
                    // The aarch64 build maps this kernel to baseline NEON.
                    unsafe {
                        head_process_ch8_avx2(
                            &self.head_w,
                            self.head_b,
                            self.head_scale,
                            head_history,
                            head_write_pos,
                            ring_mask,
                            num_frames,
                            output,
                        );
                    }
                    return;
                }
                3 => {
                    // SAFETY: x86-64-v3 requires FMA with baseline SSE; the
                    // wrapper assumes a compatible runtime CPU and does no
                    // CPUID check. aarch64 maps this kernel to baseline NEON.
                    unsafe {
                        head_process_ch3_sse(
                            &self.head_w,
                            self.head_b,
                            self.head_scale,
                            head_history,
                            head_write_pos,
                            ring_mask,
                            num_frames,
                            output,
                        );
                    }
                    return;
                }
                _ => {}
            }
        }

        #[cfg(target_arch = "aarch64")]
        if self.num_channels >= 4 && self.kernel_size >= 1 {
            // SAFETY: `head_w.len() == kernel_size * num_channels` (validated in
            // `new_with_kernel`), `head_history.len() >= (ring_mask + 1) * num_channels`,
            // and `output.len() >= num_frames` (asserted above). NEON is baseline on aarch64.
            unsafe {
                head_process_generic_neon(
                    &self.head_w,
                    self.head_b,
                    self.head_scale,
                    self.num_channels,
                    self.kernel_size,
                    head_history,
                    head_write_pos,
                    ring_mask,
                    num_frames,
                    output,
                );
            }
            return;
        }

        // Scalar fallback.
        let k = self.kernel_size;
        let ch = self.num_channels;
        let base = head_write_pos.wrapping_sub(num_frames);

        for (f, out_val) in output.iter_mut().take(num_frames).enumerate() {
            let col_base = base.wrapping_add(f);
            let mut y = self.head_b;

            for t in 0..k {
                let col = col_base.wrapping_sub(k - 1 - t) & ring_mask;
                let src_off = col * ch;
                let w_off = t * ch;

                // SAFETY: `head_w.len()` is validated in `new()` (assert_eq
                // `kernel_size * num_channels`) and `head_history.len()` by the
                // `assert!` at the top of `process`; `w_off + c < head_w.len()`
                // because `t < k` and `c < ch`, and `src_off + c < head_history.len()`
                // because `col <= ring_mask`.
                for c in 0..ch {
                    // SAFETY: `w_off + c < head_w.len()` because `t < k` and `c < ch`
                    // (lengths validated in `new()`), and `src_off + c < head_history.len()`
                    // because `col <= ring_mask` (guaranteed by the `assert!` above).
                    unsafe {
                        y += *self.head_w.get_unchecked(w_off + c)
                            * *head_history.get_unchecked(src_off + c);
                    }
                }
            }

            *out_val = y * self.head_scale;
        }
    }
}

// =============================================================================
// AVX2+FMA kernel for CH=8
// =============================================================================

/// AVX2+FMA SIMD kernel for A2 Head Conv with CH=8.
///
/// Processes `num_frames` frames using T=4 frame-tiling:
/// loads the K=16 weights once per tap and accumulates
/// via broadcast FMA across 4 concurrent `__m256` accumulators.
///
/// At the end of each 4-frame tile, `hsum_avx2` reduces each accumulator,
/// adds `head_b`, and multiplies by `head_scale`.
///
/// # Safety
/// - Requires AVX2+FMA support on x86, or baseline NEON on aarch64. The project
///   targets x86-64-v3; the caller must run on a compatible CPU, as
///   `#[target_feature]` does not check CPU support at runtime.
/// - `head_w` must have at least `K * 8` elements.
/// - `head_history` must have `(ring_mask + 1) * 8` elements.
/// - `output` must have at least `num_frames` elements.
/// - Implicit `num_channels` = 8 (caller must guarantee).
#[expect(
    clippy::too_many_arguments,
    reason = "FFI design or complex DSP kernel signature required by construction"
)]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn head_process_ch8_avx2(
    head_w: &[f32],
    head_b: f32,
    head_scale: f32,
    head_history: &[f32],
    head_write_pos: usize,
    ring_mask: usize,
    num_frames: usize,
    output: &mut [f32],
) {
    let k = A2HeadConv::HEAD_KERNEL_SIZE;
    const T: usize = 4;
    let n_tiled = (num_frames / T) * T;
    let base = head_write_pos.wrapping_sub(num_frames);

    for f in (0..n_tiled).step_by(T) {
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();

        let col_base_f = base.wrapping_add(f);

        for t in 0..k {
            // SAFETY: `t < k` and the contract requires `head_w.len() >= k * 8`,
            // so the 8-f32 unaligned load at `t * 8` is in bounds. The four
            // history loads index `colN * 8` where `colN = ... & ring_mask`, and
            // the contract guarantees `head_history.len() >= (ring_mask + 1) * 8`.
            // All slices are initialized f32; `loadu` does not require alignment.
            // ISA: caller must provide x86-64-v3 (AVX2+FMA) or aarch64 NEON;
            // `target_feature` is not a runtime CPU check.
            unsafe {
                let w_v = _mm256_loadu_ps(head_w.as_ptr().add(t * 8));

                let col0 = col_base_f.wrapping_sub(k - 1 - t) & ring_mask;
                let h0 = _mm256_loadu_ps(head_history.as_ptr().add(col0 * 8));
                a0 = _mm256_fmadd_ps(w_v, h0, a0);

                let col1 = col_base_f.wrapping_add(1).wrapping_sub(k - 1 - t) & ring_mask;
                let h1 = _mm256_loadu_ps(head_history.as_ptr().add(col1 * 8));
                a1 = _mm256_fmadd_ps(w_v, h1, a1);

                let col2 = col_base_f.wrapping_add(2).wrapping_sub(k - 1 - t) & ring_mask;
                let h2 = _mm256_loadu_ps(head_history.as_ptr().add(col2 * 8));
                a2 = _mm256_fmadd_ps(w_v, h2, a2);

                let col3 = col_base_f.wrapping_add(3).wrapping_sub(k - 1 - t) & ring_mask;
                let h3 = _mm256_loadu_ps(head_history.as_ptr().add(col3 * 8));
                a3 = _mm256_fmadd_ps(w_v, h3, a3);
            }
        }

        // SAFETY: `hsum_avx2` reduces only a register and has no memory access.
        // ISA: caller must provide x86-64-v3 (AVX2) or aarch64 NEON;
        // `#[target_feature]` does not itself check CPU support at runtime.
        output[f] = (unsafe { hsum_avx2(a0) } + head_b) * head_scale;
        // SAFETY: `hsum_avx2` reduces only a register and has no memory access;
        // ISA: caller must provide x86-64-v3 (AVX2) or aarch64 NEON.
        output[f + 1] = (unsafe { hsum_avx2(a1) } + head_b) * head_scale;
        // SAFETY: `hsum_avx2` reduces only a register and has no memory access;
        // ISA: caller must provide x86-64-v3 (AVX2) or aarch64 NEON.
        output[f + 2] = (unsafe { hsum_avx2(a2) } + head_b) * head_scale;
        // SAFETY: `hsum_avx2` reduces only a register and has no memory access;
        // ISA: caller must provide x86-64-v3 (AVX2) or aarch64 NEON.
        output[f + 3] = (unsafe { hsum_avx2(a3) } + head_b) * head_scale;
    }

    // Scalar tail for remaining frames (< T)
    for (f, out_val) in output.iter_mut().take(num_frames).enumerate().skip(n_tiled) {
        *out_val = a2_head_single_frame_scalar_ref(
            head_w,
            head_b,
            head_scale,
            8,
            head_history,
            head_write_pos,
            ring_mask,
            num_frames,
            f,
        );
    }
}

// =============================================================================
// SSE+FMA kernel for CH=3
// =============================================================================

/// SSE+FMA SIMD kernel for A2 Head Conv with CH=3.
///
/// Processes `num_frames` frames, one at a time (without frame-tiling),
/// using `_mm_setr_ps` to pack 3 weights + 0 and 3 history values + 0
/// into `__m128` registers, accumulating via `_mm_fmadd_ps` across K=16 taps.
///
/// Final reduction uses `_mm_hadd_ps` × 2 + `_mm_cvtss_f32`,
/// followed by `(y + head_b) * head_scale`.
///
/// # Safety
/// - On x86, requires SSE (x86-64 baseline) and FMA (x86-64-v3 CPU); on
///   aarch64 this kernel maps to baseline NEON. The caller must provide the
///   compatible CPU; `#[target_feature]` does not check CPU support.
/// - `head_w` must have at least `K * 3` elements.
/// - `head_history` must have `(ring_mask + 1) * 3` elements.
/// - `output` must have at least `num_frames` elements.
/// - Implicit `num_channels` = 3 (caller must guarantee).
#[expect(
    clippy::too_many_arguments,
    reason = "FFI design or complex DSP kernel signature required by construction"
)]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn head_process_ch3_sse(
    head_w: &[f32],
    head_b: f32,
    head_scale: f32,
    head_history: &[f32],
    head_write_pos: usize,
    ring_mask: usize,
    num_frames: usize,
    output: &mut [f32],
) {
    let k = A2HeadConv::HEAD_KERNEL_SIZE;
    let base = head_write_pos.wrapping_sub(num_frames);
    let w_ptr = head_w.as_ptr();
    let h_ptr = head_history.as_ptr();

    for (f, out_val) in output.iter_mut().take(num_frames).enumerate() {
        let mut acc = _mm_setzero_ps();
        let col_base = base.wrapping_add(f);

        for t in 0..k {
            let col = col_base.wrapping_sub(k - 1 - t) & ring_mask;
            let src_off = col * 3;
            let w_off = t * 3;

            // SAFETY: `t < k` (so `w_off + 2 < k * 3`) and the contract requires
            // `head_w.len() >= k * 3`; `col <= ring_mask` and the contract
            // requires `head_history.len() >= (ring_mask + 1) * 3`, so
            // `src_off + 2` is in bounds. All reads are initialized f32. ISA:
            // x86 callers must support FMA (x86-64-v3 baseline); aarch64 uses
            // baseline NEON.
            let (w0, w1, w2, h0, h1, h2) = unsafe {
                (
                    *w_ptr.add(w_off),
                    *w_ptr.add(w_off + 1),
                    *w_ptr.add(w_off + 2),
                    *h_ptr.add(src_off),
                    *h_ptr.add(src_off + 1),
                    *h_ptr.add(src_off + 2),
                )
            };

            let w_v = _mm_setr_ps(w0, w1, w2, 0.0);
            let h_v = _mm_setr_ps(h0, h1, h2, 0.0);

            acc = _mm_fmadd_ps(w_v, h_v, acc);
        }

        let hadd1 = _mm_hadd_ps(acc, acc);
        let hadd2 = _mm_hadd_ps(hadd1, hadd1);
        let y = _mm_cvtss_f32(hadd2);

        *out_val = (y + head_b) * head_scale;
    }
}

/// Generic T=4 frame-tiled NEON kernel for `A2HeadConv` when `num_channels >= 4`.
///
/// Covers widths without dedicated CH=3/CH=8 kernels (such as CH=10) as well as
/// non-16 kernel sizes, keeping 4-wide (`vld1q_f32`), 2-wide (`vld1_f32`), and
/// scalar channel tails in one pass per tap.
#[cfg(target_arch = "aarch64")]
#[expect(
    clippy::too_many_arguments,
    reason = "FFI design or complex DSP kernel signature required by construction"
)]
#[target_feature(enable = "neon")]
unsafe fn head_process_generic_neon(
    head_w: &[f32],
    head_b: f32,
    head_scale: f32,
    num_channels: usize,
    kernel_size: usize,
    head_history: &[f32],
    head_write_pos: usize,
    ring_mask: usize,
    num_frames: usize,
    output: &mut [f32],
) {
    use core::arch::aarch64::{
        vaddv_f32, vaddvq_f32, vdup_n_f32, vdupq_n_f32, vfma_f32, vfmaq_f32, vld1_f32, vld1q_f32,
    };

    let ch = num_channels;
    let k = kernel_size;
    let base = head_write_pos.wrapping_sub(num_frames);
    let w_ptr = head_w.as_ptr();
    let h_ptr = head_history.as_ptr();
    let has_pair = (ch & 3) >= 2;
    let has_odd = (ch & 1) != 0;

    const T: usize = 4;
    let n_tiled = (num_frames / T) * T;

    for f in (0..n_tiled).step_by(T) {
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

        let col_base_f = base.wrapping_add(f);
        for t in 0..k {
            let back = k - 1 - t;
            let col0 = col_base_f.wrapping_sub(back) & ring_mask;
            let col1 = col_base_f.wrapping_add(1).wrapping_sub(back) & ring_mask;
            let col2 = col_base_f.wrapping_add(2).wrapping_sub(back) & ring_mask;
            let col3 = col_base_f.wrapping_add(3).wrapping_sub(back) & ring_mask;

            // SAFETY: caller preconditions guarantee `head_w.len() >= k * ch` and
            // `head_history.len() >= (ring_mask + 1) * ch`; `colN <= ring_mask`.
            unsafe {
                let wp = w_ptr.add(t * ch);
                let h0 = h_ptr.add(col0 * ch);
                let h1 = h_ptr.add(col1 * ch);
                let h2 = h_ptr.add(col2 * ch);
                let h3 = h_ptr.add(col3 * ch);

                let mut c = 0usize;
                while c + 4 <= ch {
                    let wv = vld1q_f32(wp.add(c));
                    a0 = vfmaq_f32(a0, wv, vld1q_f32(h0.add(c)));
                    a1 = vfmaq_f32(a1, wv, vld1q_f32(h1.add(c)));
                    a2 = vfmaq_f32(a2, wv, vld1q_f32(h2.add(c)));
                    a3 = vfmaq_f32(a3, wv, vld1q_f32(h3.add(c)));
                    c += 4;
                }
                if has_pair {
                    let wv = vld1_f32(wp.add(c));
                    p0 = vfma_f32(p0, wv, vld1_f32(h0.add(c)));
                    p1 = vfma_f32(p1, wv, vld1_f32(h1.add(c)));
                    p2 = vfma_f32(p2, wv, vld1_f32(h2.add(c)));
                    p3 = vfma_f32(p3, wv, vld1_f32(h3.add(c)));
                    c += 2;
                }
                if has_odd {
                    let ws = *wp.add(c);
                    s0 = ws.mul_add(*h0.add(c), s0);
                    s1 = ws.mul_add(*h1.add(c), s1);
                    s2 = ws.mul_add(*h2.add(c), s2);
                    s3 = ws.mul_add(*h3.add(c), s3);
                }
            }
        }

        let mut y0 = vaddvq_f32(a0);
        let mut y1 = vaddvq_f32(a1);
        let mut y2 = vaddvq_f32(a2);
        let mut y3 = vaddvq_f32(a3);
        if has_pair {
            y0 += vaddv_f32(p0);
            y1 += vaddv_f32(p1);
            y2 += vaddv_f32(p2);
            y3 += vaddv_f32(p3);
        }
        if has_odd {
            y0 += s0;
            y1 += s1;
            y2 += s2;
            y3 += s3;
        }
        output[f] = (y0 + head_b) * head_scale;
        output[f + 1] = (y1 + head_b) * head_scale;
        output[f + 2] = (y2 + head_b) * head_scale;
        output[f + 3] = (y3 + head_b) * head_scale;
    }

    for (f, out_val) in output.iter_mut().take(num_frames).enumerate().skip(n_tiled) {
        let col_base = base.wrapping_add(f);
        let mut a = vdupq_n_f32(0.0);
        let mut p = vdup_n_f32(0.0);
        let mut s = 0.0f32;
        for t in 0..k {
            let col = col_base.wrapping_sub(k - 1 - t) & ring_mask;
            // SAFETY: same length bounds as the tiled loop above.
            unsafe {
                let wp = w_ptr.add(t * ch);
                let hp = h_ptr.add(col * ch);
                let mut c = 0usize;
                while c + 4 <= ch {
                    a = vfmaq_f32(a, vld1q_f32(wp.add(c)), vld1q_f32(hp.add(c)));
                    c += 4;
                }
                if has_pair {
                    p = vfma_f32(p, vld1_f32(wp.add(c)), vld1_f32(hp.add(c)));
                    c += 2;
                }
                if has_odd {
                    s = (*wp.add(c)).mul_add(*hp.add(c), s);
                }
            }
        }
        let mut y = vaddvq_f32(a);
        if has_pair {
            y += vaddv_f32(p);
        }
        if has_odd {
            y += s;
        }
        *out_val = (y + head_b) * head_scale;
    }
}

// =============================================================================
// Scalar reference for parity testing (oracle)
// =============================================================================

/// Scalar reference for a single frame of head convolution.
///
/// Matches `A2HeadConv::process` single-frame logic exactly.
/// Used as an oracle for unit tests and SIMD parity verification.
#[expect(
    clippy::too_many_arguments,
    reason = "FFI design or complex DSP kernel signature required by construction"
)]
pub fn a2_head_single_frame_scalar_ref(
    head_w: &[f32],
    head_b: f32,
    head_scale: f32,
    num_channels: usize,
    head_history: &[f32],
    head_write_pos: usize,
    ring_mask: usize,
    num_frames: usize,
    frame: usize,
) -> f32 {
    let k = A2HeadConv::HEAD_KERNEL_SIZE;
    let base = head_write_pos.wrapping_sub(num_frames);
    let col_base = base.wrapping_add(frame);

    let mut y = head_b;

    for t in 0..k {
        let col = col_base.wrapping_sub(k - 1 - t) & ring_mask;
        let src_off = col * num_channels;
        let w_off = t * num_channels;

        for c in 0..num_channels {
            y += head_w[w_off + c] * head_history[src_off + c];
        }
    }

    y * head_scale
}

/// Scalar reference for a full block of head convolution.
///
/// Computes the head output for `num_frames` using the same algorithm
/// as `A2HeadConv::process`. Useful for validating the block-level path.
#[expect(
    clippy::too_many_arguments,
    reason = "FFI design or complex DSP kernel signature required by construction"
)]
pub fn a2_head_block_scalar_ref(
    head_w: &[f32],
    head_b: f32,
    head_scale: f32,
    num_channels: usize,
    head_history: &[f32],
    head_write_pos: usize,
    ring_mask: usize,
    num_frames: usize,
    output: &mut [f32],
) {
    for (f, out_val) in output.iter_mut().take(num_frames).enumerate() {
        *out_val = a2_head_single_frame_scalar_ref(
            head_w,
            head_b,
            head_scale,
            num_channels,
            head_history,
            head_write_pos,
            ring_mask,
            num_frames,
            f,
        );
    }
}

#[cfg(test)]
#[path = "head_test.rs"]
mod tests;
