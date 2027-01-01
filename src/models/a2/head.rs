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

#[cfg(target_arch = "aarch64")]
mod neon;
mod scalar;
mod simd;

pub use scalar::{a2_head_block_scalar_ref, a2_head_single_frame_scalar_ref};
pub use simd::{head_process_ch3_sse, head_process_ch8_avx2};

#[cfg(target_arch = "aarch64")]
use neon::{head_process_ch3_neon, head_process_ch8_neon, head_process_generic_neon};

use crate::math::common::AlignedVec;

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
    /// Returns the number of heap bytes owned by this A2 head convolution.
    ///
    /// Covers the column-major-per-tap head weight matrix; the bias and scale
    /// are scalars stored inline.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.head_w.memory_bytes()
    }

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
            self.kernel_size > 0,
            "A2HeadConv kernel_size must be positive"
        );
        let required_w = self
            .kernel_size
            .checked_mul(self.num_channels)
            .expect("A2HeadConv weight count overflow");
        assert!(
            self.head_w.len() >= required_w,
            "A2HeadConv head_w shorter than kernel_size * num_channels"
        );
        let required_hist = ring_mask
            .checked_add(1)
            .and_then(|n| n.checked_mul(self.num_channels))
            .expect("A2HeadConv head_history capacity overflow");
        assert!(
            head_history.len() >= required_hist,
            "head_history buffer smaller than ring buffer capacity"
        );

        // Dispatch to SIMD kernels when the canonical A2 kernel size is active.
        if self.kernel_size == Self::HEAD_KERNEL_SIZE {
            match self.num_channels {
                8 => {
                    #[cfg(target_arch = "aarch64")]
                    {
                        // SAFETY: `head_w.len() == 16 * 8` (validated in `new_with_kernel`),
                        // `head_history.len() >= (ring_mask + 1) * 8`, and `output.len() >= num_frames`
                        // (asserted above). NEON is baseline on aarch64.
                        unsafe {
                            head_process_ch8_neon(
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
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        // SAFETY: the x86-64-v3 build target requires a compatible
                        // runtime CPU (AVX2+FMA); this wrapper does not CPUID-check.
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
                }
                3 => {
                    #[cfg(target_arch = "aarch64")]
                    {
                        // SAFETY: `head_w.len() == 16 * 3` (validated in `new_with_kernel`),
                        // `head_history.len() >= (ring_mask + 1) * 3`, and `output.len() >= num_frames`
                        // (asserted above). NEON is baseline on aarch64.
                        unsafe {
                            head_process_ch3_neon(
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
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        // SAFETY: x86-64-v3 requires FMA with baseline SSE; the
                        // wrapper assumes a compatible runtime CPU and does no
                        // CPUID check.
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

#[cfg(test)]
#[path = "head_test.rs"]
mod tests;
