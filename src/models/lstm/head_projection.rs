// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Head projection logic for LSTM models.
//!
//! After quantization removal (SQ3), all head weights are f32 native.
//! On x86_64, head computation uses the 4-lane Kahan accumulator
//! `dot_product_f32_native_kahan4` (O(ε) error class with four independent
//! compensation chains for ILP), inlined in each model's processing kernel.
//! On AArch64, `dot_product_neon` uses dual 4-wide NEON FMA accumulators.

/// Computes the dot product of two equal-length `f32` slices using dual 4-wide
/// AArch64 NEON FMA accumulators (`8` floats per step, plus `4`-wide and scalar
/// tails).
///
/// Fail-closed: iterates up to `a.len().min(b.len())` with no hot-path panics.
///
/// # Safety
/// Requires AArch64 NEON (baseline on `aarch64`).
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn dot_product_neon(a: &[f32], b: &[f32]) -> f32 {
    use core::arch::aarch64::{vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};

    let n = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut k = 0usize;

    // SAFETY: `n <= a.len()` and `n <= b.len()`; loop bounds keep every
    // 4-lane load (`k + 8 <= n`, `k + 4 <= n`) and scalar tail (`k < n`) in-bounds.
    unsafe {
        while k + 8 <= n {
            acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(k)), vld1q_f32(bp.add(k)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(ap.add(k + 4)), vld1q_f32(bp.add(k + 4)));
            k += 8;
        }
        if k + 4 <= n {
            acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(k)), vld1q_f32(bp.add(k)));
            k += 4;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while k < n {
            sum = (*ap.add(k)).mul_add(*bp.add(k), sum);
            k += 1;
        }
        sum
    }
}
