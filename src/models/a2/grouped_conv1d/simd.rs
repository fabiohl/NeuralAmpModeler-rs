// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

// SIMD kernel implementation using specialized parameter lists.
#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]

//! SIMD (AVX2/FMA, NEON) kernels for grouped dilated causal Conv1D.
//!
//! The depthwise kernel reads the tap-major SoA tail (`[kernel][channel]`)
//! appended to [`A2GroupedConv1d::weights`] at load time. It replaces the
//! per-tap 8-lane `_mm256_i32gather_ps` (scalar-emulated on aarch64 and slow on
//! Zen/Intel) with contiguous vector loads. The general grouped kernel keeps
//! the interleaved-4 layout, which already loads each 4-lane block directly.

use super::A2GroupedConv1d;
#[cfg(target_arch = "x86_64")]
use crate::math::common::{prefetch_strategy_2stage, prefetch_strategy_simple};
use crate::models::wavenet::common::MAX_KERNEL;

#[cfg(target_arch = "x86_64")]
use crate::arch::simd::*;

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn load_mixin_4(
    mixin: Option<&[f32]>,
    out_c: usize,
    out_ch: usize,
) -> (f32, f32, f32, f32) {
    // Precondition: validated once at the entry boundary by
    // `A2GroupedConv1d::process_single_frame` and
    // `grouped_conv1d_single_frame_simd` (`mixin.is_none_or(|m| m.len() >= out_ch)`).
    debug_assert!(
        mixin.is_none_or(|m| m.len() >= out_ch),
        "load_mixin_4: mixin len {:?} < out_ch {}",
        mixin.map(|m| m.len()),
        out_ch
    );
    if let Some(m) = mixin {
        if out_c + 3 < out_ch {
            // SAFETY: `out_c + 3 < out_ch` and the caller guarantees
            // `m.len() >= out_ch`, so all four unchecked reads are in bounds.
            unsafe {
                (
                    *m.get_unchecked(out_c),
                    *m.get_unchecked(out_c + 1),
                    *m.get_unchecked(out_c + 2),
                    *m.get_unchecked(out_c + 3),
                )
            }
        } else {
            let mut v = [0.0f32; 4];
            for (i, val) in v.iter_mut().enumerate() {
                if out_c + i < out_ch {
                    // SAFETY: `out_c + i < out_ch <= m.len()`.
                    *val = unsafe { *m.get_unchecked(out_c + i) };
                }
            }
            (v[0], v[1], v[2], v[3])
        }
    } else {
        (0.0, 0.0, 0.0, 0.0)
    }
}

/// Builds the tap pointer table once per frame.
///
/// # Safety
/// Same contract as the kernels: `layer_buffer` must cover every dilated tap
/// of `frame_idx`, and `kernel <= MAX_KERNEL`.
#[inline(always)]
unsafe fn build_tap_ptrs(
    layer_buffer: &[f32],
    frame_idx: usize,
    in_ch: usize,
    kernel: usize,
    dilation: usize,
) -> [*const f32; MAX_KERNEL] {
    let mut tap_ptrs = [core::ptr::null::<f32>(); MAX_KERNEL];
    let k_limit = kernel.min(MAX_KERNEL);
    for (k, tap) in tap_ptrs.iter_mut().enumerate().take(k_limit) {
        let offset = (dilation as isize) * ((k as isize) + 1 - (kernel as isize));
        let in_start = ((frame_idx as isize) + offset) as usize * in_ch;
        // SAFETY: the caller's assertions prove the tap base is in bounds.
        *tap = unsafe { layer_buffer.as_ptr().add(in_start) };
        // x86 prefetch policy was measured there; it is a scheduling barrier
        // on aarch64 (`prfm` inline asm) and is not emitted in these kernels.
        #[cfg(target_arch = "x86_64")]
        {
            let step = dilation * in_ch;
            if dilation >= 128 {
                prefetch_strategy_2stage(*tap, step, k, kernel, dilation);
            } else {
                prefetch_strategy_simple(*tap, step, k, kernel, dilation);
            }
        }
    }
    tap_ptrs
}

/// Depthwise convolution optimized path (groups == in_ch == out_ch).
///
/// When every channel is its own group, each output channel is a single-tap
/// convolution over the matching input channel. The tap-major depthwise
/// layout (`[kernel][channel]`) makes eight consecutive channel weights a
/// single contiguous load.
///
/// # Safety
/// `conv.groups == conv.in_ch == conv.out_ch`, `conv.kernel <= MAX_KERNEL`, and
/// `frame_idx >= conv.dilation * (conv.kernel - 1)`. `out_frame.len() >=
/// conv.out_ch`. `layer_buffer` must contain each complete `conv.in_ch`-wide tap
/// row through `(frame_idx + 1) * conv.in_ch`. For the depthwise SoA weights, the
/// caller must ensure `conv.weights.len() >= conv.total_blocks * 4 *
/// conv.in_per_group * conv.kernel + conv.kernel * conv.in_ch`; when
/// `conv.do_bias`, `conv.bias.len() >= conv.out_ch`. On x86, the CPU must support
/// AVX2+FMA (project target x86-64-v3); aarch64 uses baseline NEON.
/// `#[target_feature]` does not check CPU support at runtime.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub(crate) unsafe fn process_single_frame_depthwise_avx2(
    conv: &A2GroupedConv1d,
    layer_buffer: &[f32],
    out_frame: &mut [f32],
    frame_idx: usize,
) {
    debug_assert_eq!(conv.groups, conv.in_ch);
    debug_assert_eq!(conv.groups, conv.out_ch);
    debug_assert_eq!(conv.in_per_group, 1);
    debug_assert_eq!(conv.out_per_group, 1);
    // SAFETY-CRITICAL: `frame_idx`/`layer_buffer` gate raw pointer arithmetic
    // (`layer_buffer.as_ptr().add(in_start)` below, with `in_start` derived
    // from `frame_idx` via signed-then-unsigned arithmetic that wraps to a
    // huge offset if `frame_idx` is too small). Must be `assert!`, not
    // `debug_assert!` — eliding this check in release does not fail cleanly,
    // it produces an out-of-bounds pointer dereference (confirmed SIGSEGV in
    // the sibling `grouped_conv1d_single_frame_simd`, same pattern.
    assert!(
        out_frame.len() >= conv.out_ch,
        "depthwise: out_frame len {} < out_ch {}",
        out_frame.len(),
        conv.out_ch
    );
    assert!(
        frame_idx >= conv.dilation * (conv.kernel.saturating_sub(1)),
        "depthwise: frame_idx {} < lookback {}",
        frame_idx,
        conv.dilation * (conv.kernel.saturating_sub(1))
    );
    assert!(
        layer_buffer.len() > frame_idx * conv.in_ch,
        "depthwise: layer_buffer len {} <= frame_idx {} * in_ch {}",
        layer_buffer.len(),
        frame_idx,
        conv.in_ch
    );

    // F-RES2-10: checked in release at `A2GroupedConv1d::process_single_frame`;
    // debug net preserved here when called directly.
    debug_assert!(
        layer_buffer.len() >= (frame_idx + 1) * conv.in_ch,
        "depthwise: layer_buffer len {} < (frame_idx {} + 1) * in_ch {} \
         (8-lane load upper bound)",
        layer_buffer.len(),
        frame_idx,
        conv.in_ch
    );

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: the release assertions above check `out_frame` length,
        // `frame_idx` lookback, and tap starts; the unsafe caller contract also
        // requires every tap row to contain the full `in_ch` width. The caller
        // passes a depthwise `conv` (`groups == in_ch == out_ch`). ISA: NEON is
        // baseline on aarch64 (the target-feature attribute is not a CPU check).
        unsafe {
            process_single_frame_depthwise_neon(conv, layer_buffer, out_frame, frame_idx);
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: the release assertions above check `out_frame` length,
        // `frame_idx` lookback, and tap starts; the unsafe caller contract also
        // requires every tap row to contain the full `in_ch` width. The caller
        // passes a depthwise `conv`; `tap_ptrs` is built under the same contract.
        // ISA: caller must provide x86-64-v3 (AVX2+FMA); `#[target_feature]` is
        // not a runtime CPU check.
        unsafe {
            let ch = conv.in_ch;
            let kernel = conv.kernel;
            // SAFETY: the release assertions above guarantee every tap of
            // `frame_idx` is in bounds and `kernel <= MAX_KERNEL`.
            let tap_ptrs = build_tap_ptrs(layer_buffer, frame_idx, ch, kernel, conv.dilation);

            // Depthwise layout: `[kernel][channel]`, appended after the
            // interleaved general block.
            let soa_base = conv.total_blocks * 4 * conv.in_per_group * conv.kernel;
            let w_ptr = conv.weights.as_ptr().add(soa_base);
            let bias_ptr = conv.bias.as_ptr();
            let ch8 = ch & !7;

            let mut c = 0;
            while c < ch8 {
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut k = 0;
                while k + 1 < kernel {
                    let tap0 = *tap_ptrs.get_unchecked(k);
                    let wv0 = _mm256_loadu_ps(w_ptr.add(k * ch + c));
                    let sv0 = _mm256_loadu_ps(tap0.add(c));
                    acc0 = _mm256_fmadd_ps(wv0, sv0, acc0);

                    let tap1 = *tap_ptrs.get_unchecked(k + 1);
                    let wv1 = _mm256_loadu_ps(w_ptr.add((k + 1) * ch + c));
                    let sv1 = _mm256_loadu_ps(tap1.add(c));
                    acc1 = _mm256_fmadd_ps(wv1, sv1, acc1);

                    k += 2;
                }
                if k < kernel {
                    let tap = *tap_ptrs.get_unchecked(k);
                    let wv = _mm256_loadu_ps(w_ptr.add(k * ch + c));
                    let sv = _mm256_loadu_ps(tap.add(c));
                    acc0 = _mm256_fmadd_ps(wv, sv, acc0);
                }
                let mut acc = _mm256_add_ps(acc0, acc1);

                if conv.do_bias {
                    let bv = _mm256_loadu_ps(bias_ptr.add(c));
                    acc = _mm256_add_ps(acc, bv);
                }

                _mm256_storeu_ps(out_frame.as_mut_ptr().add(c), acc);
                c += 8;
            }

            for c in c..ch {
                let mut acc = 0.0f32;
                for k in 0..kernel {
                    let tap = *tap_ptrs.get_unchecked(k);
                    let w = *w_ptr.add(k * ch + c);
                    let s = *tap.add(c);
                    acc += w * s;
                }

                if conv.do_bias {
                    acc += *conv.bias.get_unchecked(c);
                }

                *out_frame.get_unchecked_mut(c) = acc;
            }
        }
    }
}

/// aarch64 depthwise kernel: four independent FMA chains (low/high half of
/// the 8-lane block, even/odd tap trees), identical reduction order to the
/// x86 kernel (`even + odd`, then bias).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn process_single_frame_depthwise_neon(
    conv: &A2GroupedConv1d,
    layer_buffer: &[f32],
    out_frame: &mut [f32],
    frame_idx: usize,
) {
    use core::arch::aarch64::*;

    let ch = conv.in_ch;
    let kernel = conv.kernel;
    // SAFETY: the caller's release assertions guarantee every tap of
    // `frame_idx` is in bounds and `kernel <= MAX_KERNEL`.
    let tap_ptrs = unsafe { build_tap_ptrs(layer_buffer, frame_idx, ch, kernel, conv.dilation) };

    // Depthwise layout: `[kernel][channel]`, appended after the interleaved
    // general block.
    let soa_base = conv.total_blocks * 4 * conv.in_per_group * conv.kernel;
    // SAFETY: the caller/`assert!`s guarantee `weights` covers the interleaved
    // block plus this depthwise layout, so `soa_base` stays within `weights`.
    let w_ptr = unsafe { conv.weights.as_ptr().add(soa_base) };
    let bias_ptr = conv.bias.as_ptr();
    let out_ptr = out_frame.as_mut_ptr();
    let ch8 = ch & !7;

    let mut c = 0;
    while c < ch8 {
        // SAFETY: `c + 7 < ch` and `k < kernel`; the tap table and `w_ptr`
        // cover every depthwise weight/sample of the block. ISA: NEON is the
        // aarch64 baseline (`#[target_feature]` is not a runtime check).
        unsafe {
            let mut even_lo = vdupq_n_f32(0.0);
            let mut even_hi = vdupq_n_f32(0.0);
            let mut odd_lo = vdupq_n_f32(0.0);
            let mut odd_hi = vdupq_n_f32(0.0);
            let mut k = 0;
            while k + 1 < kernel {
                let tap0 = *tap_ptrs.get_unchecked(k);
                let w0_lo = vld1q_f32(w_ptr.add(k * ch + c));
                let w0_hi = vld1q_f32(w_ptr.add(k * ch + c + 4));
                let s0_lo = vld1q_f32(tap0.add(c));
                let s0_hi = vld1q_f32(tap0.add(c + 4));
                even_lo = vfmaq_f32(even_lo, w0_lo, s0_lo);
                even_hi = vfmaq_f32(even_hi, w0_hi, s0_hi);

                let tap1 = *tap_ptrs.get_unchecked(k + 1);
                let w1_lo = vld1q_f32(w_ptr.add((k + 1) * ch + c));
                let w1_hi = vld1q_f32(w_ptr.add((k + 1) * ch + c + 4));
                let s1_lo = vld1q_f32(tap1.add(c));
                let s1_hi = vld1q_f32(tap1.add(c + 4));
                odd_lo = vfmaq_f32(odd_lo, w1_lo, s1_lo);
                odd_hi = vfmaq_f32(odd_hi, w1_hi, s1_hi);

                k += 2;
            }
            if k < kernel {
                let tap = *tap_ptrs.get_unchecked(k);
                let w_lo = vld1q_f32(w_ptr.add(k * ch + c));
                let w_hi = vld1q_f32(w_ptr.add(k * ch + c + 4));
                let s_lo = vld1q_f32(tap.add(c));
                let s_hi = vld1q_f32(tap.add(c + 4));
                even_lo = vfmaq_f32(even_lo, w_lo, s_lo);
                even_hi = vfmaq_f32(even_hi, w_hi, s_hi);
            }

            let mut acc_lo = vaddq_f32(even_lo, odd_lo);
            let mut acc_hi = vaddq_f32(even_hi, odd_hi);
            if conv.do_bias {
                acc_lo = vaddq_f32(acc_lo, vld1q_f32(bias_ptr.add(c)));
                acc_hi = vaddq_f32(acc_hi, vld1q_f32(bias_ptr.add(c + 4)));
            }
            vst1q_f32(out_ptr.add(c), acc_lo);
            vst1q_f32(out_ptr.add(c + 4), acc_hi);
        }
        c += 8;
    }

    for c in c..ch {
        // SAFETY: `c < ch` and `k < kernel`; the tap table, weights, bias, and
        // output cover the depthwise scalar-tail accesses. ISA: NEON is the
        // aarch64 baseline (`#[target_feature]` is not a runtime check).
        unsafe {
            let mut acc = 0.0f32;
            for k in 0..kernel {
                let tap = *tap_ptrs.get_unchecked(k);
                let w = *w_ptr.add(k * ch + c);
                let s = *tap.add(c);
                acc += w * s;
            }
            if conv.do_bias {
                acc += *conv.bias.get_unchecked(c);
            }
            *out_frame.get_unchecked_mut(c) = acc;
        }
    }
}

/// Grouped dilated conv — one frame, `groups > 1` (and not depthwise).
///
/// # Safety
/// - `out_frame.len() >= conv.out_ch`; `mixin` is `None` or has at least
///   `conv.out_ch` initialized f32 elements.
/// - `conv.kernel <= MAX_KERNEL` and `frame_idx >= conv.dilation *
///   (conv.kernel - 1)`.
/// - `layer_buffer` must contain every complete `conv.in_ch`-wide tap row for
///   the dilated lookback through `(frame_idx + 1) * conv.in_ch` elements.
/// - The constructed weight layout must be intact:
///   `conv.weights.len() >= conv.total_blocks * 4 * conv.in_per_group *
///   conv.kernel`; when `conv.do_bias`, `conv.bias.len() >= conv.out_ch`.
/// - The CPU must support AVX2+FMA on x86 (the project targets x86-64-v3) or
///   baseline NEON on aarch64; `#[target_feature]` does not check CPU support.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn grouped_conv1d_single_frame_simd(
    conv: &A2GroupedConv1d,
    layer_buffer: &[f32],
    out_frame: &mut [f32],
    frame_idx: usize,
    mixin: Option<&[f32]>,
) {
    // SAFETY-CRITICAL: `frame_idx`/`layer_buffer` gate raw pointer arithmetic
    // (`layer_buffer.as_ptr().add(in_start)` below, with `in_start` derived
    // from `frame_idx` via signed-then-unsigned arithmetic that wraps to a
    // huge offset if `frame_idx` is too small). Must be `assert!`, not
    // `debug_assert!` — confirmed to cause a SIGSEGV in release when this
    // check was elided.
    assert!(
        out_frame.len() >= conv.out_ch,
        "simd: out_frame len {} < out_ch {}",
        out_frame.len(),
        conv.out_ch
    );
    assert!(
        frame_idx >= conv.dilation * (conv.kernel.saturating_sub(1)),
        "simd: frame_idx {} < lookback {}",
        frame_idx,
        conv.dilation * (conv.kernel.saturating_sub(1))
    );
    assert!(
        layer_buffer.len() > frame_idx * conv.in_ch,
        "simd: layer_buffer len {} <= frame_idx {} * in_ch {}",
        layer_buffer.len(),
        frame_idx,
        conv.in_ch
    );
    assert!(
        mixin.is_none_or(|m| m.len() >= conv.out_ch),
        "simd: mixin len {:?} < out_ch {}",
        mixin.map(|m| m.len()),
        conv.out_ch
    );

    // F-RES2-10: checked in release at `A2GroupedConv1d::process_single_frame`;
    // debug net preserved here when called directly.
    debug_assert!(
        layer_buffer.len() >= (frame_idx + 1) * conv.in_ch,
        "simd: layer_buffer len {} < (frame_idx {} + 1) * in_ch {} (channel row bound)",
        layer_buffer.len(),
        frame_idx,
        conv.in_ch
    );

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: the release assertions above check `out_frame` length,
        // `frame_idx` lookback, tap starts, and `mixin` length; the unsafe
        // caller contract supplies every full input row and the tap table
        // accesses remain within them. ISA: NEON is baseline on aarch64
        // (`#[target_feature]` is not a runtime CPU check).
        unsafe {
            grouped_conv1d_single_frame_neon(conv, layer_buffer, out_frame, frame_idx, mixin);
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: the release-active `assert!`s above check `out_frame` length,
        // `frame_idx` lookback, tap starts, and `mixin` length; the unsafe
        // caller contract supplies every full input row. The tap table, weight
        // slices, bias, mixin, and output are indexed within those extents.
        // ISA: caller must provide x86-64-v3-compatible CPU (AVX2+FMA);
        // `#[target_feature]` is not a runtime CPU check.
        unsafe {
            let in_per_group = conv.in_per_group;
            let kernel = conv.kernel;
            let dilation = conv.dilation;
            let num_blocks_per_group = conv.num_blocks_per_group;

            let mut tap_ptrs = [core::ptr::null::<f32>(); MAX_KERNEL];
            let k_limit = kernel.min(MAX_KERNEL);
            for (k, tap) in tap_ptrs.iter_mut().enumerate().take(k_limit) {
                let offset = (dilation as isize) * ((k as isize) + 1 - (kernel as isize));
                let in_start = ((frame_idx as isize) + offset) as usize * conv.in_ch;
                // SAFETY: the release asserts above prove the tap base is in bounds.
                *tap = layer_buffer.as_ptr().add(in_start);
                let step = dilation * conv.in_ch;
                if dilation >= 128 {
                    prefetch_strategy_2stage(*tap, step, k, kernel, dilation);
                } else {
                    prefetch_strategy_simple(*tap, step, k, kernel, dilation);
                }
            }

            let w_ptr = conv.weights.as_ptr();

            for g in 0..conv.groups {
                let group_in_start = g * in_per_group;
                let group_out_start = g * conv.out_per_group;
                let wk_group_base = g * (num_blocks_per_group * kernel * in_per_group * 4);

                for b in 0..num_blocks_per_group {
                    let out_c = group_out_start + b * 4;
                    let (mu0, mu1, mu2, mu3) = load_mixin_4(mixin, out_c, conv.out_ch);

                    let mut acc = if conv.do_bias {
                        _mm_setr_ps(
                            *conv.bias.get_unchecked(out_c) + mu0,
                            if out_c + 1 < conv.out_ch {
                                *conv.bias.get_unchecked(out_c + 1)
                            } else {
                                0.0
                            } + mu1,
                            if out_c + 2 < conv.out_ch {
                                *conv.bias.get_unchecked(out_c + 2)
                            } else {
                                0.0
                            } + mu2,
                            if out_c + 3 < conv.out_ch {
                                *conv.bias.get_unchecked(out_c + 3)
                            } else {
                                0.0
                            } + mu3,
                        )
                    } else {
                        _mm_setr_ps(mu0, mu1, mu2, mu3)
                    };

                    for ik in 0..kernel {
                        let tap = *tap_ptrs.get_unchecked(ik);
                        for ic in 0..in_per_group {
                            let w_base = wk_group_base
                                + b * (kernel * in_per_group * 4)
                                + ik * (in_per_group * 4)
                                + ic * 4;
                            let wv = _mm_loadu_ps(w_ptr.add(w_base));
                            let sv = _mm_set1_ps(*tap.add(group_in_start + ic));
                            acc = _mm_fmadd_ps(wv, sv, acc);
                        }
                    }

                    if out_c + 3 < conv.out_ch {
                        _mm_storeu_ps(out_frame.as_mut_ptr().add(out_c), acc);
                    } else {
                        // SAFETY: `transmute` from __m128 to [f32; 4] is a
                        // no-op at the ABI level (both are 128-bit types with
                        // the same alignment). This is the standard idiom for
                        // extracting individual lanes from an XMM/NEON register
                        // for edge-case write-back when out_ch is not a
                        // multiple of 4.
                        let r = core::mem::transmute::<__m128, [f32; 4]>(acc);
                        for (lane, &val) in r.iter().enumerate() {
                            if out_c + lane < conv.out_ch {
                                *out_frame.get_unchecked_mut(out_c + lane) = val;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// aarch64 grouped kernel: processes four independent 4-lane output blocks
/// per iteration, giving four `vfmaq_f32` chains. Accumulation order per
/// output lane is unchanged (`k` ascending, then `ic` ascending).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn grouped_conv1d_single_frame_neon(
    conv: &A2GroupedConv1d,
    layer_buffer: &[f32],
    out_frame: &mut [f32],
    frame_idx: usize,
    mixin: Option<&[f32]>,
) {
    use core::arch::aarch64::*;

    let in_per_group = conv.in_per_group;
    let kernel = conv.kernel;
    let num_blocks = conv.num_blocks_per_group;
    // SAFETY: the caller's release assertions guarantee every tap of
    // `frame_idx` is in bounds and `kernel <= MAX_KERNEL`.
    let tap_ptrs =
        unsafe { build_tap_ptrs(layer_buffer, frame_idx, conv.in_ch, kernel, conv.dilation) };
    let w_ptr = conv.weights.as_ptr();
    let out_ptr = out_frame.as_mut_ptr();

    let mut block = 0usize;
    while block + 4 <= conv.total_blocks {
        let b0 = block % num_blocks;
        let b1 = (block + 1) % num_blocks;
        let b2 = (block + 2) % num_blocks;
        let b3 = (block + 3) % num_blocks;
        let g0 = block / num_blocks;
        let g1 = (block + 1) / num_blocks;
        let g2 = (block + 2) / num_blocks;
        let g3 = (block + 3) / num_blocks;

        let out0 = g0 * conv.out_per_group + b0 * 4;
        let out1 = g1 * conv.out_per_group + b1 * 4;
        let out2 = g2 * conv.out_per_group + b2 * 4;
        let out3 = g3 * conv.out_per_group + b3 * 4;

        // Interleaved-4 base of (group, block) at `k = 0, ic = 0`.
        let w0 = g0 * (num_blocks * kernel * in_per_group * 4) + b0 * (kernel * in_per_group * 4);
        let w1 = g1 * (num_blocks * kernel * in_per_group * 4) + b1 * (kernel * in_per_group * 4);
        let w2 = g2 * (num_blocks * kernel * in_per_group * 4) + b2 * (kernel * in_per_group * 4);
        let w3 = g3 * (num_blocks * kernel * in_per_group * 4) + b3 * (kernel * in_per_group * 4);

        let in0 = g0 * in_per_group;
        let in1 = g1 * in_per_group;
        let in2 = g2 * in_per_group;
        let in3 = g3 * in_per_group;

        // SAFETY: `out0..out3` are the starting channel indices of four
        // blocks in `0..conv.total_blocks`. `mixin` (when `Some`) is
        // release-asserted at entry to have `>= conv.out_ch` elements, and
        // `conv.bias` is allocated with `conv.out_ch` elements when
        // constructed with a matching `raw_bias` slice (the loader and
        // `neon_init_acc` require `bias.len() >= conv.out_ch` whenever
        // `do_bias` is true).
        let (mut acc0, mut acc1, mut acc2, mut acc3) = unsafe {
            (
                neon_init_acc(conv, mixin, out0),
                neon_init_acc(conv, mixin, out1),
                neon_init_acc(conv, mixin, out2),
                neon_init_acc(conv, mixin, out3),
            )
        };

        for k in 0..kernel {
            // SAFETY: `k < kernel`; the tap table, weights, and input taps cover
            // every `k`/`ic` access for the four blocks. ISA: NEON is the
            // aarch64 baseline (`#[target_feature]` is not a runtime check).
            unsafe {
                let tap = *tap_ptrs.get_unchecked(k);
                let k_off = k * in_per_group * 4;
                for ic in 0..in_per_group {
                    let off = k_off + ic * 4;
                    let h0 = vdupq_n_f32(*tap.add(in0 + ic));
                    let h1 = vdupq_n_f32(*tap.add(in1 + ic));
                    let h2 = vdupq_n_f32(*tap.add(in2 + ic));
                    let h3 = vdupq_n_f32(*tap.add(in3 + ic));
                    acc0 = vfmaq_f32(acc0, vld1q_f32(w_ptr.add(w0 + off)), h0);
                    acc1 = vfmaq_f32(acc1, vld1q_f32(w_ptr.add(w1 + off)), h1);
                    acc2 = vfmaq_f32(acc2, vld1q_f32(w_ptr.add(w2 + off)), h2);
                    acc3 = vfmaq_f32(acc3, vld1q_f32(w_ptr.add(w3 + off)), h3);
                }
            }
        }

        // SAFETY: `out_ptr` derives from `out_frame`, which is
        // release-asserted to have `>= conv.out_ch` elements, and
        // `neon_store_acc` bounds-checks partial final blocks against
        // `conv.out_ch`.
        unsafe {
            neon_store_acc(conv, out_ptr, out0, acc0);
            neon_store_acc(conv, out_ptr, out1, acc1);
            neon_store_acc(conv, out_ptr, out2, acc2);
            neon_store_acc(conv, out_ptr, out3, acc3);
        }
        block += 4;
    }

    while block < conv.total_blocks {
        let g = block / num_blocks;
        let b = block % num_blocks;
        let out_c = g * conv.out_per_group + b * 4;
        let w_base = g * (num_blocks * kernel * in_per_group * 4) + b * (kernel * in_per_group * 4);
        let in_base = g * in_per_group;

        // SAFETY: `out_c` is the starting channel of `block < conv.total_blocks`;
        // `mixin` (if `Some`) is release-asserted to have `>= conv.out_ch`
        // elements, and `conv.bias` holds `>= conv.out_ch` elements when
        // `do_bias` is enabled.
        let mut acc = unsafe { neon_init_acc(conv, mixin, out_c) };
        for k in 0..kernel {
            // SAFETY: `k < kernel`; the tap table, weights, and input taps cover
            // every `k`/`ic` access for this block. ISA: NEON is the aarch64
            // baseline (`#[target_feature]` is not a runtime check).
            unsafe {
                let tap = *tap_ptrs.get_unchecked(k);
                let k_off = k * in_per_group * 4;
                for ic in 0..in_per_group {
                    let off = k_off + ic * 4;
                    let h = vdupq_n_f32(*tap.add(in_base + ic));
                    acc = vfmaq_f32(acc, vld1q_f32(w_ptr.add(w_base + off)), h);
                }
            }
        }
        // SAFETY: `out_ptr` points to `out_frame` (`len >= conv.out_ch`,
        // release-asserted), and `neon_store_acc` writes at most up to
        // `conv.out_ch`.
        unsafe { neon_store_acc(conv, out_ptr, out_c, acc) };
        block += 1;
    }
}

/// Initializes a 4-lane accumulator exactly like the x86 kernel:
/// `bias + mixin` when the block is fully in range, lane-wise otherwise.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_init_acc(
    conv: &A2GroupedConv1d,
    mixin: Option<&[f32]>,
    out_c: usize,
) -> core::arch::aarch64::float32x4_t {
    use core::arch::aarch64::*;

    let out_ch = conv.out_ch;
    let m = mixin.map(|m| m.as_ptr());
    if out_c + 3 < out_ch {
        // SAFETY: `out_c + 3 < out_ch`; `conv.bias` has `>= out_ch` elements
        // when `do_bias`, and `mixin` (if present) has `>= out_ch` elements, so
        // the 4-lane loads are in bounds. NEON is the `aarch64` baseline.
        unsafe {
            let mut acc = if conv.do_bias {
                vld1q_f32(conv.bias.as_ptr().add(out_c))
            } else {
                vdupq_n_f32(0.0)
            };
            if let Some(mp) = m {
                acc = vaddq_f32(acc, vld1q_f32(mp.add(out_c)));
            }
            acc
        }
    } else {
        let mut lanes = [0.0f32; 4];
        for (lane, slot) in lanes.iter_mut().enumerate() {
            let idx = out_c + lane;
            if idx < out_ch {
                let mut v = if conv.do_bias {
                    // SAFETY: `idx < out_ch` and `bias.len() >= out_ch`.
                    unsafe { *conv.bias.get_unchecked(idx) }
                } else {
                    0.0
                };
                if let Some(mp) = m {
                    // SAFETY: `idx < out_ch` and `mixin.len() >= out_ch`.
                    v += unsafe { *mp.add(idx) };
                }
                *slot = v;
            }
        }
        // SAFETY: `lanes` is a live stack-local `[f32; 4]`; the unaligned NEON
        // load stays within it.
        unsafe { vld1q_f32(lanes.as_ptr()) }
    }
}

/// Stores a 4-lane accumulator, writing only the valid lanes of a partial
/// final block.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_store_acc(
    conv: &A2GroupedConv1d,
    out_ptr: *mut f32,
    out_c: usize,
    acc: core::arch::aarch64::float32x4_t,
) {
    use core::arch::aarch64::*;

    if out_c + 3 < conv.out_ch {
        // SAFETY: `out_c + 3 < conv.out_ch` and `out_ptr` covers `out_frame`
        // (`len >= out_ch`), so the 4-lane store is in bounds. ISA: NEON is the
        // aarch64 baseline.
        unsafe { vst1q_f32(out_ptr.add(out_c), acc) };
    } else {
        let mut lanes = [0.0f32; 4];
        // SAFETY: `lanes` is a live stack-local `[f32; 4]` and the store stays
        // within it.
        unsafe { vst1q_f32(lanes.as_mut_ptr(), acc) };
        for (lane, &val) in lanes.iter().enumerate() {
            if out_c + lane < conv.out_ch {
                // SAFETY: `out_c + lane < out_ch` and `out_ptr` covers
                // `out_frame`.
                unsafe { *out_ptr.add(out_c + lane) = val };
            }
        }
    }
}

/// Frame-tiled (T=8) AArch64 NEON block convolution for grouped and depthwise
/// dilated causal Conv1D (`mixin = None`).
///
/// Reuses every weight vector across 8 consecutive output frames (`8×` lower
/// weight load traffic and tap address arithmetic than single-frame dispatch)
/// and feeds directly into `WaveNetA2Dyn`'s chunk-batched NEON post-conv.
///
/// Fail-closed on any out-of-bounds buffer or invalid geometry (zero panics
/// in the RT hot path).
#[cfg(target_arch = "aarch64")]
#[inline(never)]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn process_block_no_mixin_neon(
    conv: &A2GroupedConv1d,
    layer_buffer: &[f32],
    z_out: &mut [f32],
    frame_start: usize,
    num_frames: usize,
) {
    let in_ch = conv.in_ch;
    let out_ch = conv.out_ch;
    let kernel = conv.kernel;
    let dilation = conv.dilation;
    if num_frames == 0 || in_ch == 0 || out_ch == 0 || kernel == 0 || kernel > MAX_KERNEL {
        return;
    }
    let lookback = match kernel.checked_sub(1).and_then(|k| k.checked_mul(dilation)) {
        Some(lb) if frame_start >= lb => lb,
        _ => return,
    };
    let _ = lookback;
    let total_frames = match frame_start.checked_add(num_frames) {
        Some(n) => n,
        None => return,
    };
    let needed_buf = match total_frames.checked_mul(in_ch) {
        Some(n) => n,
        None => return,
    };
    let needed_out = match num_frames.checked_mul(out_ch) {
        Some(n) => n,
        None => return,
    };
    if layer_buffer.len() < needed_buf
        || z_out.len() < needed_out
        || (conv.do_bias && conv.bias.len() < out_ch)
    {
        return;
    }

    if conv.groups == in_ch && conv.groups == out_ch {
        // SAFETY: slice bounds validated above; depthwise SoA extent validated inside.
        unsafe {
            process_block_depthwise_t8_neon(conv, layer_buffer, z_out, frame_start, num_frames);
        }
    } else {
        // SAFETY: slice bounds validated above; interleaved weight extent validated inside.
        unsafe {
            process_block_grouped_t8_neon(conv, layer_buffer, z_out, frame_start, num_frames);
        }
    }
}

/// T=8 frame-tiled AArch64 NEON depthwise Conv1D (`groups == in_ch == out_ch`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn process_block_depthwise_t8_neon(
    conv: &A2GroupedConv1d,
    layer_buffer: &[f32],
    z_out: &mut [f32],
    frame_start: usize,
    num_frames: usize,
) {
    use core::arch::aarch64::{
        float32x2_t, float32x4_t, vdup_n_f32, vdupq_n_f32, vfma_f32, vfmaq_f32, vld1_f32,
        vld1q_f32, vst1_f32, vst1q_f32,
    };

    let ch = conv.in_ch;
    let kernel = conv.kernel;
    let d = conv.dilation as isize;
    let k_i = kernel as isize;
    let soa_base = match conv
        .total_blocks
        .checked_mul(4)
        .and_then(|v| v.checked_mul(conv.in_per_group))
        .and_then(|v| v.checked_mul(kernel))
    {
        Some(v) => v,
        None => return,
    };
    let soa_end = match kernel.checked_mul(ch).and_then(|v| soa_base.checked_add(v)) {
        Some(v) if v <= conv.weights.len() => v,
        _ => return,
    };
    let _ = soa_end;

    // SAFETY: `layer_buffer`, `z_out`, `bias`, and depthwise SoA weights are bounds-checked above.
    unsafe {
        let buf = layer_buffer.as_ptr();
        let w_ptr = conv.weights.as_ptr().add(soa_base);
        let bias_ptr = conv.bias.as_ptr();
        let z_ptr = z_out.as_mut_ptr();
        let do_bias = conv.do_bias;

        const T: usize = 8;
        let n_tiled = num_frames & !7;

        let mut f = 0usize;
        while f < n_tiled {
            let frame0 = (frame_start + f) as isize;
            let mut c = 0usize;

            while c + 8 <= ch {
                let (b_lo, b_hi) = if do_bias {
                    (vld1q_f32(bias_ptr.add(c)), vld1q_f32(bias_ptr.add(c + 4)))
                } else {
                    (vdupq_n_f32(0.0), vdupq_n_f32(0.0))
                };
                let mut a_lo: [float32x4_t; T] = [b_lo; T];
                let mut a_hi: [float32x4_t; T] = [b_hi; T];

                for k in 0..kernel {
                    let tap0 = (frame0 - d * (k_i - 1 - k as isize)) as usize;
                    let hb = buf.add(tap0 * ch + c);
                    let w_lo = vld1q_f32(w_ptr.add(k * ch + c));
                    let w_hi = vld1q_f32(w_ptr.add(k * ch + c + 4));
                    for j in 0..T {
                        let p = hb.add(j * ch);
                        a_lo[j] = vfmaq_f32(a_lo[j], w_lo, vld1q_f32(p));
                        a_hi[j] = vfmaq_f32(a_hi[j], w_hi, vld1q_f32(p.add(4)));
                    }
                }
                for j in 0..T {
                    let dst = z_ptr.add((f + j) * ch + c);
                    vst1q_f32(dst, a_lo[j]);
                    vst1q_f32(dst.add(4), a_hi[j]);
                }
                c += 8;
            }

            while c + 4 <= ch {
                let b0 = if do_bias {
                    vld1q_f32(bias_ptr.add(c))
                } else {
                    vdupq_n_f32(0.0)
                };
                let mut a: [float32x4_t; T] = [b0; T];
                for k in 0..kernel {
                    let tap0 = (frame0 - d * (k_i - 1 - k as isize)) as usize;
                    let hb = buf.add(tap0 * ch + c);
                    let wv = vld1q_f32(w_ptr.add(k * ch + c));
                    for (j, acc) in a.iter_mut().enumerate() {
                        *acc = vfmaq_f32(*acc, wv, vld1q_f32(hb.add(j * ch)));
                    }
                }
                for (j, &acc) in a.iter().enumerate() {
                    vst1q_f32(z_ptr.add((f + j) * ch + c), acc);
                }
                c += 4;
            }

            if c + 2 <= ch {
                let b0 = if do_bias {
                    vld1_f32(bias_ptr.add(c))
                } else {
                    vdup_n_f32(0.0)
                };
                let mut a: [float32x2_t; T] = [b0; T];
                for k in 0..kernel {
                    let tap0 = (frame0 - d * (k_i - 1 - k as isize)) as usize;
                    let hb = buf.add(tap0 * ch + c);
                    let wv = vld1_f32(w_ptr.add(k * ch + c));
                    for (j, acc) in a.iter_mut().enumerate() {
                        *acc = vfma_f32(*acc, wv, vld1_f32(hb.add(j * ch)));
                    }
                }
                for (j, &acc) in a.iter().enumerate() {
                    vst1_f32(z_ptr.add((f + j) * ch + c), acc);
                }
                c += 2;
            }

            if c < ch {
                let b0 = if do_bias { *bias_ptr.add(c) } else { 0.0 };
                let mut a = [b0; T];
                for k in 0..kernel {
                    let tap0 = (frame0 - d * (k_i - 1 - k as isize)) as usize;
                    let hb = buf.add(tap0 * ch + c);
                    let ws = *w_ptr.add(k * ch + c);
                    for (j, acc) in a.iter_mut().enumerate() {
                        *acc = ws.mul_add(*hb.add(j * ch), *acc);
                    }
                }
                for (j, &acc) in a.iter().enumerate() {
                    *z_ptr.add((f + j) * ch + c) = acc;
                }
            }

            f += T;
        }

        // Remainder frames (`num_frames % 8`).
        for f in n_tiled..num_frames {
            let frame_idx = (frame_start + f) as isize;
            let dst = z_ptr.add(f * ch);
            let mut c = 0usize;
            while c + 4 <= ch {
                let mut acc = if do_bias {
                    vld1q_f32(bias_ptr.add(c))
                } else {
                    vdupq_n_f32(0.0)
                };
                for k in 0..kernel {
                    let tap = (frame_idx - d * (k_i - 1 - k as isize)) as usize;
                    let wv = vld1q_f32(w_ptr.add(k * ch + c));
                    let sv = vld1q_f32(buf.add(tap * ch + c));
                    acc = vfmaq_f32(acc, wv, sv);
                }
                vst1q_f32(dst.add(c), acc);
                c += 4;
            }
            while c < ch {
                let mut acc = if do_bias { *bias_ptr.add(c) } else { 0.0 };
                for k in 0..kernel {
                    let tap = (frame_idx - d * (k_i - 1 - k as isize)) as usize;
                    acc = (*w_ptr.add(k * ch + c)).mul_add(*buf.add(tap * ch + c), acc);
                }
                *dst.add(c) = acc;
                c += 1;
            }
        }
    }
}

/// T=8 frame-tiled AArch64 NEON general grouped Conv1D (`groups > 1`, non-depthwise).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn process_block_grouped_t8_neon(
    conv: &A2GroupedConv1d,
    layer_buffer: &[f32],
    z_out: &mut [f32],
    frame_start: usize,
    num_frames: usize,
) {
    use core::arch::aarch64::{
        float32x2_t, float32x4_t, vdupq_n_f32, vfmaq_f32, vfmaq_lane_f32, vfmaq_laneq_f32,
        vld1_f32, vld1q_dup_f32, vld1q_f32, vst1_f32, vst1q_f32, vst1q_lane_f32,
    };

    let in_ch = conv.in_ch;
    let out_ch = conv.out_ch;
    let kernel = conv.kernel;
    let groups = conv.groups;
    let in_pg = conv.in_per_group;
    let out_pg = conv.out_per_group;
    let num_blocks = conv.num_blocks_per_group;
    let d = conv.dilation as isize;
    let k_i = kernel as isize;

    let total_w = match conv
        .total_blocks
        .checked_mul(4)
        .and_then(|v| v.checked_mul(in_pg))
        .and_then(|v| v.checked_mul(kernel))
    {
        Some(v) if v <= conv.weights.len() => v,
        _ => return,
    };
    let _ = total_w;

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn load_group_bias(
        bias_ptr: *const f32,
        out_c: usize,
        valid: usize,
        do_bias: bool,
    ) -> float32x4_t {
        if !do_bias {
            return vdupq_n_f32(0.0);
        }
        // SAFETY: caller ensures `out_c + valid <= out_ch <= bias.len()`.
        unsafe {
            if valid == 4 {
                vld1q_f32(bias_ptr.add(out_c))
            } else {
                let mut tmp = [0.0f32; 4];
                for (lane, slot) in tmp.iter_mut().enumerate().take(valid) {
                    *slot = *bias_ptr.add(out_c + lane);
                }
                vld1q_f32(tmp.as_ptr())
            }
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn store_group_lanes(dst: *mut f32, v: float32x4_t, valid: usize) {
        // SAFETY: caller ensures `dst` has room for `valid <= 4` floats.
        unsafe {
            match valid {
                4 => vst1q_f32(dst, v),
                3 => {
                    vst1_f32(dst, core::arch::aarch64::vget_low_f32(v));
                    vst1q_lane_f32::<2>(dst.add(2), v);
                }
                2 => vst1_f32(dst, core::arch::aarch64::vget_low_f32(v)),
                1 => vst1q_lane_f32::<0>(dst, v),
                _ => {}
            }
        }
    }

    // SAFETY: all slice bounds (`layer_buffer`, `z_out`, `weights`, `bias`) are validated above.
    unsafe {
        let buf = layer_buffer.as_ptr();
        let w_ptr = conv.weights.as_ptr();
        let bias_ptr = conv.bias.as_ptr();
        let z_ptr = z_out.as_mut_ptr();
        let do_bias = conv.do_bias;
        let k_stride = in_pg * 4;
        let b_stride = kernel * k_stride;
        let g_stride = num_blocks * b_stride;

        const T: usize = 8;
        let n_tiled = num_frames & !7;

        for g in 0..groups {
            let in_base = g * in_pg;
            let group_out_base = g * out_pg;
            let wg_base = w_ptr.add(g * g_stride);

            for b in 0..num_blocks {
                let out_c = group_out_base + b * 4;
                let valid = 4.min(out_pg - b * 4);
                let bias_v = load_group_bias(bias_ptr, out_c, valid, do_bias);
                let wb = wg_base.add(b * b_stride);

                let mut f = 0usize;
                while f < n_tiled {
                    let frame0 = (frame_start + f) as isize;
                    let mut a: [float32x4_t; T] = [bias_v; T];

                    for k in 0..kernel {
                        let tap0 = (frame0 - d * (k_i - 1 - k as isize)) as usize;
                        let hb = buf.add(tap0 * in_ch + in_base);
                        let kw = wb.add(k * k_stride);

                        let mut ic = 0usize;
                        while ic + 4 <= in_pg {
                            let h: [float32x4_t; T] =
                                core::array::from_fn(|j| vld1q_f32(hb.add(j * in_ch + ic)));
                            macro_rules! step_q {
                                ($lane:literal) => {{
                                    let wv = vld1q_f32(kw.add((ic + $lane) * 4));
                                    for j in 0..T {
                                        a[j] = vfmaq_laneq_f32::<$lane>(a[j], wv, h[j]);
                                    }
                                }};
                            }
                            step_q!(0);
                            step_q!(1);
                            step_q!(2);
                            step_q!(3);
                            ic += 4;
                        }
                        if ic + 2 <= in_pg {
                            let h: [float32x2_t; T] =
                                core::array::from_fn(|j| vld1_f32(hb.add(j * in_ch + ic)));
                            macro_rules! step_d {
                                ($lane:literal) => {{
                                    let wv = vld1q_f32(kw.add((ic + $lane) * 4));
                                    for j in 0..T {
                                        a[j] = vfmaq_lane_f32::<$lane>(a[j], wv, h[j]);
                                    }
                                }};
                            }
                            step_d!(0);
                            step_d!(1);
                            ic += 2;
                        }
                        if ic < in_pg {
                            let wv = vld1q_f32(kw.add(ic * 4));
                            for (j, acc) in a.iter_mut().enumerate() {
                                let hv = vld1q_dup_f32(hb.add(j * in_ch + ic));
                                *acc = vfmaq_f32(*acc, wv, hv);
                            }
                        }
                    }

                    for (j, &acc) in a.iter().enumerate() {
                        store_group_lanes(z_ptr.add((f + j) * out_ch + out_c), acc, valid);
                    }
                    f += T;
                }

                for f in n_tiled..num_frames {
                    let frame_idx = (frame_start + f) as isize;
                    let mut acc = bias_v;
                    for k in 0..kernel {
                        let tap = (frame_idx - d * (k_i - 1 - k as isize)) as usize;
                        let hb = buf.add(tap * in_ch + in_base);
                        let kw = wb.add(k * k_stride);
                        let mut ic = 0usize;
                        while ic + 4 <= in_pg {
                            let h = vld1q_f32(hb.add(ic));
                            acc = vfmaq_laneq_f32::<0>(acc, vld1q_f32(kw.add(ic * 4)), h);
                            acc = vfmaq_laneq_f32::<1>(acc, vld1q_f32(kw.add((ic + 1) * 4)), h);
                            acc = vfmaq_laneq_f32::<2>(acc, vld1q_f32(kw.add((ic + 2) * 4)), h);
                            acc = vfmaq_laneq_f32::<3>(acc, vld1q_f32(kw.add((ic + 3) * 4)), h);
                            ic += 4;
                        }
                        if ic + 2 <= in_pg {
                            let h = vld1_f32(hb.add(ic));
                            acc = vfmaq_lane_f32::<0>(acc, vld1q_f32(kw.add(ic * 4)), h);
                            acc = vfmaq_lane_f32::<1>(acc, vld1q_f32(kw.add((ic + 1) * 4)), h);
                            ic += 2;
                        }
                        if ic < in_pg {
                            let hv = vld1q_dup_f32(hb.add(ic));
                            acc = vfmaq_f32(acc, vld1q_f32(kw.add(ic * 4)), hv);
                        }
                    }
                    store_group_lanes(z_ptr.add(f * out_ch + out_c), acc, valid);
                }
            }
        }
    }
}

/// x86-64-v3 (AVX2+FMA) frame-tiled block convolution for grouped and depthwise
/// dilated causal Conv1D (`mixin = None`), x86 counterpart of
/// [`process_block_no_mixin_neon`].
///
/// One weight vector is reused across `T` consecutive output frames (`T` = 8,
/// then 4, then 1 for the tail). General grouped blocks are processed in pairs so
/// a single YMM register carries two 4-lane output blocks. Per-output accumulation
/// order is `bias`, then `k` ascending and `ic` ascending, the same order as
/// [`grouped_conv1d_single_frame_simd`].
///
/// Fail-closed on any out-of-bounds buffer or invalid geometry (zero panics in
/// the RT hot path).
///
/// # Safety
/// The CPU must support AVX2+FMA (x86-64-v3); `#[target_feature]` does not check it.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn process_block_no_mixin_avx2(
    conv: &A2GroupedConv1d,
    layer_buffer: &[f32],
    z_out: &mut [f32],
    frame_start: usize,
    num_frames: usize,
) {
    let in_ch = conv.in_ch;
    let out_ch = conv.out_ch;
    let kernel = conv.kernel;
    if num_frames == 0 || in_ch == 0 || out_ch == 0 || kernel == 0 || kernel > MAX_KERNEL {
        return;
    }
    let Some(lookback) = kernel
        .checked_sub(1)
        .and_then(|k| k.checked_mul(conv.dilation))
    else {
        return;
    };
    if frame_start < lookback {
        return;
    }
    let Some(total_frames) = frame_start.checked_add(num_frames) else {
        return;
    };
    let Some(needed_buf) = total_frames.checked_mul(in_ch) else {
        return;
    };
    let Some(needed_out) = num_frames.checked_mul(out_ch) else {
        return;
    };
    if layer_buffer.len() < needed_buf
        || z_out.len() < needed_out
        || (conv.do_bias && conv.bias.len() < out_ch)
    {
        return;
    }
    let depthwise = conv.groups == in_ch && conv.groups == out_ch;
    let Some(interleaved_w) = conv
        .total_blocks
        .checked_mul(4)
        .and_then(|v| v.checked_mul(conv.in_per_group))
        .and_then(|v| v.checked_mul(kernel))
    else {
        return;
    };
    let needed_w = if depthwise {
        kernel
            .checked_mul(in_ch)
            .and_then(|soa| interleaved_w.checked_add(soa))
    } else {
        Some(interleaved_w)
    };
    match needed_w {
        Some(n) if conv.weights.len() >= n => {}
        _ => return,
    }

    // SAFETY: slice bounds, lookback, bias and weight extents were validated above;
    // AVX2+FMA is the x86-64-v3 caller contract.
    unsafe {
        if depthwise {
            process_block_depthwise_avx2(conv, layer_buffer, z_out, frame_start, num_frames);
        } else {
            process_block_grouped_avx2(conv, layer_buffer, z_out, frame_start, num_frames);
        }
    }
}

/// Per-group geometry shared by every tile of one grouped block sweep.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct GroupedTaps {
    in_ch: usize,
    out_ch: usize,
    in_base: usize,
    in_pg: usize,
    kernel: usize,
    k_stride: usize,
    dilation: isize,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn process_block_depthwise_avx2(
    conv: &A2GroupedConv1d,
    layer_buffer: &[f32],
    z_out: &mut [f32],
    frame_start: usize,
    num_frames: usize,
) {
    let ch = conv.in_ch;
    let kernel = conv.kernel;
    let d = conv.dilation as isize;
    let soa_base = conv.total_blocks * 4 * conv.in_per_group * kernel;

    // SAFETY: the caller validated `layer_buffer` through `frame_start + num_frames`,
    // `z_out`, the bias, and the depthwise SoA extent `soa_base + kernel * ch`.
    unsafe {
        let buf = layer_buffer.as_ptr();
        let w_ptr = conv.weights.as_ptr().add(soa_base);
        let bias_ptr = conv.bias.as_ptr();
        let z_ptr = z_out.as_mut_ptr();
        let do_bias = conv.do_bias;

        let mut f = 0usize;
        while f + 8 <= num_frames {
            depthwise_tile::<8>(
                buf,
                w_ptr,
                bias_ptr,
                do_bias,
                ch,
                kernel,
                d,
                frame_start + f,
                z_ptr.add(f * ch),
            );
            f += 8;
        }
        if f + 4 <= num_frames {
            depthwise_tile::<4>(
                buf,
                w_ptr,
                bias_ptr,
                do_bias,
                ch,
                kernel,
                d,
                frame_start + f,
                z_ptr.add(f * ch),
            );
            f += 4;
        }
        while f < num_frames {
            depthwise_tile::<1>(
                buf,
                w_ptr,
                bias_ptr,
                do_bias,
                ch,
                kernel,
                d,
                frame_start + f,
                z_ptr.add(f * ch),
            );
            f += 1;
        }
    }
}

/// Computes `T` consecutive depthwise output frames starting at `frame0`.
///
/// # Safety
/// Every tap row `frame0 + j - d * (kernel - 1 - k)` for `j < T` must be a complete
/// `ch`-wide row of `buf`; `w_ptr` must cover `kernel * ch` SoA weights, `bias_ptr`
/// `ch` values when `do_bias`, and `dst` `T * ch` outputs (row stride `ch`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn depthwise_tile<const T: usize>(
    buf: *const f32,
    w_ptr: *const f32,
    bias_ptr: *const f32,
    do_bias: bool,
    ch: usize,
    kernel: usize,
    d: isize,
    frame0: usize,
    dst: *mut f32,
) {
    // SAFETY: the caller's extents cover every tap row, weight, bias and output lane
    // accessed below (8-lane blocks stay inside `ch`; the scalar tail is index-exact).
    unsafe {
        let mut c = 0usize;
        while c + 8 <= ch {
            let init = if do_bias {
                _mm256_loadu_ps(bias_ptr.add(c))
            } else {
                _mm256_setzero_ps()
            };
            let mut acc = [init; T];
            for k in 0..kernel {
                let tap0 = (frame0 as isize - d * (kernel as isize - 1 - k as isize)) as usize;
                let hb = buf.add(tap0 * ch + c);
                let wv = _mm256_loadu_ps(w_ptr.add(k * ch + c));
                for (j, a) in acc.iter_mut().enumerate() {
                    *a = _mm256_fmadd_ps(wv, _mm256_loadu_ps(hb.add(j * ch)), *a);
                }
            }
            for (j, a) in acc.iter().enumerate() {
                _mm256_storeu_ps(dst.add(j * ch + c), *a);
            }
            c += 8;
        }
        while c < ch {
            let init = if do_bias { *bias_ptr.add(c) } else { 0.0 };
            let mut acc = [init; T];
            for k in 0..kernel {
                let tap0 = (frame0 as isize - d * (kernel as isize - 1 - k as isize)) as usize;
                let hb = buf.add(tap0 * ch + c);
                let ws = *w_ptr.add(k * ch + c);
                for (j, a) in acc.iter_mut().enumerate() {
                    *a += ws * *hb.add(j * ch);
                }
            }
            for (j, a) in acc.iter().enumerate() {
                *dst.add(j * ch + c) = *a;
            }
            c += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn process_block_grouped_avx2(
    conv: &A2GroupedConv1d,
    layer_buffer: &[f32],
    z_out: &mut [f32],
    frame_start: usize,
    num_frames: usize,
) {
    let in_ch = conv.in_ch;
    let out_ch = conv.out_ch;
    let kernel = conv.kernel;
    let in_pg = conv.in_per_group;
    let out_pg = conv.out_per_group;
    let num_blocks = conv.num_blocks_per_group;
    let d = conv.dilation as isize;
    let k_stride = in_pg * 4;
    let b_stride = kernel * k_stride;
    let g_stride = num_blocks * b_stride;
    let do_bias = conv.do_bias;

    // SAFETY: the caller validated `layer_buffer` through `frame_start + num_frames`,
    // `z_out`, the bias, and the interleaved weight extent `total_blocks * 4 * in_pg * kernel`.
    unsafe {
        let buf = layer_buffer.as_ptr();
        let w_ptr = conv.weights.as_ptr();
        let bias_ptr = conv.bias.as_ptr();
        let z_ptr = z_out.as_mut_ptr();

        for g in 0..conv.groups {
            let taps = GroupedTaps {
                in_ch,
                out_ch,
                in_base: g * in_pg,
                in_pg,
                kernel,
                k_stride,
                dilation: d,
            };
            let out_base = g * out_pg;
            let wg = w_ptr.add(g * g_stride);

            let mut b = 0usize;
            while b < num_blocks {
                let out_c0 = out_base + b * 4;
                let valid0 = 4.min(out_pg - b * 4);
                let w0 = wg.add(b * b_stride);
                let dst = z_ptr.add(out_c0);
                if b + 1 < num_blocks {
                    let valid1 = 4.min(out_pg - (b + 1) * 4);
                    let bias_v = load_bias8(bias_ptr, do_bias, out_c0, valid0, valid1);
                    grouped_block_frames::<true>(
                        &taps,
                        buf,
                        w0,
                        w0.add(b_stride),
                        bias_v,
                        dst,
                        valid0,
                        valid1,
                        frame_start,
                        num_frames,
                    );
                    b += 2;
                } else {
                    let bias_v = load_bias8(bias_ptr, do_bias, out_c0, valid0, 0);
                    grouped_block_frames::<false>(
                        &taps,
                        buf,
                        w0,
                        w0,
                        bias_v,
                        dst,
                        valid0,
                        0,
                        frame_start,
                        num_frames,
                    );
                    b += 1;
                }
            }
        }
    }
}

/// Loads the bias for one YMM carrying output blocks `out_c0..out_c0 + 4` (lanes
/// `0..valid0`) and `out_c0 + 4..out_c0 + 8` (lanes `0..valid1`). Lanes beyond the
/// valid counts are zero.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn load_bias8(
    bias: *const f32,
    do_bias: bool,
    out_c0: usize,
    valid0: usize,
    valid1: usize,
) -> __m256 {
    // SAFETY: `bias` holds `out_ch` values and every read index is `< out_c0 + valid0`
    // or `< out_c0 + 4 + valid1`, both bounded by `out_ch`.
    unsafe {
        if !do_bias {
            return _mm256_setzero_ps();
        }
        if valid0 == 4 && valid1 == 4 {
            return _mm256_loadu_ps(bias.add(out_c0));
        }
        let mut tmp = [0.0f32; 8];
        for (lane, slot) in tmp.iter_mut().enumerate().take(valid0) {
            *slot = *bias.add(out_c0 + lane);
        }
        for (lane, slot) in tmp.iter_mut().enumerate().skip(4).take(valid1) {
            *slot = *bias.add(out_c0 + lane);
        }
        _mm256_loadu_ps(tmp.as_ptr())
    }
}

/// Stores the two 4-lane output blocks held in `v` at `dst` (lanes `0..valid0`) and
/// `dst + 4` (lanes `0..valid1`), skipping padded lanes.
///
/// # Safety
/// `dst` must have room for `valid0` floats at offset 0 and `valid1` floats at
/// offset 4 (both `<= 4`), and `valid1 > 0` implies `valid0 == 4`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn store_block8(dst: *mut f32, v: __m256, valid0: usize, valid1: usize) {
    // SAFETY: the caller guarantees room for every lane written below.
    unsafe {
        if valid0 == 4 && valid1 == 4 {
            _mm256_storeu_ps(dst, v);
            return;
        }
        let mut tmp = [0.0f32; 8];
        _mm256_storeu_ps(tmp.as_mut_ptr(), v);
        for (lane, &val) in tmp.iter().enumerate().take(valid0) {
            *dst.add(lane) = val;
        }
        for (lane, &val) in tmp.iter().enumerate().skip(4).take(valid1) {
            *dst.add(lane) = val;
        }
    }
}

/// Runs the frame tiles (`T` = 8, 4, 1) of one block sweep for a group.
///
/// `PAIR == true` carries blocks `w0` and `w1` in one YMM register; `PAIR == false`
/// reads only `w0` and `valid1` must be zero.
///
/// # Safety
/// Same extents as [`process_block_grouped_avx2`]; `w1` is dereferenced only when
/// `PAIR` is set.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn grouped_block_frames<const PAIR: bool>(
    taps: &GroupedTaps,
    buf: *const f32,
    w0: *const f32,
    w1: *const f32,
    bias_v: __m256,
    dst: *mut f32,
    valid0: usize,
    valid1: usize,
    frame_start: usize,
    num_frames: usize,
) {
    // SAFETY: forwarded to `grouped_tile` with the same extents.
    unsafe {
        let mut f = 0usize;
        while f + 8 <= num_frames {
            grouped_tile::<8, PAIR>(
                taps,
                buf,
                w0,
                w1,
                bias_v,
                dst.add(f * taps.out_ch),
                valid0,
                valid1,
                frame_start + f,
            );
            f += 8;
        }
        if f + 4 <= num_frames {
            grouped_tile::<4, PAIR>(
                taps,
                buf,
                w0,
                w1,
                bias_v,
                dst.add(f * taps.out_ch),
                valid0,
                valid1,
                frame_start + f,
            );
            f += 4;
        }
        while f < num_frames {
            grouped_tile::<1, PAIR>(
                taps,
                buf,
                w0,
                w1,
                bias_v,
                dst.add(f * taps.out_ch),
                valid0,
                valid1,
                frame_start + f,
            );
            f += 1;
        }
    }
}

/// Computes `T` consecutive grouped output frames for one block pair, reusing each
/// weight YMM across all `T` frames.
///
/// # Safety
/// Tap rows `frame0 + j - dilation * (kernel - 1 - k)` for `j < T` must be complete
/// `in_ch`-wide rows of `buf`; `w0`/`w1` must cover `kernel * k_stride` weights; `dst`
/// must hold `T` output rows of stride `out_ch` with room for the valid lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn grouped_tile<const T: usize, const PAIR: bool>(
    taps: &GroupedTaps,
    buf: *const f32,
    w0: *const f32,
    w1: *const f32,
    bias_v: __m256,
    dst: *mut f32,
    valid0: usize,
    valid1: usize,
    frame0: usize,
) {
    // SAFETY: the caller's extents cover every tap row, weight pair and output lane
    // touched below; `w1` is read only when `PAIR`.
    unsafe {
        let mut acc = [bias_v; T];
        for k in 0..taps.kernel {
            let tap_back = taps.dilation * (taps.kernel as isize - 1 - k as isize);
            for ic in 0..taps.in_pg {
                let w_off = k * taps.k_stride + ic * 4;
                let wv = if PAIR {
                    _mm256_insertf128_ps::<1>(
                        _mm256_castps128_ps256(_mm_loadu_ps(w0.add(w_off))),
                        _mm_loadu_ps(w1.add(w_off)),
                    )
                } else {
                    _mm256_zextps128_ps256(_mm_loadu_ps(w0.add(w_off)))
                };
                for (j, a) in acc.iter_mut().enumerate() {
                    let row = ((frame0 + j) as isize - tap_back) as usize;
                    let x = *buf.add(row * taps.in_ch + taps.in_base + ic);
                    *a = _mm256_fmadd_ps(wv, _mm256_set1_ps(x), *a);
                }
            }
        }
        for (j, a) in acc.iter().enumerate() {
            store_block8(dst.add(j * taps.out_ch), *a, valid0, valid1);
        }
    }
}
