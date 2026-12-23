// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

// SIMD kernel implementation using specialized parameter lists.
#![allow(clippy::too_many_arguments)]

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

#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "x86_64")]
mod x86;

#[cfg(target_arch = "aarch64")]
pub(crate) use neon::process_block_no_mixin_neon;
#[cfg(target_arch = "aarch64")]
use neon::{grouped_conv1d_single_frame_neon, process_single_frame_depthwise_neon};
#[cfg(target_arch = "x86_64")]
pub(crate) use x86::process_block_no_mixin_avx2;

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
pub(crate) unsafe fn grouped_conv1d_single_frame_simd(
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
