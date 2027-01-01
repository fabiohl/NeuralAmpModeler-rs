// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use super::super::A2GroupedConv1d;
use crate::arch::simd::*;
use crate::models::wavenet::common::MAX_KERNEL;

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
#[expect(
    clippy::too_many_arguments,
    reason = "AVX2 depthwise tile kernel takes raw pointers and strides to avoid wrapper indirection"
)]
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
#[expect(
    clippy::too_many_arguments,
    reason = "AVX2 grouped block kernel takes raw pointers and strides to avoid wrapper indirection"
)]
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
#[expect(
    clippy::too_many_arguments,
    reason = "AVX2 grouped tile kernel takes raw pointers and strides to avoid wrapper indirection"
)]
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
