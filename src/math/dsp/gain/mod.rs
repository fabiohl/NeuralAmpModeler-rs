// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! DSP gain operations, clipping detection, and stereo ramp.
//!
//! Dynamically dispatches to the configured SIMD backend.

#[doc = "Internal: the `gain_kernel!` macro used by AVX2 gain kernels."]
mod kernel_macro;

mod avx2;

pub use avx2::*;

/// Applies constant gain to a mono buffer via SIMD dispatch.
///
/// # Safety
/// The buffer must be valid.
pub unsafe fn apply_gain(data: &mut [f32], gain: f32) {
    // SAFETY: the arguments satisfy this function's `# Safety` contract, forwarded unchanged to the kernel.
    unsafe { crate::math::common::dispatch_simd!(apply_gain(data, gain)) }
}

/// Applies constant gain in stereo via SIMD dispatch.
///
/// # Safety
/// The buffers must be valid and have the same size.
pub unsafe fn apply_gain_stereo(left: &mut [f32], right: &mut [f32], gain: f32) {
    // SAFETY: the arguments satisfy this function's `# Safety` contract, forwarded unchanged to the kernel.
    unsafe { crate::math::common::dispatch_simd!(apply_gain_stereo(left, right, gain)) }
}

/// Applies gain and detects clipping in mono in a single pass.
/// Returns `true` if any resulting sample has `|x| > 1.0`.
///
/// # Safety
/// The buffer must be valid.
pub unsafe fn apply_gain_and_detect_clipping_mono(data: &mut [f32], gain: f32) -> bool {
    // SAFETY: the arguments satisfy this function's `# Safety` contract, forwarded unchanged to the kernel.
    unsafe { crate::math::common::dispatch_simd!(apply_gain_and_detect_clipping_mono(data, gain)) }
}

/// Applies gain and detects clipping in stereo in a single pass.
/// Returns `true` if any resulting sample has `|x| > 1.0`.
///
/// # Safety
/// The buffers must be valid and have the same size.
pub unsafe fn apply_gain_and_detect_clipping_stereo(
    left: &mut [f32],
    right: &mut [f32],
    gain: f32,
) -> bool {
    // SAFETY: the arguments satisfy this function's `# Safety` contract, forwarded unchanged to the kernel.
    unsafe {
        crate::math::common::dispatch_simd!(apply_gain_and_detect_clipping_stereo(
            left, right, gain
        ))
    }
}

/// Subtracts dither offset, applies gain, and detects clipping in mono in a single pass via SIMD dispatch.
///
/// # Safety
/// The buffer must be valid.
pub unsafe fn apply_gain_with_dither_and_detect_clipping_mono(
    data: &mut [f32],
    gain: f32,
    dither_sub: f32,
) -> bool {
    // SAFETY: the arguments satisfy this function's `# Safety` contract, forwarded unchanged to the kernel.
    unsafe {
        crate::math::common::dispatch_simd!(apply_gain_with_dither_and_detect_clipping_mono(
            data, gain, dither_sub
        ))
    }
}

/// Subtracts dither offset, applies gain, and detects clipping in stereo in a single pass via SIMD dispatch.
///
/// # Safety
/// The buffers must be valid and have the same size.
pub unsafe fn apply_gain_with_dither_and_detect_clipping_stereo(
    left: &mut [f32],
    right: &mut [f32],
    gain: f32,
    dither_sub: f32,
) -> bool {
    // SAFETY: the arguments satisfy this function's `# Safety` contract, forwarded unchanged to the kernel.
    unsafe {
        crate::math::common::dispatch_simd!(apply_gain_with_dither_and_detect_clipping_stereo(
            left, right, gain, dither_sub
        ))
    }
}

/// Copies `src` to `dst` while scaling each element by `scale` via SIMD dispatch.
///
/// # Safety
/// The buffers must be valid.
pub unsafe fn copy_with_scale(src: &[f32], dst: &mut [f32], scale: f32) {
    // SAFETY: the arguments satisfy this function's `# Safety` contract, forwarded unchanged to the kernel.
    unsafe { crate::math::common::dispatch_simd!(copy_with_scale(src, dst, scale)) }
}

/// Applies linear gain ramp in stereo via SIMD dispatch.
///
/// # Safety
/// The buffers must be valid and have the same size.
pub unsafe fn apply_ramp_stereo(left: &mut [f32], right: &mut [f32], start: f32, step: f32) {
    // SAFETY: the arguments satisfy this function's `# Safety` contract, forwarded unchanged to the kernel.
    unsafe { crate::math::common::dispatch_simd!(apply_ramp_stereo(left, right, start, step)) }
}

/// Applies linear gain ramp to a mono buffer via SIMD dispatch.
///
/// # Safety
/// The buffer must be valid.
pub unsafe fn apply_ramp(data: &mut [f32], start: f32, step: f32) {
    // SAFETY: the arguments satisfy this function's `# Safety` contract, forwarded unchanged to the kernel.
    unsafe { crate::math::common::dispatch_simd!(apply_ramp(data, start, step)) }
}

/// Applies the linear gain multiplier to the buffer (safe wrapper).
///
/// Fast-returns if `gain_linear` ~= 1.0 (fast-path bypass).
/// Routes to the SIMD backend via monomorphized `dispatch_simd!`.
pub fn apply_gain_simd(buffer: &mut [f32], gain_linear: f32) {
    if (gain_linear - 1.0).abs() < 1e-6 {
        return;
    }
    // SAFETY: `buffer` is a valid `&mut [f32]` (in-bounds, initialized,
    // aligned), satisfying `apply_gain`'s documented precondition.
    unsafe { apply_gain(buffer, gain_linear) };
}

/// Applies a linear gain ramp to the buffer (safe wrapper).
///
/// If the increment is negligible, applies constant gain instead.
/// Routes to the SIMD backend via monomorphized `dispatch_simd!`.
pub fn apply_ramp_simd(buffer: &mut [f32], start: f32, step: f32) {
    if step.abs() < 1e-9 {
        apply_gain_simd(buffer, start);
        return;
    }
    // SAFETY: `buffer` is a valid `&mut [f32]` (in-bounds, initialized,
    // aligned), satisfying `apply_ramp`'s documented precondition.
    unsafe { apply_ramp(buffer, start, step) };
}

/// Fused gain + dither: `data[i] = data[i] * gain + offset` in a single pass via SIMD dispatch.
///
/// # Safety
/// The buffer must be valid.
pub unsafe fn apply_gain_then_dither(data: &mut [f32], gain: f32, offset: f32) {
    // SAFETY: the arguments satisfy this function's `# Safety` contract, forwarded unchanged to the kernel.
    unsafe { crate::math::common::dispatch_simd!(apply_gain_then_dither(data, gain, offset)) }
}

/// Adds a broadcast constant (dither offset) to every element of a mono buffer.
///
/// # Safety
/// The buffer must be valid.
pub unsafe fn apply_dither_add(data: &mut [f32], offset: f32) {
    // SAFETY: the arguments satisfy this function's `# Safety` contract, forwarded unchanged to the kernel.
    unsafe { crate::math::common::dispatch_simd!(apply_dither_add(data, offset)) }
}

/// Crossfade blend: `out[i] = fma(pending[i] - out[i], t, out[i])`.
///
/// # Safety
/// Buffers must be valid and have at least `min(out.len(), pending.len())` elements.
pub unsafe fn crossfade_blend_mono(out: &mut [f32], pending: &[f32], t: f32) {
    // SAFETY: the arguments satisfy this function's `# Safety` contract, forwarded unchanged to the kernel.
    unsafe { crate::math::common::dispatch_simd!(crossfade_blend_mono(out, pending, t)) }
}

/// Safe wrapper for crossfade blend: `out[i] = fma(pending[i] - out[i], t, out[i])`.
///
/// Handles mismatched buffer lengths by blending only the overlapping prefix.
/// Uses `[t]` as the blend coefficient (0.0 = keep current, 1.0 = replace with pending).
#[inline]
pub fn crossfade_blend_mono_simd(out: &mut [f32], pending: &[f32], t: f32) {
    if out.len() != pending.len() {
        let n = out.len().min(pending.len());
        // SAFETY: n is safe intersection of both buffers.
        unsafe { crossfade_blend_mono(&mut out[..n], &pending[..n], t) };
        return;
    }
    // SAFETY: out and pending have the same length by the check above.
    unsafe { crossfade_blend_mono(out, pending, t) };
}

/// Ramped crossfade blend: `out[i] = fma(pending[i] - out[i], t_start + i * t_step, out[i])`.
///
/// # Safety
/// Buffers must be valid and have at least `min(out.len(), pending.len())` elements.
pub unsafe fn crossfade_blend_ramp_mono(
    out: &mut [f32],
    pending: &[f32],
    t_start: f32,
    t_step: f32,
) {
    // SAFETY: the arguments satisfy this function's `# Safety` contract, forwarded unchanged to the kernel.
    unsafe {
        crate::math::common::dispatch_simd!(crossfade_blend_ramp_mono(
            out, pending, t_start, t_step
        ))
    }
}

/// Safe wrapper for per-sample ramped crossfade blend:
/// `out[i] = fma(pending[i] - out[i], t_start + i * t_step, out[i])`.
///
/// Handles mismatched buffer lengths by blending only the overlapping prefix,
/// and delegates to [`crossfade_blend_mono_simd`] when `t_step == 0.0`.
#[inline]
pub fn crossfade_blend_ramp_mono_simd(out: &mut [f32], pending: &[f32], t_start: f32, t_step: f32) {
    if t_step == 0.0 {
        crossfade_blend_mono_simd(out, pending, t_start);
        return;
    }
    let n = out.len().min(pending.len());
    // SAFETY: `n` is the safe intersection of both valid slices.
    unsafe { crossfade_blend_ramp_mono(&mut out[..n], &pending[..n], t_start, t_step) };
}
/// Safe wrapper for dither offset addition via SIMD broadcast + vector add.
///
/// Injects a subnormal-safe DC offset (typically `DENORMAL_DITHER_OFFSET` or its
/// negative) to prevent subnormal floats from propagating through neural network
/// activations during fade-out/silence.
pub fn apply_dither_add_simd(buffer: &mut [f32], offset: f32) {
    // SAFETY: `buffer` is a valid mutable reference provided by the caller;
    // `offset` is a finite f32 constant (DENORMAL_DITHER_OFFSET or its negative).
    unsafe { apply_dither_add(buffer, offset) };
}

#[cfg(test)]
#[path = "../gain_test.rs"]
mod gain_test;
