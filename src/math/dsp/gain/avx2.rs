// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

// Specialized AVX2 gain processing kernels.
#![allow(clippy::too_many_arguments)]

//! AVX2 vectorized gain, dither, soft-clipping, and clipping-detection kernels.

use crate::arch::simd::*;
use crate::math::dsp::gain::kernel_macro::gain_kernel_avx2;
use crate::math::dsp::gain::kernel_macro::gain_simd_avx2;

/// Applies constant gain to a mono buffer using AVX2.
///
/// # Safety
/// - On x86, the caller must ensure an x86-64-v3-compatible CPU (AVX2); on
///   aarch64, NEON is baseline. The project targets x86-64-v3, but
///   `#[target_feature]` does not check runtime CPU support.
/// - `data` must remain valid for reads and writes over its full length for
///   the duration of the call. Elementwise in-place operation: any length is
///   accepted (8-wide blocks are loop-guarded, the remainder is scalar) and
///   no alignment requirement exists (`loadu`/`storeu`).
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn apply_gain_avx2(data: &mut [f32], gain: f32) {
    let len = data.len();
    let vg = _mm256_set1_ps(gain);
    let mut i = 0;
    gain_kernel_avx2!(
        i,
        len,
        {
            // SAFETY: this function's `# Safety` contract guarantees the
            // buffer(s) are valid across the whole length and the SIMD macro
            // guard keeps `i + 8 <= len`; `loadu`/`storeu` allow any alignment.
            // ISA: caller must provide x86-64-v3-compatible CPU (AVX2) or
            // aarch64 baseline NEON; the macro does no runtime ISA check.
            unsafe {
                let v = _mm256_loadu_ps(data.as_ptr().add(i));
                _mm256_storeu_ps(data.as_mut_ptr().add(i), _mm256_mul_ps(v, vg));
            }
        },
        {
            data[i] *= gain;
        }
    );
}

/// Applies gain and detects clipping in mono in a single pass using AVX2.
///
/// # Safety
/// Same ISA precondition as [`apply_gain_avx2`] and `data` valid over its full
/// length for the call duration. Elementwise in-place; any length, no alignment
/// requirement.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn apply_gain_and_detect_clipping_mono_avx2(data: &mut [f32], gain: f32) -> bool {
    let len = data.len();
    let vg = _mm256_set1_ps(gain);
    let limit = _mm256_set1_ps(1.0);
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let mut any_clip = _mm256_setzero_ps();
    let mut i = 0;

    gain_simd_avx2!(i, len, {
        // SAFETY: this function's `# Safety` contract guarantees the
        // buffer(s) are valid across the whole length and the SIMD macro
        // guard keeps `i + 8 <= len`; `loadu`/`storeu` allow any alignment.
        // ISA: caller must provide x86-64-v3-compatible CPU (AVX2) or
        // aarch64 baseline NEON; the macro does no runtime ISA check.
        unsafe {
            let p = data.as_mut_ptr().add(i);
            let v = _mm256_loadu_ps(p);
            let g = _mm256_mul_ps(v, vg);
            _mm256_storeu_ps(p, g);
            let abs = _mm256_andnot_ps(sign_mask, g);
            let cmp = _mm256_cmp_ps(abs, limit, _CMP_GT_OQ);
            any_clip = _mm256_or_ps(any_clip, cmp);
        }
    });

    let mut clipped = _mm256_movemask_ps(any_clip) != 0;

    while i < len {
        // SAFETY: `i < len` and `data` is valid over its full length per the
        // function's `# Safety` contract.
        unsafe {
            let v = *data.get_unchecked(i) * gain;
            *data.get_unchecked_mut(i) = v;
            if !clipped && v.abs() > 1.0 {
                clipped = true;
            }
        }
        i += 1;
    }
    clipped
}

/// Applies gain and detects clipping in stereo in a single pass using AVX2.
///
/// # Safety
/// Same obligations as [`apply_gain_avx2`] (runtime AVX2 dispatch by the
/// caller; both buffers valid over their full lengths for the call duration;
/// elementwise in-place, any lengths, no alignment requirement). The two
/// channels are processed over `min(left.len(), right.len())` elements;
/// `&mut` exclusivity already guarantees the buffers do not alias.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn apply_gain_and_detect_clipping_stereo_avx2(
    left: &mut [f32],
    right: &mut [f32],
    gain: f32,
) -> bool {
    let n = core::cmp::min(left.len(), right.len());
    let ymm_gain = _mm256_set1_ps(gain);
    let limit = _mm256_set1_ps(1.0);
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let mut any_clip = _mm256_setzero_ps();
    let mut i = 0;

    gain_simd_avx2!(i, n, {
        // SAFETY: this function's `# Safety` contract guarantees the
        // buffer(s) are valid across the whole length and the SIMD macro
        // guard keeps `i + 8 <= len`; `loadu`/`storeu` allow any alignment.
        // ISA: caller must provide x86-64-v3-compatible CPU (AVX2) or
        // aarch64 baseline NEON; the macro does no runtime ISA check.
        unsafe {
            let pl = left.as_mut_ptr().add(i);
            let pr = right.as_mut_ptr().add(i);

            let vl = _mm256_loadu_ps(pl);
            let vr = _mm256_loadu_ps(pr);

            let gl = _mm256_mul_ps(vl, ymm_gain);
            let gr = _mm256_mul_ps(vr, ymm_gain);

            _mm256_storeu_ps(pl, gl);
            _mm256_storeu_ps(pr, gr);

            let abs_l = _mm256_andnot_ps(sign_mask, gl);
            let abs_r = _mm256_andnot_ps(sign_mask, gr);

            let cmp_l = _mm256_cmp_ps(abs_l, limit, _CMP_GT_OQ);
            let cmp_r = _mm256_cmp_ps(abs_r, limit, _CMP_GT_OQ);

            any_clip = _mm256_or_ps(any_clip, _mm256_or_ps(cmp_l, cmp_r));
        }
    });

    let mut clipped = _mm256_movemask_ps(any_clip) != 0;

    while i < n {
        // SAFETY: `i < n = min(left.len(), right.len())`; both buffers are valid
        // over their full lengths per the function's `# Safety` contract.
        unsafe {
            let vl = *left.get_unchecked(i) * gain;
            let vr = *right.get_unchecked(i) * gain;
            *left.get_unchecked_mut(i) = vl;
            *right.get_unchecked_mut(i) = vr;
            if !clipped && (vl.abs() > 1.0 || vr.abs() > 1.0) {
                clipped = true;
            }
        }
        i += 1;
    }
    clipped
}

/// Applies constant gain in stereo via AVX2.
///
/// # Safety
/// Same obligations as [`apply_gain_avx2`] (runtime AVX2 dispatch by the
/// caller; both buffers valid over their full lengths; elementwise in-place,
/// any lengths, no alignment requirement). Processes
/// `min(left.len(), right.len())` elements.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn apply_gain_stereo_avx2(left: &mut [f32], right: &mut [f32], gain: f32) {
    let n = core::cmp::min(left.len(), right.len());
    let ymm_gain = _mm256_set1_ps(gain);
    let mut i = 0;
    gain_kernel_avx2!(
        i,
        n,
        {
            // SAFETY: this function's `# Safety` contract guarantees the
            // buffer(s) are valid across the whole length and the SIMD macro
            // guard keeps `i + 8 <= len`; `loadu`/`storeu` allow any alignment.
            // ISA: caller must provide x86-64-v3-compatible CPU (AVX2) or
            // aarch64 baseline NEON; the macro does no runtime ISA check.
            unsafe {
                let pl = left.as_mut_ptr().add(i);
                let pr = right.as_mut_ptr().add(i);
                _mm256_storeu_ps(pl, _mm256_mul_ps(_mm256_loadu_ps(pl), ymm_gain));
                _mm256_storeu_ps(pr, _mm256_mul_ps(_mm256_loadu_ps(pr), ymm_gain));
            }
        },
        {
            // SAFETY: `i < len` (macro tail guard) and this function's
            // `# Safety` contract guarantees the buffer(s) are valid over the
            // full length.
            unsafe {
                *left.get_unchecked_mut(i) *= gain;
                *right.get_unchecked_mut(i) *= gain;
            }
        }
    );
}

/// Applies linear gain ramp in stereo via AVX2.
///
/// # Safety
/// Same obligations as [`apply_gain_avx2`] (runtime AVX2 dispatch by the
/// caller; both buffers valid over their full lengths; elementwise in-place,
/// any lengths, no alignment requirement). Processes
/// `min(left.len(), right.len())` elements; the ramp gain at element `i` is
/// `start + i * step` in both channels.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn apply_ramp_stereo_avx2(left: &mut [f32], right: &mut [f32], start: f32, step: f32) {
    let n = core::cmp::min(left.len(), right.len());
    let mut i = 0;
    let mut current_ramp = _mm256_set_ps(
        start + 7.0 * step,
        start + 6.0 * step,
        start + 5.0 * step,
        start + 4.0 * step,
        start + 3.0 * step,
        start + 2.0 * step,
        start + 1.0 * step,
        start,
    );
    let v_step_8 = _mm256_set1_ps(8.0 * step);
    gain_simd_avx2!(i, n, {
        // SAFETY: this function's `# Safety` contract guarantees the
        // buffer(s) are valid across the whole length and the SIMD macro
        // guard keeps `i + 8 <= len`; `loadu`/`storeu` allow any alignment.
        // ISA: caller must provide x86-64-v3-compatible CPU (AVX2) or
        // aarch64 baseline NEON; the macro does no runtime ISA check.
        unsafe {
            let pl = left.as_mut_ptr().add(i);
            let pr = right.as_mut_ptr().add(i);
            _mm256_storeu_ps(pl, _mm256_mul_ps(_mm256_loadu_ps(pl), current_ramp));
            _mm256_storeu_ps(pr, _mm256_mul_ps(_mm256_loadu_ps(pr), current_ramp));
            current_ramp = _mm256_add_ps(current_ramp, v_step_8);
        }
    });
    let mut g = start + (i as f32) * step;
    while i < n {
        // SAFETY: `i < n = min(left.len(), right.len())`; both buffers are valid
        // over their full lengths per the function's `# Safety` contract.
        unsafe {
            *left.get_unchecked_mut(i) *= g;
            *right.get_unchecked_mut(i) *= g;
        }
        g += step;
        i += 1;
    }
}

/// Fused gain + dither: `data[i] = data[i] * gain + offset` in a single pass using AVX2+FMA.
///
/// # Safety
/// Same obligations as [`apply_gain_avx2`], plus the CPU must also support
/// FMA (kernel uses `_mm256_fmadd_ps`): runtime dispatch of both features by
/// the caller; `data` valid over its full length; elementwise in-place, any
/// length, no alignment requirement.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn apply_gain_then_dither_avx2(data: &mut [f32], gain: f32, offset: f32) {
    let len = data.len();
    let vg = _mm256_set1_ps(gain);
    let vo = _mm256_set1_ps(offset);
    let mut i = 0;
    gain_kernel_avx2!(
        i,
        len,
        {
            // SAFETY: this function's `# Safety` contract guarantees the
            // buffer(s) are valid across the whole length and the SIMD macro
            // guard keeps `i + 8 <= len`; `loadu`/`storeu` allow any alignment.
            // ISA: caller must provide x86-64-v3-compatible CPU (AVX2) or
            // aarch64 baseline NEON; the macro does no runtime ISA check.
            unsafe {
                let v = _mm256_loadu_ps(data.as_ptr().add(i));
                _mm256_storeu_ps(data.as_mut_ptr().add(i), _mm256_fmadd_ps(v, vg, vo));
            }
        },
        {
            // SAFETY: `i < len` (macro tail guard) and this function's
            // `# Safety` contract guarantees the buffer(s) are valid over the
            // full length.
            unsafe {
                *data.get_unchecked_mut(i) = f32::mul_add(*data.get_unchecked(i), gain, offset);
            }
        }
    );
}

/// Adds a broadcast constant to every element of a mono buffer using AVX2.
///
/// # Safety
/// Same obligations as [`apply_gain_avx2`]: runtime AVX2 dispatch by the
/// caller; `data` valid over its full length; elementwise in-place, any
/// length, no alignment requirement.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn apply_dither_add_avx2(data: &mut [f32], offset: f32) {
    let len = data.len();
    let voffset = _mm256_set1_ps(offset);
    let mut i = 0;
    gain_kernel_avx2!(
        i,
        len,
        {
            // SAFETY: this function's `# Safety` contract guarantees the
            // buffer(s) are valid across the whole length and the SIMD macro
            // guard keeps `i + 8 <= len`; `loadu`/`storeu` allow any alignment.
            // ISA: caller must provide x86-64-v3-compatible CPU (AVX2) or
            // aarch64 baseline NEON; the macro does no runtime ISA check.
            unsafe {
                let p = data.as_mut_ptr().add(i);
                _mm256_storeu_ps(p, _mm256_add_ps(_mm256_loadu_ps(p), voffset));
            }
        },
        {
            // SAFETY: `i < len` (macro tail guard) and this function's
            // `# Safety` contract guarantees the buffer(s) are valid over the
            // full length.
            unsafe {
                *data.get_unchecked_mut(i) += offset;
            }
        }
    );
}

/// Crossfade blend (mono): `out[i] = out[i] * (1.0 - t) + pending[i] * t`.
///
/// Uses the convex combination instead of `fma(pending - out, t, out)` so
/// finite extremes (`out = -f32::MAX`, `pending = f32::MAX`, `t = 0.5`) cannot
/// overflow the intermediate subtraction.
///
/// # Safety
/// Same obligations as [`apply_gain_avx2`] (runtime AVX2+FMA dispatch by the
/// caller; buffers valid for the call duration; elementwise, any length, no
/// alignment requirement). `out` is mutated in place; `pending` is only read
/// and `&mut`/`&` exclusivity already guarantees the two do not alias. Only
/// the first `min(out.len(), pending.len())` elements are blended.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn crossfade_blend_mono_avx2(out: &mut [f32], pending: &[f32], t: f32) {
    let n = core::cmp::min(out.len(), pending.len());
    let mut i = 0;
    let one_minus_t = 1.0 - t;
    let vt = _mm256_set1_ps(t);
    let v_one_minus_t = _mm256_set1_ps(one_minus_t);
    gain_simd_avx2!(i, n, {
        // SAFETY: this function's `# Safety` contract guarantees the
        // buffer(s) are valid across the whole length and the SIMD macro
        // guard keeps `i + 8 <= len`; `loadu`/`storeu` allow any alignment.
        // ISA: caller must provide x86-64-v3-compatible CPU (AVX2) or
        // aarch64 baseline NEON; the macro does no runtime ISA check.
        unsafe {
            let v_out = _mm256_loadu_ps(out.as_ptr().add(i));
            let v_pending = _mm256_loadu_ps(pending.as_ptr().add(i));
            let blended = _mm256_fmadd_ps(v_pending, vt, _mm256_mul_ps(v_out, v_one_minus_t));
            _mm256_storeu_ps(out.as_mut_ptr().add(i), blended);
        }
    });
    while i < n {
        // SAFETY: `i < n = min(out.len(), pending.len())`; both buffers are
        // valid over their full lengths per the function's `# Safety` contract.
        unsafe {
            *out.get_unchecked_mut(i) = f32::mul_add(
                *pending.get_unchecked(i),
                t,
                *out.get_unchecked(i) * one_minus_t,
            );
        }
        i += 1;
    }
}

/// Crossfade blend (mono, per-sample linear ramp):
/// `out[i] = out[i] * (1.0 - t_i) + pending[i] * t_i`, where `t_i = t_start + i * t_step`.
///
/// # Safety
/// Same obligations as [`crossfade_blend_mono_avx2`]: runtime AVX2+FMA dispatch
/// by the caller; buffers valid for the call duration; `t_start` and `t_step`
/// finite; elementwise over `min(out.len(), pending.len())` elements with no
/// alignment requirement.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn crossfade_blend_ramp_mono_avx2(
    out: &mut [f32],
    pending: &[f32],
    t_start: f32,
    t_step: f32,
) {
    let n = core::cmp::min(out.len(), pending.len());
    let mut i = 0;
    let v_one = _mm256_set1_ps(1.0);
    let mut vt = _mm256_set_ps(
        t_start + 7.0 * t_step,
        t_start + 6.0 * t_step,
        t_start + 5.0 * t_step,
        t_start + 4.0 * t_step,
        t_start + 3.0 * t_step,
        t_start + 2.0 * t_step,
        t_start + 1.0 * t_step,
        t_start,
    );
    let v_step_8 = _mm256_set1_ps(8.0 * t_step);
    gain_simd_avx2!(i, n, {
        // SAFETY: this function's `# Safety` contract guarantees the
        // buffer(s) are valid across the whole length and the SIMD macro
        // guard keeps `i + 8 <= len`; `loadu`/`storeu` allow any alignment.
        // ISA: caller must provide x86-64-v3-compatible CPU (AVX2) or
        // aarch64 baseline NEON; the macro does no runtime ISA check.
        unsafe {
            let v_out = _mm256_loadu_ps(out.as_ptr().add(i));
            let v_pending = _mm256_loadu_ps(pending.as_ptr().add(i));
            let v_one_minus_t = _mm256_sub_ps(v_one, vt);
            let blended = _mm256_fmadd_ps(v_pending, vt, _mm256_mul_ps(v_out, v_one_minus_t));
            _mm256_storeu_ps(out.as_mut_ptr().add(i), blended);
            vt = _mm256_add_ps(vt, v_step_8);
        }
    });
    let mut t = t_start + (i as f32) * t_step;
    while i < n {
        // SAFETY: `i < n = min(out.len(), pending.len())`; both buffers are
        // valid over their full lengths per the function's `# Safety` contract.
        unsafe {
            let o = *out.get_unchecked(i);
            let p = *pending.get_unchecked(i);
            *out.get_unchecked_mut(i) = f32::mul_add(p, t, o * (1.0 - t));
        }
        t += t_step;
        i += 1;
    }
}

/// Applies linear gain ramp to a mono buffer via AVX2.
///
/// # Safety
/// Same obligations as [`apply_gain_avx2`]: runtime AVX2 dispatch by the
/// caller; `buffer` valid over its full length; elementwise in-place, any
/// length, no alignment requirement. The gain at element `i` is
/// `start + i * step`.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn apply_ramp_avx2(buffer: &mut [f32], start: f32, step: f32) {
    let len = buffer.len();
    let mut i = 0;
    let mut current_ramp = _mm256_set_ps(
        start + 7.0 * step,
        start + 6.0 * step,
        start + 5.0 * step,
        start + 4.0 * step,
        start + 3.0 * step,
        start + 2.0 * step,
        start + 1.0 * step,
        start,
    );
    let v_step_8 = _mm256_set1_ps(8.0 * step);
    gain_simd_avx2!(i, len, {
        // SAFETY: this function's `# Safety` contract guarantees the
        // buffer(s) are valid across the whole length and the SIMD macro
        // guard keeps `i + 8 <= len`; `loadu`/`storeu` allow any alignment.
        // ISA: caller must provide x86-64-v3-compatible CPU (AVX2) or
        // aarch64 baseline NEON; the macro does no runtime ISA check.
        unsafe {
            let ptr = buffer.as_mut_ptr().add(i);
            _mm256_storeu_ps(ptr, _mm256_mul_ps(_mm256_loadu_ps(ptr), current_ramp));
            current_ramp = _mm256_add_ps(current_ramp, v_step_8);
        }
    });
    let mut m = start + (i as f32) * step;
    while i < len {
        // SAFETY: `i < len`; `buffer` is valid over its full length per the
        // function's `# Safety` contract.
        unsafe {
            *buffer.get_unchecked_mut(i) *= m;
        }
        m += step;
        i += 1;
    }
}

/// Subtracts dither offset, applies gain, and detects clipping in mono in a single pass using AVX2.
///
/// # Safety
/// Same obligations as [`apply_gain_avx2`]: runtime AVX2 dispatch by the
/// caller; `data` valid over its full length; elementwise in-place, any
/// length, no alignment requirement.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn apply_gain_with_dither_and_detect_clipping_mono_avx2(
    data: &mut [f32],
    gain: f32,
    dither_sub: f32,
) -> bool {
    let len = data.len();
    let vg = _mm256_set1_ps(gain);
    let vd = _mm256_set1_ps(dither_sub);
    let limit = _mm256_set1_ps(1.0);
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let mut any_clip = _mm256_setzero_ps();
    let mut i = 0;

    gain_simd_avx2!(i, len, {
        // SAFETY: this function's `# Safety` contract guarantees the
        // buffer(s) are valid across the whole length and the SIMD macro
        // guard keeps `i + 8 <= len`; `loadu`/`storeu` allow any alignment.
        // ISA: caller must provide x86-64-v3-compatible CPU (AVX2) or
        // aarch64 baseline NEON; the macro does no runtime ISA check.
        unsafe {
            let p = data.as_mut_ptr().add(i);
            let v = _mm256_loadu_ps(p);
            let t = _mm256_sub_ps(v, vd);
            let g = _mm256_mul_ps(t, vg);
            _mm256_storeu_ps(p, g);
            let abs = _mm256_andnot_ps(sign_mask, g);
            let cmp = _mm256_cmp_ps(abs, limit, _CMP_GT_OQ);
            any_clip = _mm256_or_ps(any_clip, cmp);
        }
    });

    let mut clipped = _mm256_movemask_ps(any_clip) != 0;

    while i < len {
        // SAFETY: `i < len` and `data` is valid over its full length per the
        // function's `# Safety` contract.
        unsafe {
            let v = (*data.get_unchecked(i) - dither_sub) * gain;
            *data.get_unchecked_mut(i) = v;
            if !clipped && v.abs() > 1.0 {
                clipped = true;
            }
        }
        i += 1;
    }
    clipped
}

/// Subtracts dither offset, applies gain, and detects clipping in stereo in a single pass using AVX2.
///
/// # Safety
/// Same obligations as [`apply_gain_avx2`] (runtime AVX2 dispatch by the
/// caller; both buffers valid over their full lengths; elementwise in-place,
/// any lengths, no alignment requirement). Processes
/// `min(left.len(), right.len())` elements.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn apply_gain_with_dither_and_detect_clipping_stereo_avx2(
    left: &mut [f32],
    right: &mut [f32],
    gain: f32,
    dither_sub: f32,
) -> bool {
    let n = core::cmp::min(left.len(), right.len());
    let ymm_gain = _mm256_set1_ps(gain);
    let vd = _mm256_set1_ps(dither_sub);
    let limit = _mm256_set1_ps(1.0);
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let mut any_clip = _mm256_setzero_ps();
    let mut i = 0;

    gain_simd_avx2!(i, n, {
        // SAFETY: this function's `# Safety` contract guarantees the
        // buffer(s) are valid across the whole length and the SIMD macro
        // guard keeps `i + 8 <= len`; `loadu`/`storeu` allow any alignment.
        // ISA: caller must provide x86-64-v3-compatible CPU (AVX2) or
        // aarch64 baseline NEON; the macro does no runtime ISA check.
        unsafe {
            let pl = left.as_mut_ptr().add(i);
            let pr = right.as_mut_ptr().add(i);

            let vl = _mm256_loadu_ps(pl);
            let vr = _mm256_loadu_ps(pr);

            let tl = _mm256_sub_ps(vl, vd);
            let tr = _mm256_sub_ps(vr, vd);

            let gl = _mm256_mul_ps(tl, ymm_gain);
            let gr = _mm256_mul_ps(tr, ymm_gain);

            _mm256_storeu_ps(pl, gl);
            _mm256_storeu_ps(pr, gr);

            let abs_l = _mm256_andnot_ps(sign_mask, gl);
            let abs_r = _mm256_andnot_ps(sign_mask, gr);

            let cmp_l = _mm256_cmp_ps(abs_l, limit, _CMP_GT_OQ);
            let cmp_r = _mm256_cmp_ps(abs_r, limit, _CMP_GT_OQ);

            any_clip = _mm256_or_ps(any_clip, _mm256_or_ps(cmp_l, cmp_r));
        }
    });

    let mut clipped = _mm256_movemask_ps(any_clip) != 0;

    while i < n {
        // SAFETY: `i < n = min(left.len(), right.len())`; both buffers are valid
        // over their full lengths per the function's `# Safety` contract.
        unsafe {
            let vl = (*left.get_unchecked(i) - dither_sub) * gain;
            let vr = (*right.get_unchecked(i) - dither_sub) * gain;
            *left.get_unchecked_mut(i) = vl;
            *right.get_unchecked_mut(i) = vr;
            if !clipped && (vl.abs() > 1.0 || vr.abs() > 1.0) {
                clipped = true;
            }
        }
        i += 1;
    }
    clipped
}

/// Copies elements from `src` to `dst`, multiplying each by `scale`, using AVX2.
///
/// # Safety
/// Same obligations as [`apply_gain_avx2`]: runtime AVX2 dispatch by the
/// caller; both buffers valid for the call duration; elementwise, any
/// length, no alignment requirement. Only the first
/// `min(src.len(), dst.len())` elements are written to `dst`; `&`/`&mut`
/// exclusivity already guarantees `src` and `dst` do not alias.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn copy_with_scale_avx2(src: &[f32], dst: &mut [f32], scale: f32) {
    let len = src.len().min(dst.len());
    let vs = _mm256_set1_ps(scale);
    let mut i = 0;
    gain_kernel_avx2!(
        i,
        len,
        {
            // SAFETY: this function's `# Safety` contract guarantees the
            // buffer(s) are valid across the whole length and the SIMD macro
            // guard keeps `i + 8 <= len`; `loadu`/`storeu` allow any alignment.
            // ISA: caller must provide x86-64-v3-compatible CPU (AVX2) or
            // aarch64 baseline NEON; the macro does no runtime ISA check.
            unsafe {
                let v = _mm256_loadu_ps(src.as_ptr().add(i));
                _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_mul_ps(v, vs));
            }
        },
        {
            // SAFETY: `i < len` (macro tail guard) and this function's
            // `# Safety` contract guarantees the buffer(s) are valid over the
            // full length.
            unsafe {
                *dst.get_unchecked_mut(i) = *src.get_unchecked(i) * scale;
            }
        }
    );
}
