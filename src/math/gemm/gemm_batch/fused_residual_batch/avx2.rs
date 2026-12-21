// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
// Specialized GEMM micro-kernels utilize unsafe SIMD intrinsics and parameter lists.
#![allow(clippy::too_many_arguments)]

//! Fused Residual GEMM Batch kernels — AVX2.
//!
//! Process multiple audio frames simultaneously for efficient weight reuse.

use crate::arch::simd::*;
use crate::math::gemm::gemm_batch::kernel_macro::gemm_batch_frame_loop_avx2;
use crate::math::gemm::gemm_batch::kernel_macro::gemm_batch_frame_loop_pair_avx2;
use crate::math::gemm::gemm_batch::kernel_macro::gemm_batch_inner_dual_avx2;
use crate::math::gemm::gemm_batch::kernel_macro::gemm_batch_outc_loop_avx2;

/// Fused residual GEMM kernel via AVX2.
///
/// # Safety
/// - `num_frames` must be > 0.
/// - `in_frames.len()` must be a multiple of `num_frames`.
/// - `out_frames.len()` must be a multiple of `num_frames`.
/// - `residual.len()` must be a multiple of `num_frames`.
/// - `weights.len()` must be >= `in_len * out_len` where `in_len = in_frames.len() / num_frames`
///   and `out_len = out_frames.len() / num_frames`.
/// - `residual.len()` must be >= `out_frames.len()`.
/// - If `do_bias` is true, `bias.len()` must be >= `out_len`.
/// - The caller must run on an x86-64-v3-compatible CPU (AVX2+FMA), or on
///   aarch64 with baseline NEON support; `#[target_feature]` does not check CPU.
///
/// All slices must be valid and accessible for reading/writing.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub(crate) unsafe fn fused_gemm_residual_batch_avx2(
    in_frames: &[f32],
    weights: &[f32],
    bias: &[f32],
    residual: &[f32],
    out_frames: &mut [f32],
    num_frames: usize,
    do_bias: bool,
) {
    if num_frames == 0 {
        return;
    }
    assert_eq!(in_frames.len() % num_frames, 0);
    assert_eq!(out_frames.len() % num_frames, 0);
    assert_eq!(residual.len() % num_frames, 0);
    let in_len = in_frames.len() / num_frames;
    let out_len = out_frames.len() / num_frames;
    assert_eq!(in_frames.len(), num_frames * in_len);
    assert_eq!(out_frames.len(), num_frames * out_len);
    assert!(weights.len() >= in_len * out_len);
    assert!(residual.len() >= num_frames * out_len);
    if do_bias {
        assert!(bias.len() >= out_len);
    }

    let mut f = 0;
    gemm_batch_frame_loop_avx2!(
        f,
        num_frames,
        {
            let mut out_c = 0;
            gemm_batch_outc_loop_avx2!(
                out_c,
                out_len,
                {
                    // SAFETY: the caller `# Safety` contract requires exact
                    // `num_frames` multiples (so `in_len`/`out_len` are exact),
                    // `weights.len() >= in_len * out_len`, and `bias.len() >=
                    // out_len` when `do_bias`; the `assert!`s above enforce these bounds in release. The macro guards
                    // (`f + 4 <= num_frames`, `out_c + 8 <= out_len`,
                    // `in_c + 2 <= in_len`) bound every residual/bias/weight/out
                    // index. ISA: caller must provide x86-64-v3 (AVX2+FMA) or
                    // aarch64 NEON; `#[target_feature]` is not a runtime check.
                    unsafe {
                        let res0 = _mm256_loadu_ps(residual.as_ptr().add(f * out_len + out_c));
                        let res1 =
                            _mm256_loadu_ps(residual.as_ptr().add((f + 1) * out_len + out_c));
                        let res2 =
                            _mm256_loadu_ps(residual.as_ptr().add((f + 2) * out_len + out_c));
                        let res3 =
                            _mm256_loadu_ps(residual.as_ptr().add((f + 3) * out_len + out_c));

                        let b = if do_bias {
                            _mm256_loadu_ps(bias.as_ptr().add(out_c))
                        } else {
                            _mm256_setzero_ps()
                        };

                        let mut acc0_lo = _mm256_add_ps(res0, b);
                        let mut acc0_hi = _mm256_setzero_ps();
                        let mut acc1_lo = _mm256_add_ps(res1, b);
                        let mut acc1_hi = _mm256_setzero_ps();
                        let mut acc2_lo = _mm256_add_ps(res2, b);
                        let mut acc2_hi = _mm256_setzero_ps();
                        let mut acc3_lo = _mm256_add_ps(res3, b);
                        let mut acc3_hi = _mm256_setzero_ps();

                        let mut in_c = 0;
                        gemm_batch_inner_dual_avx2!(
                            in_c,
                            in_len,
                            {
                                let wp_lo = weights.as_ptr().add(in_c * out_len + out_c);
                                let vw_lo = _mm256_loadu_ps(wp_lo);
                                let wp_hi = weights.as_ptr().add((in_c + 1) * out_len + out_c);
                                let vw_hi = _mm256_loadu_ps(wp_hi);

                                let vs0_lo =
                                    _mm256_set1_ps(*in_frames.get_unchecked(f * in_len + in_c));
                                let vs0_hi =
                                    _mm256_set1_ps(*in_frames.get_unchecked(f * in_len + in_c + 1));
                                acc0_lo = _mm256_fmadd_ps(vs0_lo, vw_lo, acc0_lo);
                                acc0_hi = _mm256_fmadd_ps(vs0_hi, vw_hi, acc0_hi);

                                let vs1_lo = _mm256_set1_ps(
                                    *in_frames.get_unchecked((f + 1) * in_len + in_c),
                                );
                                let vs1_hi = _mm256_set1_ps(
                                    *in_frames.get_unchecked((f + 1) * in_len + in_c + 1),
                                );
                                acc1_lo = _mm256_fmadd_ps(vs1_lo, vw_lo, acc1_lo);
                                acc1_hi = _mm256_fmadd_ps(vs1_hi, vw_hi, acc1_hi);

                                let vs2_lo = _mm256_set1_ps(
                                    *in_frames.get_unchecked((f + 2) * in_len + in_c),
                                );
                                let vs2_hi = _mm256_set1_ps(
                                    *in_frames.get_unchecked((f + 2) * in_len + in_c + 1),
                                );
                                acc2_lo = _mm256_fmadd_ps(vs2_lo, vw_lo, acc2_lo);
                                acc2_hi = _mm256_fmadd_ps(vs2_hi, vw_hi, acc2_hi);

                                let vs3_lo = _mm256_set1_ps(
                                    *in_frames.get_unchecked((f + 3) * in_len + in_c),
                                );
                                let vs3_hi = _mm256_set1_ps(
                                    *in_frames.get_unchecked((f + 3) * in_len + in_c + 1),
                                );
                                acc3_lo = _mm256_fmadd_ps(vs3_lo, vw_lo, acc3_lo);
                                acc3_hi = _mm256_fmadd_ps(vs3_hi, vw_hi, acc3_hi);
                            },
                            {
                                let wp = weights.as_ptr().add(in_c * out_len + out_c);
                                let vw = _mm256_loadu_ps(wp);
                                let vs0 =
                                    _mm256_set1_ps(*in_frames.get_unchecked(f * in_len + in_c));
                                let vs1 = _mm256_set1_ps(
                                    *in_frames.get_unchecked((f + 1) * in_len + in_c),
                                );
                                let vs2 = _mm256_set1_ps(
                                    *in_frames.get_unchecked((f + 2) * in_len + in_c),
                                );
                                let vs3 = _mm256_set1_ps(
                                    *in_frames.get_unchecked((f + 3) * in_len + in_c),
                                );

                                acc0_lo = _mm256_fmadd_ps(vs0, vw, acc0_lo);
                                acc1_lo = _mm256_fmadd_ps(vs1, vw, acc1_lo);
                                acc2_lo = _mm256_fmadd_ps(vs2, vw, acc2_lo);
                                acc3_lo = _mm256_fmadd_ps(vs3, vw, acc3_lo);
                            }
                        );

                        let acc0 = _mm256_add_ps(acc0_lo, acc0_hi);
                        let acc1 = _mm256_add_ps(acc1_lo, acc1_hi);
                        let acc2 = _mm256_add_ps(acc2_lo, acc2_hi);
                        let acc3 = _mm256_add_ps(acc3_lo, acc3_hi);

                        _mm256_storeu_ps(out_frames.as_mut_ptr().add(f * out_len + out_c), acc0);
                        _mm256_storeu_ps(
                            out_frames.as_mut_ptr().add((f + 1) * out_len + out_c),
                            acc1,
                        );
                        _mm256_storeu_ps(
                            out_frames.as_mut_ptr().add((f + 2) * out_len + out_c),
                            acc2,
                        );
                        _mm256_storeu_ps(
                            out_frames.as_mut_ptr().add((f + 3) * out_len + out_c),
                            acc3,
                        );
                    }
                },
                {
                    // SAFETY: `frame_idx < f + 4` and `out_c < out_len`; the
                    // residual/out/bias/weight extents are guaranteed by the
                    // caller contract (exact multiples + weight/bias lengths),
                    // and re-checked at entry by the `assert!`s. ISA: caller must
                    // provide x86-64-v3 (AVX2+FMA) or aarch64 NEON; no runtime
                    // ISA check is performed here.
                    unsafe {
                        for i in 0..4 {
                            let frame_idx = f + i;
                            let mut sum = *residual.get_unchecked(frame_idx * out_len + out_c);
                            if do_bias {
                                sum += *bias.get_unchecked(out_c);
                            }
                            for in_c in 0..in_len {
                                let w = *weights.get_unchecked(in_c * out_len + out_c);
                                sum += *in_frames.get_unchecked(frame_idx * in_len + in_c) * w;
                            }
                            *out_frames.get_unchecked_mut(frame_idx * out_len + out_c) = sum;
                        }
                    }
                }
            );
        },
        {
            // SAFETY: `in_len`/`out_len`-derived slice ranges and
            // `get_unchecked` indices are within the caller's `# Safety` extents
            // for `weights`/`bias`/`residual`; the loop guards bound the vector
            // widths. All source slices are initialized f32 and `out_frame` is
            // exclusive; `loadu`/`storeu` allow unaligned pointers. ISA: caller
            // must provide x86-64-v3 (AVX2+FMA) or aarch64 baseline NEON; no
            // runtime ISA check.
            unsafe {
                let in_frame = &in_frames[f * in_len..(f + 1) * in_len];
                let out_frame = &mut out_frames[f * out_len..(f + 1) * out_len];
                let res_frame = &residual[f * out_len..(f + 1) * out_len];

                let mut out_c = 0;
                while out_c + 8 <= out_len {
                    let mut accum = _mm256_loadu_ps(res_frame.as_ptr().add(out_c));
                    if do_bias {
                        accum = _mm256_add_ps(accum, _mm256_loadu_ps(bias.as_ptr().add(out_c)));
                    }
                    for in_c in 0..in_len {
                        let vs = _mm256_set1_ps(*in_frame.get_unchecked(in_c));
                        let weight_ptr = weights.as_ptr().add(in_c * out_len + out_c);
                        let vw = _mm256_loadu_ps(weight_ptr);
                        accum = _mm256_fmadd_ps(vs, vw, accum);
                    }
                    _mm256_storeu_ps(out_frame.as_mut_ptr().add(out_c), accum);
                    out_c += 8;
                }
                while out_c < out_len {
                    let mut sum = if do_bias {
                        *bias.get_unchecked(out_c)
                    } else {
                        0.0
                    };
                    sum += *res_frame.get_unchecked(out_c);
                    for in_c in 0..in_len {
                        sum += *in_frame.get_unchecked(in_c)
                            * *weights.get_unchecked(in_c * out_len + out_c);
                    }
                    *out_frame.get_unchecked_mut(out_c) = sum;
                    out_c += 1;
                }
            }
        }
    );
}

/// Fused residual GEMM kernel via AVX2 with native f32 weights.
///
/// # Safety
/// Preconditions are identical to `fused_gemm_residual_batch_avx2`.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub(crate) unsafe fn fused_gemm_residual_batch_f32_avx2(
    in_frames: &[f32],
    weights: &[f32],
    bias: &[f32],
    residual: &[f32],
    out_frames: &mut [f32],
    num_frames: usize,
    do_bias: bool,
) {
    if num_frames == 0 {
        return;
    }
    assert_eq!(in_frames.len() % num_frames, 0);
    assert_eq!(out_frames.len() % num_frames, 0);
    assert_eq!(residual.len() % num_frames, 0);
    let in_len = in_frames.len() / num_frames;
    let out_len = out_frames.len() / num_frames;
    assert_eq!(in_frames.len(), num_frames * in_len);
    assert_eq!(out_frames.len(), num_frames * out_len);
    assert!(weights.len() >= in_len * out_len);
    assert!(residual.len() >= num_frames * out_len);
    if do_bias {
        assert!(bias.len() >= out_len);
    }

    let mut f = 0;
    gemm_batch_frame_loop_avx2!(
        f,
        num_frames,
        {
            let mut out_c = 0;
            gemm_batch_outc_loop_avx2!(
                out_c,
                out_len,
                {
                    // SAFETY: the caller `# Safety` contract requires exact
                    // `num_frames` multiples (so `in_len`/`out_len` are exact),
                    // `weights.len() >= in_len * out_len`, and `bias.len() >=
                    // out_len` when `do_bias`; the `assert!`s above enforce these bounds in release. The macro guards
                    // (`f + 4 <= num_frames`, `out_c + 8 <= out_len`,
                    // `in_c + 2 <= in_len`) bound every residual/bias/weight/out
                    // index. ISA: caller must provide x86-64-v3 (AVX2+FMA) or
                    // aarch64 NEON; `#[target_feature]` is not a runtime check.
                    unsafe {
                        let res0 = _mm256_loadu_ps(residual.as_ptr().add(f * out_len + out_c));
                        let res1 =
                            _mm256_loadu_ps(residual.as_ptr().add((f + 1) * out_len + out_c));
                        let res2 =
                            _mm256_loadu_ps(residual.as_ptr().add((f + 2) * out_len + out_c));
                        let res3 =
                            _mm256_loadu_ps(residual.as_ptr().add((f + 3) * out_len + out_c));

                        let b = if do_bias {
                            _mm256_loadu_ps(bias.as_ptr().add(out_c))
                        } else {
                            _mm256_setzero_ps()
                        };

                        let mut acc0_lo = _mm256_add_ps(res0, b);
                        let mut acc0_hi = _mm256_setzero_ps();
                        let mut acc1_lo = _mm256_add_ps(res1, b);
                        let mut acc1_hi = _mm256_setzero_ps();
                        let mut acc2_lo = _mm256_add_ps(res2, b);
                        let mut acc2_hi = _mm256_setzero_ps();
                        let mut acc3_lo = _mm256_add_ps(res3, b);
                        let mut acc3_hi = _mm256_setzero_ps();

                        let mut in_c = 0;
                        let mut wp_base = weights.as_ptr().add(out_c);
                        gemm_batch_inner_dual_avx2!(
                            in_c,
                            in_len,
                            {
                                let vw_lo = _mm256_loadu_ps(wp_base);
                                let vw_hi = _mm256_loadu_ps(wp_base.add(out_len));

                                let vs0_lo =
                                    _mm256_set1_ps(*in_frames.get_unchecked(f * in_len + in_c));
                                let vs0_hi =
                                    _mm256_set1_ps(*in_frames.get_unchecked(f * in_len + in_c + 1));
                                acc0_lo = _mm256_fmadd_ps(vs0_lo, vw_lo, acc0_lo);
                                acc0_hi = _mm256_fmadd_ps(vs0_hi, vw_hi, acc0_hi);

                                let vs1_lo = _mm256_set1_ps(
                                    *in_frames.get_unchecked((f + 1) * in_len + in_c),
                                );
                                let vs1_hi = _mm256_set1_ps(
                                    *in_frames.get_unchecked((f + 1) * in_len + in_c + 1),
                                );
                                acc1_lo = _mm256_fmadd_ps(vs1_lo, vw_lo, acc1_lo);
                                acc1_hi = _mm256_fmadd_ps(vs1_hi, vw_hi, acc1_hi);

                                let vs2_lo = _mm256_set1_ps(
                                    *in_frames.get_unchecked((f + 2) * in_len + in_c),
                                );
                                let vs2_hi = _mm256_set1_ps(
                                    *in_frames.get_unchecked((f + 2) * in_len + in_c + 1),
                                );
                                acc2_lo = _mm256_fmadd_ps(vs2_lo, vw_lo, acc2_lo);
                                acc2_hi = _mm256_fmadd_ps(vs2_hi, vw_hi, acc2_hi);

                                let vs3_lo = _mm256_set1_ps(
                                    *in_frames.get_unchecked((f + 3) * in_len + in_c),
                                );
                                let vs3_hi = _mm256_set1_ps(
                                    *in_frames.get_unchecked((f + 3) * in_len + in_c + 1),
                                );
                                acc3_lo = _mm256_fmadd_ps(vs3_lo, vw_lo, acc3_lo);
                                acc3_hi = _mm256_fmadd_ps(vs3_hi, vw_hi, acc3_hi);

                                wp_base = wp_base.add(out_len * 2);
                            },
                            {
                                let vw = _mm256_loadu_ps(wp_base);
                                let vs0 =
                                    _mm256_set1_ps(*in_frames.get_unchecked(f * in_len + in_c));
                                let vs1 = _mm256_set1_ps(
                                    *in_frames.get_unchecked((f + 1) * in_len + in_c),
                                );
                                let vs2 = _mm256_set1_ps(
                                    *in_frames.get_unchecked((f + 2) * in_len + in_c),
                                );
                                let vs3 = _mm256_set1_ps(
                                    *in_frames.get_unchecked((f + 3) * in_len + in_c),
                                );

                                acc0_lo = _mm256_fmadd_ps(vs0, vw, acc0_lo);
                                acc1_lo = _mm256_fmadd_ps(vs1, vw, acc1_lo);
                                acc2_lo = _mm256_fmadd_ps(vs2, vw, acc2_lo);
                                acc3_lo = _mm256_fmadd_ps(vs3, vw, acc3_lo);
                            }
                        );

                        let acc0 = _mm256_add_ps(acc0_lo, acc0_hi);
                        let acc1 = _mm256_add_ps(acc1_lo, acc1_hi);
                        let acc2 = _mm256_add_ps(acc2_lo, acc2_hi);
                        let acc3 = _mm256_add_ps(acc3_lo, acc3_hi);

                        _mm256_storeu_ps(out_frames.as_mut_ptr().add(f * out_len + out_c), acc0);
                        _mm256_storeu_ps(
                            out_frames.as_mut_ptr().add((f + 1) * out_len + out_c),
                            acc1,
                        );
                        _mm256_storeu_ps(
                            out_frames.as_mut_ptr().add((f + 2) * out_len + out_c),
                            acc2,
                        );
                        _mm256_storeu_ps(
                            out_frames.as_mut_ptr().add((f + 3) * out_len + out_c),
                            acc3,
                        );
                    }
                },
                {
                    // SAFETY: `frame_idx < f + 4` and `out_c < out_len`; the
                    // residual/out/bias/weight extents are guaranteed by the
                    // caller contract (exact multiples + weight/bias lengths),
                    // and re-checked at entry by the `assert!`s. ISA: caller must
                    // provide x86-64-v3 (AVX2+FMA) or aarch64 NEON; no runtime
                    // ISA check is performed here.
                    unsafe {
                        for i in 0..4 {
                            let frame_idx = f + i;
                            let mut sum = *residual.get_unchecked(frame_idx * out_len + out_c);
                            if do_bias {
                                sum += *bias.get_unchecked(out_c);
                            }
                            let mut wp = weights.as_ptr().add(out_c);
                            for in_c in 0..in_len {
                                let w = *wp;
                                sum += *in_frames.get_unchecked(frame_idx * in_len + in_c) * w;
                                wp = wp.add(out_len);
                            }
                            *out_frames.get_unchecked_mut(frame_idx * out_len + out_c) = sum;
                        }
                    }
                }
            );
        },
        {
            // SAFETY: `in_len`/`out_len`-derived slice ranges and
            // `get_unchecked` indices are within the caller's `# Safety` extents
            // for `weights`/`bias`/`residual`; the loop guards bound the vector
            // widths. All source slices are initialized f32 and `out_frame` is
            // exclusive; `loadu`/`storeu` allow unaligned pointers. ISA: caller
            // must provide x86-64-v3 (AVX2+FMA) or aarch64 baseline NEON; no
            // runtime ISA check.
            unsafe {
                let in_frame = &in_frames[f * in_len..(f + 1) * in_len];
                let out_frame = &mut out_frames[f * out_len..(f + 1) * out_len];
                let res_frame = &residual[f * out_len..(f + 1) * out_len];

                let mut out_c = 0;
                while out_c + 8 <= out_len {
                    let mut accum = _mm256_loadu_ps(res_frame.as_ptr().add(out_c));
                    if do_bias {
                        accum = _mm256_add_ps(accum, _mm256_loadu_ps(bias.as_ptr().add(out_c)));
                    }
                    let mut wp = weights.as_ptr().add(out_c);
                    for in_c in 0..in_len {
                        let vs = _mm256_set1_ps(*in_frame.get_unchecked(in_c));
                        let vw = _mm256_loadu_ps(wp);
                        accum = _mm256_fmadd_ps(vs, vw, accum);
                        wp = wp.add(out_len);
                    }
                    _mm256_storeu_ps(out_frame.as_mut_ptr().add(out_c), accum);
                    out_c += 8;
                }
                while out_c < out_len {
                    let mut sum = if do_bias {
                        *bias.get_unchecked(out_c)
                    } else {
                        0.0
                    };
                    sum += *res_frame.get_unchecked(out_c);
                    let mut wp = weights.as_ptr().add(out_c);
                    for in_c in 0..in_len {
                        sum += *in_frame.get_unchecked(in_c) * *wp;
                        wp = wp.add(out_len);
                    }
                    *out_frame.get_unchecked_mut(out_c) = sum;
                    out_c += 1;
                }
            }
        }
    );
}

/// Const-generic fused residual GEMM kernel (AVX2, native f32 weights).
///
/// # Safety
/// Preconditions are identical to `fused_gemm_residual_batch_f32_avx2`.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
/// # Safety
///
/// Requires AVX2+FMA CPU support and buffer dimensions matching `IN` and `OUT`.
pub unsafe fn fused_gemm_residual_batch_f32_const<const IN: usize, const OUT: usize>(
    in_frames: &[f32],
    weights: &[f32],
    bias: &[f32],
    residual: &[f32],
    out_frames: &mut [f32],
    num_frames: usize,
    do_bias: bool,
) {
    if num_frames == 0 {
        return;
    }
    assert_eq!(in_frames.len(), num_frames * IN);
    assert_eq!(out_frames.len(), num_frames * OUT);
    assert_eq!(residual.len(), num_frames * OUT);
    assert!(weights.len() >= IN * OUT);
    if do_bias {
        assert!(bias.len() >= OUT);
    }

    let mut f = 0;
    gemm_batch_frame_loop_pair_avx2!(
        f,
        num_frames,
        IN <= 8,
        {
            // SAFETY: the caller contract (exact `num_frames` multiples and
            // weight/bias minimums) establishes the frame and weight extents;
            // the macro/loop guards bound `f + 3`, `out_c + 8`, and
            // `out_c + 4`. The `assert!`s above enforce these bounds in release. ISA: caller must provide x86-64-v3 (AVX2+FMA) or aarch64
            // NEON; `#[target_feature]` does not check CPU support.
            unsafe {
                let mut out_c = 0;
                while out_c + 8 <= OUT {
                    let res0 = _mm256_loadu_ps(residual.as_ptr().add(f * OUT + out_c));
                    let res1 = _mm256_loadu_ps(residual.as_ptr().add((f + 1) * OUT + out_c));
                    let res2 = _mm256_loadu_ps(residual.as_ptr().add((f + 2) * OUT + out_c));
                    let res3 = _mm256_loadu_ps(residual.as_ptr().add((f + 3) * OUT + out_c));

                    let b = if do_bias {
                        _mm256_loadu_ps(bias.as_ptr().add(out_c))
                    } else {
                        _mm256_setzero_ps()
                    };

                    let mut acc0_lo = _mm256_add_ps(res0, b);
                    let mut acc0_hi = _mm256_setzero_ps();
                    let mut acc1_lo = _mm256_add_ps(res1, b);
                    let mut acc1_hi = _mm256_setzero_ps();
                    let mut acc2_lo = _mm256_add_ps(res2, b);
                    let mut acc2_hi = _mm256_setzero_ps();
                    let mut acc3_lo = _mm256_add_ps(res3, b);
                    let mut acc3_hi = _mm256_setzero_ps();

                    let mut in_c = 0;
                    gemm_batch_inner_dual_avx2!(
                        in_c,
                        IN,
                        {
                            let wp_lo = weights.as_ptr().add(in_c * OUT + out_c);
                            let vw_lo = _mm256_loadu_ps(wp_lo);
                            let wp_hi = weights.as_ptr().add((in_c + 1) * OUT + out_c);
                            let vw_hi = _mm256_loadu_ps(wp_hi);

                            let vs0_lo = _mm256_set1_ps(*in_frames.get_unchecked(f * IN + in_c));
                            let vs0_hi =
                                _mm256_set1_ps(*in_frames.get_unchecked(f * IN + in_c + 1));
                            acc0_lo = _mm256_fmadd_ps(vs0_lo, vw_lo, acc0_lo);
                            acc0_hi = _mm256_fmadd_ps(vs0_hi, vw_hi, acc0_hi);

                            let vs1_lo =
                                _mm256_set1_ps(*in_frames.get_unchecked((f + 1) * IN + in_c));
                            let vs1_hi =
                                _mm256_set1_ps(*in_frames.get_unchecked((f + 1) * IN + in_c + 1));
                            acc1_lo = _mm256_fmadd_ps(vs1_lo, vw_lo, acc1_lo);
                            acc1_hi = _mm256_fmadd_ps(vs1_hi, vw_hi, acc1_hi);

                            let vs2_lo =
                                _mm256_set1_ps(*in_frames.get_unchecked((f + 2) * IN + in_c));
                            let vs2_hi =
                                _mm256_set1_ps(*in_frames.get_unchecked((f + 2) * IN + in_c + 1));
                            acc2_lo = _mm256_fmadd_ps(vs2_lo, vw_lo, acc2_lo);
                            acc2_hi = _mm256_fmadd_ps(vs2_hi, vw_hi, acc2_hi);

                            let vs3_lo =
                                _mm256_set1_ps(*in_frames.get_unchecked((f + 3) * IN + in_c));
                            let vs3_hi =
                                _mm256_set1_ps(*in_frames.get_unchecked((f + 3) * IN + in_c + 1));
                            acc3_lo = _mm256_fmadd_ps(vs3_lo, vw_lo, acc3_lo);
                            acc3_hi = _mm256_fmadd_ps(vs3_hi, vw_hi, acc3_hi);
                        },
                        {
                            let wp = weights.as_ptr().add(in_c * OUT + out_c);
                            let vw = _mm256_loadu_ps(wp);
                            let vs0 = _mm256_set1_ps(*in_frames.get_unchecked(f * IN + in_c));
                            let vs1 = _mm256_set1_ps(*in_frames.get_unchecked((f + 1) * IN + in_c));
                            let vs2 = _mm256_set1_ps(*in_frames.get_unchecked((f + 2) * IN + in_c));
                            let vs3 = _mm256_set1_ps(*in_frames.get_unchecked((f + 3) * IN + in_c));

                            acc0_lo = _mm256_fmadd_ps(vs0, vw, acc0_lo);
                            acc1_lo = _mm256_fmadd_ps(vs1, vw, acc1_lo);
                            acc2_lo = _mm256_fmadd_ps(vs2, vw, acc2_lo);
                            acc3_lo = _mm256_fmadd_ps(vs3, vw, acc3_lo);
                        }
                    );

                    let acc0 = _mm256_add_ps(acc0_lo, acc0_hi);
                    let acc1 = _mm256_add_ps(acc1_lo, acc1_hi);
                    let acc2 = _mm256_add_ps(acc2_lo, acc2_hi);
                    let acc3 = _mm256_add_ps(acc3_lo, acc3_hi);

                    _mm256_storeu_ps(out_frames.as_mut_ptr().add(f * OUT + out_c), acc0);
                    _mm256_storeu_ps(out_frames.as_mut_ptr().add((f + 1) * OUT + out_c), acc1);
                    _mm256_storeu_ps(out_frames.as_mut_ptr().add((f + 2) * OUT + out_c), acc2);
                    _mm256_storeu_ps(out_frames.as_mut_ptr().add((f + 3) * OUT + out_c), acc3);
                    out_c += 8;
                }

                // 4-wide SSE residual for small output widths (Nano CH=4). Four
                // independent accumulators, one per frame; each lane keeps the
                // scalar order `residual + bias + Σ(in·w)` with separate mul/add,
                // so the result is bit-identical to the scalar tail it replaces.
                while out_c + 4 <= OUT {
                    let res0 = _mm_loadu_ps(residual.as_ptr().add(f * OUT + out_c));
                    let res1 = _mm_loadu_ps(residual.as_ptr().add((f + 1) * OUT + out_c));
                    let res2 = _mm_loadu_ps(residual.as_ptr().add((f + 2) * OUT + out_c));
                    let res3 = _mm_loadu_ps(residual.as_ptr().add((f + 3) * OUT + out_c));

                    let b = if do_bias {
                        _mm_loadu_ps(bias.as_ptr().add(out_c))
                    } else {
                        _mm_setzero_ps()
                    };

                    // Match the scalar batch tail exactly: with no bias the
                    // residual is the seed itself (adding `+0.0` would flip the
                    // sign of a `-0.0` residual).
                    let mut acc0 = if do_bias { _mm_add_ps(res0, b) } else { res0 };
                    let mut acc1 = if do_bias { _mm_add_ps(res1, b) } else { res1 };
                    let mut acc2 = if do_bias { _mm_add_ps(res2, b) } else { res2 };
                    let mut acc3 = if do_bias { _mm_add_ps(res3, b) } else { res3 };

                    for in_c in 0..IN {
                        let vw = _mm_loadu_ps(weights.as_ptr().add(in_c * OUT + out_c));
                        let vs0 = _mm_set1_ps(*in_frames.get_unchecked(f * IN + in_c));
                        let vs1 = _mm_set1_ps(*in_frames.get_unchecked((f + 1) * IN + in_c));
                        let vs2 = _mm_set1_ps(*in_frames.get_unchecked((f + 2) * IN + in_c));
                        let vs3 = _mm_set1_ps(*in_frames.get_unchecked((f + 3) * IN + in_c));

                        acc0 = _mm_add_ps(acc0, _mm_mul_ps(vs0, vw));
                        acc1 = _mm_add_ps(acc1, _mm_mul_ps(vs1, vw));
                        acc2 = _mm_add_ps(acc2, _mm_mul_ps(vs2, vw));
                        acc3 = _mm_add_ps(acc3, _mm_mul_ps(vs3, vw));
                    }

                    _mm_storeu_ps(out_frames.as_mut_ptr().add(f * OUT + out_c), acc0);
                    _mm_storeu_ps(out_frames.as_mut_ptr().add((f + 1) * OUT + out_c), acc1);
                    _mm_storeu_ps(out_frames.as_mut_ptr().add((f + 2) * OUT + out_c), acc2);
                    _mm_storeu_ps(out_frames.as_mut_ptr().add((f + 3) * OUT + out_c), acc3);
                    out_c += 4;
                }

                while out_c < OUT {
                    for i in 0..4 {
                        let frame_idx = f + i;
                        let mut sum = *residual.get_unchecked(frame_idx * OUT + out_c);
                        if do_bias {
                            sum += *bias.get_unchecked(out_c);
                        }
                        for in_c in 0..IN {
                            let w = *weights.get_unchecked(in_c * OUT + out_c);
                            sum += *in_frames.get_unchecked(frame_idx * IN + in_c) * w;
                        }
                        *out_frames.get_unchecked_mut(frame_idx * OUT + out_c) = sum;
                    }
                    out_c += 1;
                }
            }
        },
        {
            // SAFETY: `f * IN + 2*IN` and `f * OUT + 2*OUT` stay within the
            // frame arrays (`f + 1 < num_frames`), and the caller's `# Safety`
            // contract supplies the `weights`/`bias` extents for the callee. ISA:
            // caller must provide x86-64-v3 (AVX2+FMA) or aarch64 baseline NEON;
            // `#[target_feature]` is not a runtime check.
            unsafe {
                fused_gemm_residual_pair_const::<IN, OUT>(
                    in_frames.as_ptr().add(f * IN),
                    weights.as_ptr(),
                    bias.as_ptr(),
                    residual.as_ptr().add(f * OUT),
                    out_frames.as_mut_ptr().add(f * OUT),
                    do_bias,
                );
            }
        },
        {
            // SAFETY: `f + 1 < num_frames`, and the entry `assert!`s above
            // proved `in_frames`, `residual`, `out_frames`, `weights`, and
            // `bias` cover `num_frames` frames of `IN`×`OUT`; data are initialized
            // f32 and the mutable output is disjoint from read regions. ISA:
            // caller must provide x86-64-v3 (AVX2+FMA) or aarch64 baseline NEON;
            // `#[target_feature]` is not a runtime check.
            unsafe {
                let in_frame = in_frames.as_ptr().add(f * IN);
                let out_frame = out_frames.as_mut_ptr().add(f * OUT);
                let res_frame = residual.as_ptr().add(f * OUT);

                let mut out_c = 0;
                while out_c + 8 <= OUT {
                    let mut accum = _mm256_loadu_ps(res_frame.add(out_c));
                    if do_bias {
                        accum = _mm256_add_ps(accum, _mm256_loadu_ps(bias.as_ptr().add(out_c)));
                    }
                    for in_c in 0..IN {
                        let vs = _mm256_set1_ps(*in_frame.add(in_c));
                        let weight_ptr = weights.as_ptr().add(in_c * OUT + out_c);
                        let vw = _mm256_loadu_ps(weight_ptr);
                        accum = _mm256_fmadd_ps(vs, vw, accum);
                    }
                    _mm256_storeu_ps(out_frame.add(out_c), accum);
                    out_c += 8;
                }
                // 4-wide SSE tail for the last frame (Nano CH=4).
                while out_c + 4 <= OUT {
                    // Same seed rule as the scalar reference and the batch block
                    // above: start from the residual, then add bias if present.
                    // This keeps `-0.0` bit-identical across block sizes.
                    let mut accum = _mm_loadu_ps(res_frame.add(out_c));
                    if do_bias {
                        accum = _mm_add_ps(accum, _mm_loadu_ps(bias.as_ptr().add(out_c)));
                    }
                    for in_c in 0..IN {
                        let vs = _mm_set1_ps(*in_frame.add(in_c));
                        let vw = _mm_loadu_ps(weights.as_ptr().add(in_c * OUT + out_c));
                        accum = _mm_add_ps(accum, _mm_mul_ps(vs, vw));
                    }
                    _mm_storeu_ps(out_frame.add(out_c), accum);
                    out_c += 4;
                }
                while out_c < OUT {
                    let mut sum = if do_bias {
                        *bias.get_unchecked(out_c)
                    } else {
                        0.0
                    };
                    sum += *res_frame.add(out_c);
                    for in_c in 0..IN {
                        sum += *in_frame.add(in_c) * *weights.get_unchecked(in_c * OUT + out_c);
                    }
                    *out_frame.add(out_c) = sum;
                    out_c += 1;
                }
            }
        }
    );
}

/// Two-frame tail for [`fused_gemm_residual_batch_f32_const`].
///
/// Uses raw pointer arithmetic after the caller's entry slice-length `assert!`s
/// so LLVM's scalar evolution pass does not emit redundant per-frame slice
/// bounds checks in the pair or single-frame remainder blocks.
///
/// # Safety
/// `in_ptr` must be valid for `2 * IN` elements, `res_ptr` and `out_ptr` for
/// `2 * OUT` elements, `weights_ptr` for `IN * OUT` elements, and `bias_ptr`
/// for `OUT` elements when `do_bias` is `true`. Every read pointer must be
/// aligned for `f32` scalar reads and cover initialized values; `out_ptr` must
/// be writable for `2 * OUT` elements and must not overlap the read regions.
/// The CPU must support AVX2+FMA on x86 (project target x86-64-v3) or baseline
/// NEON on aarch64; `#[target_feature]` does not check CPU support.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
#[inline]
unsafe fn fused_gemm_residual_pair_const<const IN: usize, const OUT: usize>(
    in_ptr: *const f32,
    weights_ptr: *const f32,
    bias_ptr: *const f32,
    res_ptr: *const f32,
    out_ptr: *mut f32,
    do_bias: bool,
) {
    // SAFETY: the caller's `# Safety` requires `in_ptr`/`res_ptr`/`out_ptr` to
    // be valid for the two-frame extents, so `+IN`/`+OUT` stay within them.
    let (in1, out1, res1) = unsafe { (in_ptr.add(IN), out_ptr.add(OUT), res_ptr.add(OUT)) };

    // Two frames, one dependency chain per frame (no reassociation):
    // each output lane keeps the same `residual + bias + Σ(in·w)`
    // order as the single-frame tail it replaces.
    let mut out_c = 0;
    while out_c + 8 <= OUT {
        // SAFETY: `out_c + 8 <= OUT` and the caller contract guarantees the
        // `IN`/`OUT`-element extents for initialized input/weight/bias/residual
        // data and writable non-overlapping output. `loadu`/`storeu` permit
        // unaligned access. ISA: caller must provide AVX2+FMA on x86
        // (x86-64-v3 project target) or baseline NEON on aarch64.
        unsafe {
            let mut acc0 = _mm256_loadu_ps(res_ptr.add(out_c));
            let mut acc1 = _mm256_loadu_ps(res1.add(out_c));
            if do_bias {
                let b = _mm256_loadu_ps(bias_ptr.add(out_c));
                acc0 = _mm256_add_ps(acc0, b);
                acc1 = _mm256_add_ps(acc1, b);
            }
            for in_c in 0..IN {
                let vw = _mm256_loadu_ps(weights_ptr.add(in_c * OUT + out_c));
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(*in_ptr.add(in_c)), vw, acc0);
                acc1 = _mm256_fmadd_ps(_mm256_set1_ps(*in1.add(in_c)), vw, acc1);
            }
            _mm256_storeu_ps(out_ptr.add(out_c), acc0);
            _mm256_storeu_ps(out1.add(out_c), acc1);
        }
        out_c += 8;
    }
    while out_c + 4 <= OUT {
        // SAFETY: `out_c + 4 <= OUT`; same pointer extents, initialized reads,
        // and non-overlap as above. `loadu`/`storeu` permit unaligned access.
        // ISA: caller must provide x86-64-v3 (AVX2+FMA) or aarch64 NEON.
        unsafe {
            let mut acc0 = _mm_loadu_ps(res_ptr.add(out_c));
            let mut acc1 = _mm_loadu_ps(res1.add(out_c));
            if do_bias {
                let b = _mm_loadu_ps(bias_ptr.add(out_c));
                acc0 = _mm_add_ps(acc0, b);
                acc1 = _mm_add_ps(acc1, b);
            }
            for in_c in 0..IN {
                let vw = _mm_loadu_ps(weights_ptr.add(in_c * OUT + out_c));
                acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_set1_ps(*in_ptr.add(in_c)), vw));
                acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_set1_ps(*in1.add(in_c)), vw));
            }
            _mm_storeu_ps(out_ptr.add(out_c), acc0);
            _mm_storeu_ps(out1.add(out_c), acc1);
        }
        out_c += 4;
    }
    while out_c < OUT {
        // SAFETY: `out_c < OUT` and each `in_c < IN`; all pointer accesses stay
        // within the caller-guaranteed extents.
        unsafe {
            for (dst_ptr, src_in, src_res) in [(out_ptr, in_ptr, res_ptr), (out1, in1, res1)] {
                let mut sum = if do_bias { *bias_ptr.add(out_c) } else { 0.0 };
                sum += *src_res.add(out_c);
                for in_c in 0..IN {
                    sum += *src_in.add(in_c) * *weights_ptr.add(in_c * OUT + out_c);
                }
                *dst_ptr.add(out_c) = sum;
            }
        }
        out_c += 1;
    }
}

/// Dedicated 12x12 SIMD (YMM + XMM) batch residual GEMM kernel.
///
/// # Safety
/// Preconditions are identical to `fused_gemm_residual_batch_avx2`.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
/// # Safety
///
/// Requires AVX2+FMA CPU support and buffer dimensions matching 12x12 batch layout.
pub unsafe fn fused_gemm_residual_batch_f32_12x12(
    in_frames: &[f32],
    weights: &[f32],
    bias: &[f32],
    residual: &[f32],
    out_frames: &mut [f32],
    num_frames: usize,
    do_bias: bool,
) {
    if num_frames == 0 {
        return;
    }
    assert_eq!(in_frames.len(), num_frames * 12);
    assert_eq!(out_frames.len(), num_frames * 12);
    assert_eq!(residual.len(), num_frames * 12);
    assert!(weights.len() >= 144);
    if do_bias {
        assert!(bias.len() >= 12);
    }

    use crate::arch::simd::{
        _mm_add_ps, _mm_fmadd_ps, _mm_loadu_ps, _mm_set1_ps, _mm_setzero_ps, _mm_storeu_ps,
        _mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_storeu_ps,
    };

    let mut f = 0;
    while f + 4 <= num_frames {
        // SAFETY: `f + 4 <= num_frames`; the caller contract requires exact
        // 12-wide frame rows (`in_frames`/`out_frames`/`residual` hold
        // `num_frames * 12` elements) and `weights >= 144`, `bias >= 12` when
        // `do_bias`. The `assert!`s above enforce these bounds in release;
        // slices guarantee initialized data and an exclusive output. `loadu` /
        // `storeu` permit unaligned access. ISA: caller must provide x86-64-v3 (AVX2+FMA) or aarch64 NEON;
        // the target-feature attribute is not a runtime CPU check.
        unsafe {
            let res0_lo = _mm256_loadu_ps(residual.as_ptr().add(f * 12));
            let res1_lo = _mm256_loadu_ps(residual.as_ptr().add((f + 1) * 12));
            let res2_lo = _mm256_loadu_ps(residual.as_ptr().add((f + 2) * 12));
            let res3_lo = _mm256_loadu_ps(residual.as_ptr().add((f + 3) * 12));

            let b_lo = if do_bias {
                _mm256_loadu_ps(bias.as_ptr())
            } else {
                _mm256_setzero_ps()
            };

            let mut acc0_lo = _mm256_add_ps(res0_lo, b_lo);
            let mut acc1_lo = _mm256_add_ps(res1_lo, b_lo);
            let mut acc2_lo = _mm256_add_ps(res2_lo, b_lo);
            let mut acc3_lo = _mm256_add_ps(res3_lo, b_lo);

            let res0_hi = _mm_loadu_ps(residual.as_ptr().add(f * 12 + 8));
            let res1_hi = _mm_loadu_ps(residual.as_ptr().add((f + 1) * 12 + 8));
            let res2_hi = _mm_loadu_ps(residual.as_ptr().add((f + 2) * 12 + 8));
            let res3_hi = _mm_loadu_ps(residual.as_ptr().add((f + 3) * 12 + 8));

            let b_hi = if do_bias {
                _mm_loadu_ps(bias.as_ptr().add(8))
            } else {
                _mm_setzero_ps()
            };

            let mut acc0_hi = _mm_add_ps(res0_hi, b_hi);
            let mut acc1_hi = _mm_add_ps(res1_hi, b_hi);
            let mut acc2_hi = _mm_add_ps(res2_hi, b_hi);
            let mut acc3_hi = _mm_add_ps(res3_hi, b_hi);

            for in_c in 0..12 {
                let wp_lo = weights.as_ptr().add(in_c * 12);
                let vw_lo = _mm256_loadu_ps(wp_lo);
                let vw_hi = _mm_loadu_ps(wp_lo.add(8));

                let vs0 = *in_frames.get_unchecked(f * 12 + in_c);
                let vs1 = *in_frames.get_unchecked((f + 1) * 12 + in_c);
                let vs2 = *in_frames.get_unchecked((f + 2) * 12 + in_c);
                let vs3 = *in_frames.get_unchecked((f + 3) * 12 + in_c);

                acc0_lo = _mm256_fmadd_ps(_mm256_set1_ps(vs0), vw_lo, acc0_lo);
                acc1_lo = _mm256_fmadd_ps(_mm256_set1_ps(vs1), vw_lo, acc1_lo);
                acc2_lo = _mm256_fmadd_ps(_mm256_set1_ps(vs2), vw_lo, acc2_lo);
                acc3_lo = _mm256_fmadd_ps(_mm256_set1_ps(vs3), vw_lo, acc3_lo);

                acc0_hi = _mm_fmadd_ps(_mm_set1_ps(vs0), vw_hi, acc0_hi);
                acc1_hi = _mm_fmadd_ps(_mm_set1_ps(vs1), vw_hi, acc1_hi);
                acc2_hi = _mm_fmadd_ps(_mm_set1_ps(vs2), vw_hi, acc2_hi);
                acc3_hi = _mm_fmadd_ps(_mm_set1_ps(vs3), vw_hi, acc3_hi);
            }

            _mm256_storeu_ps(out_frames.as_mut_ptr().add(f * 12), acc0_lo);
            _mm256_storeu_ps(out_frames.as_mut_ptr().add((f + 1) * 12), acc1_lo);
            _mm256_storeu_ps(out_frames.as_mut_ptr().add((f + 2) * 12), acc2_lo);
            _mm256_storeu_ps(out_frames.as_mut_ptr().add((f + 3) * 12), acc3_lo);

            _mm_storeu_ps(out_frames.as_mut_ptr().add(f * 12 + 8), acc0_hi);
            _mm_storeu_ps(out_frames.as_mut_ptr().add((f + 1) * 12 + 8), acc1_hi);
            _mm_storeu_ps(out_frames.as_mut_ptr().add((f + 2) * 12 + 8), acc2_hi);
            _mm_storeu_ps(out_frames.as_mut_ptr().add((f + 3) * 12 + 8), acc3_hi);
        }

        f += 4;
    }

    while f < num_frames {
        // SAFETY: `f < num_frames`; all loads/stores and the outlined pair-tail
        // call use pointers within the `num_frames * 12` / `144` / `12` extents
        // established by the caller contract (the `assert!`s above enforce these bounds in release). ISA: caller must provide x86-64-v3
        // (AVX2+FMA) or aarch64 NEON; target-feature is not a runtime check.
        unsafe {
            if f + 2 == num_frames {
                let offset = f * 12;
                fused_gemm_residual_pair_12x12(
                    in_frames.as_ptr().add(offset),
                    weights.as_ptr(),
                    bias.as_ptr(),
                    residual.as_ptr().add(offset),
                    out_frames.as_mut_ptr().add(offset),
                    do_bias,
                );
                return;
            }
            let res_lo = _mm256_loadu_ps(residual.as_ptr().add(f * 12));
            let b_lo = if do_bias {
                _mm256_loadu_ps(bias.as_ptr())
            } else {
                _mm256_setzero_ps()
            };
            let mut acc_lo = _mm256_add_ps(res_lo, b_lo);

            let res_hi = _mm_loadu_ps(residual.as_ptr().add(f * 12 + 8));
            let b_hi = if do_bias {
                _mm_loadu_ps(bias.as_ptr().add(8))
            } else {
                _mm_setzero_ps()
            };
            let mut acc_hi = _mm_add_ps(res_hi, b_hi);

            for in_c in 0..12 {
                let wp_lo = weights.as_ptr().add(in_c * 12);
                let vw_lo = _mm256_loadu_ps(wp_lo);
                let vw_hi = _mm_loadu_ps(wp_lo.add(8));

                let vs = *in_frames.get_unchecked(f * 12 + in_c);
                acc_lo = _mm256_fmadd_ps(_mm256_set1_ps(vs), vw_lo, acc_lo);
                acc_hi = _mm_fmadd_ps(_mm_set1_ps(vs), vw_hi, acc_hi);
            }

            _mm256_storeu_ps(out_frames.as_mut_ptr().add(f * 12), acc_lo);
            _mm_storeu_ps(out_frames.as_mut_ptr().add(f * 12 + 8), acc_hi);
        }

        f += 1;
    }
}

/// Outlined two-frame tail for the 12x12 kernel.
///
/// Kept out of line with a six-register pointer signature so LLVM tail-calls
/// it (`jmp`) and the single-frame remainder path keeps its leaf red-zone
/// layout without stack-frame expansion.
///
/// # Safety
/// `in_ptr`, `res_ptr`, and `out_ptr` must be valid for 24 `f32` elements,
/// `weights_ptr` for 144 `f32` elements, and `bias_ptr` for 12 `f32` elements
/// when `do_bias` is `true`. Read pointers must be aligned for scalar `f32`
/// accesses and reference initialized values; `out_ptr` must be writable and
/// non-overlapping with read regions. The CPU must support AVX2+FMA on x86
/// (project target x86-64-v3) or baseline NEON on aarch64; target-feature
/// attributes do not check CPU support.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
#[inline(never)]
unsafe fn fused_gemm_residual_pair_12x12(
    in_ptr: *const f32,
    weights_ptr: *const f32,
    bias_ptr: *const f32,
    res_ptr: *const f32,
    out_ptr: *mut f32,
    do_bias: bool,
) {
    // SAFETY: the caller's `# Safety` guarantees initialized `res_ptr` values
    // valid for 24 f32s and `bias_ptr` for 12 when `do_bias`; `loadu` permits
    // unaligned access. ISA: caller must provide x86-64-v3 (AVX2+FMA) or
    // aarch64 baseline NEON.
    let (res0_lo, res1_lo, b_lo) = unsafe {
        (
            _mm256_loadu_ps(res_ptr),
            _mm256_loadu_ps(res_ptr.add(12)),
            if do_bias {
                _mm256_loadu_ps(bias_ptr)
            } else {
                _mm256_setzero_ps()
            },
        )
    };
    let mut acc0_lo = _mm256_add_ps(res0_lo, b_lo);
    let mut acc1_lo = _mm256_add_ps(res1_lo, b_lo);

    // SAFETY: initialized residual data covers offsets 8 and 20; bias covers
    // offset 8. `loadu` permits unaligned access. ISA: caller must provide
    // x86-64-v3 (AVX2+FMA) or aarch64 baseline NEON.
    let (res0_hi, res1_hi, b_hi) = unsafe {
        (
            _mm_loadu_ps(res_ptr.add(8)),
            _mm_loadu_ps(res_ptr.add(20)),
            if do_bias {
                _mm_loadu_ps(bias_ptr.add(8))
            } else {
                _mm_setzero_ps()
            },
        )
    };
    let mut acc0_hi = _mm_add_ps(res0_hi, b_hi);
    let mut acc1_hi = _mm_add_ps(res1_hi, b_hi);

    for in_c in 0..12 {
        // SAFETY: `in_c < 12`; initialized `weights_ptr` covers 144 f32s and
        // `in_ptr` covers 24, so these offsets are in bounds. `loadu` permits
        // unaligned access. ISA: caller must provide x86-64-v3 (AVX2+FMA) or
        // aarch64 baseline NEON.
        unsafe {
            let wp_lo = weights_ptr.add(in_c * 12);
            let vw_lo = _mm256_loadu_ps(wp_lo);
            let vw_hi = _mm_loadu_ps(wp_lo.add(8));

            let vs0 = *in_ptr.add(in_c);
            let vs1 = *in_ptr.add(12 + in_c);

            acc0_lo = _mm256_fmadd_ps(_mm256_set1_ps(vs0), vw_lo, acc0_lo);
            acc1_lo = _mm256_fmadd_ps(_mm256_set1_ps(vs1), vw_lo, acc1_lo);
            acc0_hi = _mm_fmadd_ps(_mm_set1_ps(vs0), vw_hi, acc0_hi);
            acc1_hi = _mm_fmadd_ps(_mm_set1_ps(vs1), vw_hi, acc1_hi);
        }
    }

    // SAFETY: initialized/writable `out_ptr` covers 24 f32 values, so offsets
    // 0, 12, 8, and 20 stay in bounds; `storeu` permits unaligned access. ISA:
    // caller must provide x86-64-v3 (AVX2+FMA) or aarch64 baseline NEON.
    unsafe {
        _mm256_storeu_ps(out_ptr, acc0_lo);
        _mm256_storeu_ps(out_ptr.add(12), acc1_lo);
        _mm_storeu_ps(out_ptr.add(8), acc0_hi);
        _mm_storeu_ps(out_ptr.add(20), acc1_hi);
    }
}
