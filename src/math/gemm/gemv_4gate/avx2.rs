// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! AVX2 fused 4-gate LSTM GEMV kernel (gate-major `[Gate][IH][Hidden]` layout).

#[cfg(not(target_arch = "aarch64"))]
use crate::arch::simd::*;
#[cfg(not(target_arch = "aarch64"))]
use crate::math::gemm::gemv_4gate::kernel_macro::gemv_4gate_inner_dual_avx2;
#[cfg(not(target_arch = "aarch64"))]
use crate::math::gemm::gemv_4gate::kernel_macro::gemv_4gate_simd_outer_avx2;

/// Performs the linear projection for the 4 "gates" of an LSTM cell simultaneously via AVX2.
///
/// In an LSTM neural network, each step requires computing 4 sub-results (gates). This
/// function executes all these computations at once, ensuring that the network's "memory"
/// update is done with maximum performance and minimum latency.
///
/// # Safety
/// `w0` through `w3` must each contain at least `in_frame.len() *
/// (out_frame.len() / 4)` initialized f32 values. When `do_bias`, `bias` must
/// contain at least `(out_frame.len() / 4) * 4` initialized f32 values. The x86
/// caller must run on x86-64-v3 (AVX2+FMA+F16C); aarch64 uses baseline NEON.
/// `#[target_feature]` enables code but performs no runtime CPU check.
///
/// # Optimization
/// Processes 2 input columns per iteration with 8 independent FMA accumulators
/// (2 per gate: `acc_lo`/`acc_hi`), breaking the serial FMA dependency chain and
/// doubling port utilization on x86-64-v3 (Haswell+) where FMA has ~4–5 cycle
/// latency and 2 execution ports.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
#[expect(
    clippy::too_many_arguments,
    reason = "Performance-critical AVX2 LSTM 4-gate kernel requiring many matrix strides/dimensions for maximum SIMD throughput"
)]
pub unsafe fn gemv_4gate_avx2(
    in_frame: &[f32],
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
    bias: &[f32],
    out_frame: &mut [f32],
    do_bias: bool,
) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64 and `neon::gemv_4gate_neon`
        // validates all slice lengths fail-closed before raw pointer access.
        unsafe {
            neon::gemv_4gate_neon(in_frame, w0, w1, w2, w3, bias, out_frame, do_bias);
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let out_len = out_frame.len() / 4;
        let in_len = in_frame.len();

        // SAFETY: the macro loops keep `out_c + 8 <= out_len` and `in_c + 2 <=
        // in_len`; with `out_frame.len() == 4 * out_len`, `bias.len() >= 4 *
        // out_len` (when `do_bias`), and each `w*.len() >= in_len * out_len`, all
        // 8-lane loads/stores stay in bounds. Slices provide initialized f32 data;
        // `loadu`/`storeu` are unaligned and `out_frame` is exclusive. ISA: x86
        // callers must provide x86-64-v3 (AVX2+FMA+F16C); aarch64 uses baseline
        // NEON. The target-feature attribute performs no runtime CPU check.
        unsafe {
            let mut out_c = 0;
            gemv_4gate_simd_outer_avx2!(
                out_c,
                out_len,
                {
                    let bias_g0 = if do_bias {
                        _mm256_loadu_ps(bias.as_ptr().add(out_c))
                    } else {
                        _mm256_setzero_ps()
                    };
                    let bias_g1 = if do_bias {
                        _mm256_loadu_ps(bias.as_ptr().add(out_len + out_c))
                    } else {
                        _mm256_setzero_ps()
                    };
                    let bias_g2 = if do_bias {
                        _mm256_loadu_ps(bias.as_ptr().add(2 * out_len + out_c))
                    } else {
                        _mm256_setzero_ps()
                    };
                    let bias_g3 = if do_bias {
                        _mm256_loadu_ps(bias.as_ptr().add(3 * out_len + out_c))
                    } else {
                        _mm256_setzero_ps()
                    };

                    let mut acc0_lo = bias_g0;
                    let mut acc0_hi = _mm256_setzero_ps();
                    let mut acc1_lo = bias_g1;
                    let mut acc1_hi = _mm256_setzero_ps();
                    let mut acc2_lo = bias_g2;
                    let mut acc2_hi = _mm256_setzero_ps();
                    let mut acc3_lo = bias_g3;
                    let mut acc3_hi = _mm256_setzero_ps();

                    let mut in_c = 0;
                    gemv_4gate_inner_dual_avx2!(
                        in_c,
                        in_len,
                        {
                            let vs_lo = _mm256_set1_ps(*in_frame.get_unchecked(in_c));
                            let vs_hi = _mm256_set1_ps(*in_frame.get_unchecked(in_c + 1));

                            let wp0_lo = w0.as_ptr().add(in_c * out_len + out_c);
                            let vw0_lo = _mm256_loadu_ps(wp0_lo);
                            acc0_lo = _mm256_fmadd_ps(vs_lo, vw0_lo, acc0_lo);
                            let wp0_hi = w0.as_ptr().add((in_c + 1) * out_len + out_c);
                            let vw0_hi = _mm256_loadu_ps(wp0_hi);
                            acc0_hi = _mm256_fmadd_ps(vs_hi, vw0_hi, acc0_hi);

                            let wp1_lo = w1.as_ptr().add(in_c * out_len + out_c);
                            let vw1_lo = _mm256_loadu_ps(wp1_lo);
                            acc1_lo = _mm256_fmadd_ps(vs_lo, vw1_lo, acc1_lo);
                            let wp1_hi = w1.as_ptr().add((in_c + 1) * out_len + out_c);
                            let vw1_hi = _mm256_loadu_ps(wp1_hi);
                            acc1_hi = _mm256_fmadd_ps(vs_hi, vw1_hi, acc1_hi);

                            let wp2_lo = w2.as_ptr().add(in_c * out_len + out_c);
                            let vw2_lo = _mm256_loadu_ps(wp2_lo);
                            acc2_lo = _mm256_fmadd_ps(vs_lo, vw2_lo, acc2_lo);
                            let wp2_hi = w2.as_ptr().add((in_c + 1) * out_len + out_c);
                            let vw2_hi = _mm256_loadu_ps(wp2_hi);
                            acc2_hi = _mm256_fmadd_ps(vs_hi, vw2_hi, acc2_hi);

                            let wp3_lo = w3.as_ptr().add(in_c * out_len + out_c);
                            let vw3_lo = _mm256_loadu_ps(wp3_lo);
                            acc3_lo = _mm256_fmadd_ps(vs_lo, vw3_lo, acc3_lo);
                            let wp3_hi = w3.as_ptr().add((in_c + 1) * out_len + out_c);
                            let vw3_hi = _mm256_loadu_ps(wp3_hi);
                            acc3_hi = _mm256_fmadd_ps(vs_hi, vw3_hi, acc3_hi);
                        },
                        {
                            let vs = _mm256_set1_ps(*in_frame.get_unchecked(in_c));
                            let wp0 = w0.as_ptr().add(in_c * out_len + out_c);
                            let vw0 = _mm256_loadu_ps(wp0);
                            acc0_lo = _mm256_fmadd_ps(vs, vw0, acc0_lo);
                            let wp1 = w1.as_ptr().add(in_c * out_len + out_c);
                            let vw1 = _mm256_loadu_ps(wp1);
                            acc1_lo = _mm256_fmadd_ps(vs, vw1, acc1_lo);
                            let wp2 = w2.as_ptr().add(in_c * out_len + out_c);
                            let vw2 = _mm256_loadu_ps(wp2);
                            acc2_lo = _mm256_fmadd_ps(vs, vw2, acc2_lo);
                            let wp3 = w3.as_ptr().add(in_c * out_len + out_c);
                            let vw3 = _mm256_loadu_ps(wp3);
                            acc3_lo = _mm256_fmadd_ps(vs, vw3, acc3_lo);
                        }
                    );

                    let acc0 = _mm256_add_ps(acc0_lo, acc0_hi);
                    let acc1 = _mm256_add_ps(acc1_lo, acc1_hi);
                    let acc2 = _mm256_add_ps(acc2_lo, acc2_hi);
                    let acc3 = _mm256_add_ps(acc3_lo, acc3_hi);

                    _mm256_storeu_ps(out_frame.as_mut_ptr().add(out_c), acc0);
                    _mm256_storeu_ps(out_frame.as_mut_ptr().add(out_len + out_c), acc1);
                    _mm256_storeu_ps(out_frame.as_mut_ptr().add(2 * out_len + out_c), acc2);
                    _mm256_storeu_ps(out_frame.as_mut_ptr().add(3 * out_len + out_c), acc3);
                },
                {
                    let mut sum0 = if do_bias { bias[out_c] } else { 0.0 };
                    let mut sum1 = if do_bias { bias[out_len + out_c] } else { 0.0 };
                    let mut sum2 = if do_bias {
                        bias[2 * out_len + out_c]
                    } else {
                        0.0
                    };
                    let mut sum3 = if do_bias {
                        bias[3 * out_len + out_c]
                    } else {
                        0.0
                    };

                    for in_c in 0..in_len {
                        let s = *in_frame.get_unchecked(in_c);
                        sum0 += s * w0.get_unchecked(in_c * out_len + out_c);
                        sum1 += s * w1.get_unchecked(in_c * out_len + out_c);
                        sum2 += s * w2.get_unchecked(in_c * out_len + out_c);
                        sum3 += s * w3.get_unchecked(in_c * out_len + out_c);
                    }

                    *out_frame.get_unchecked_mut(out_c) = sum0;
                    *out_frame.get_unchecked_mut(out_len + out_c) = sum1;
                    *out_frame.get_unchecked_mut(2 * out_len + out_c) = sum2;
                    *out_frame.get_unchecked_mut(3 * out_len + out_c) = sum3;
                }
            );
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::{
        float32x4_t, vdupq_n_f32, vfmaq_f32, vfmaq_laneq_f32, vld1q_f32, vst1q_f32,
    };

    /// Processes `BLOCKS * 4` contiguous output channels starting at `out_c`
    /// across all 4 gates in a single pass over `in_frame` (`in_c += 4` with
    /// `vld1q_f32` + `vfmaq_laneq_f32`, plus 0..3 remainder).
    ///
    /// # Safety
    /// Caller must ensure `out_c + BLOCKS * 4 <= out_len`, each `w*` has at
    /// least `in_len * out_len` f32s, `out_ptr` has `4 * out_len` f32s, and
    /// when `do_bias`, `bias_ptr` has `4 * out_len` f32s.
    #[inline]
    #[target_feature(enable = "neon")]
    #[expect(
        clippy::too_many_arguments,
        reason = "NEON 4-gate strip kernel passes gate weight pointers and strides directly to avoid struct indirection"
    )]
    unsafe fn gemv_4gate_strip<const BLOCKS: usize>(
        in_ptr: *const f32,
        in_len: usize,
        w0: *const f32,
        w1: *const f32,
        w2: *const f32,
        w3: *const f32,
        bias_ptr: *const f32,
        out_ptr: *mut f32,
        out_c: usize,
        out_len: usize,
        do_bias: bool,
    ) {
        // SAFETY: caller validated all slice extents for `out_c + BLOCKS * 4 <= out_len`
        // and `in_len * out_len` weight matrices.
        unsafe {
            let zero = vdupq_n_f32(0.0);
            let mut a0: [float32x4_t; BLOCKS] = if do_bias {
                core::array::from_fn(|b| vld1q_f32(bias_ptr.add(out_c + b * 4)))
            } else {
                [zero; BLOCKS]
            };
            let mut a1: [float32x4_t; BLOCKS] = if do_bias {
                core::array::from_fn(|b| vld1q_f32(bias_ptr.add(out_len + out_c + b * 4)))
            } else {
                [zero; BLOCKS]
            };
            let mut a2: [float32x4_t; BLOCKS] = if do_bias {
                core::array::from_fn(|b| vld1q_f32(bias_ptr.add(2 * out_len + out_c + b * 4)))
            } else {
                [zero; BLOCKS]
            };
            let mut a3: [float32x4_t; BLOCKS] = if do_bias {
                core::array::from_fn(|b| vld1q_f32(bias_ptr.add(3 * out_len + out_c + b * 4)))
            } else {
                [zero; BLOCKS]
            };

            let w0_col = w0.add(out_c);
            let w1_col = w1.add(out_c);
            let w2_col = w2.add(out_c);
            let w3_col = w3.add(out_c);

            macro_rules! step_lane {
                ($iv:ident, $row:expr, $lane:literal) => {{
                    let row_off = ($row) * out_len;
                    let p0 = w0_col.add(row_off);
                    let p1 = w1_col.add(row_off);
                    let p2 = w2_col.add(row_off);
                    let p3 = w3_col.add(row_off);
                    for b in 0..BLOCKS {
                        let off = b * 4;
                        a0[b] = vfmaq_laneq_f32::<$lane>(a0[b], vld1q_f32(p0.add(off)), $iv);
                        a1[b] = vfmaq_laneq_f32::<$lane>(a1[b], vld1q_f32(p1.add(off)), $iv);
                        a2[b] = vfmaq_laneq_f32::<$lane>(a2[b], vld1q_f32(p2.add(off)), $iv);
                        a3[b] = vfmaq_laneq_f32::<$lane>(a3[b], vld1q_f32(p3.add(off)), $iv);
                    }
                }};
            }

            let in4 = in_len & !3;
            let mut in_c = 0usize;
            while in_c < in4 {
                let iv = vld1q_f32(in_ptr.add(in_c));
                step_lane!(iv, in_c, 0);
                step_lane!(iv, in_c + 1, 1);
                step_lane!(iv, in_c + 2, 2);
                step_lane!(iv, in_c + 3, 3);
                in_c += 4;
            }
            while in_c < in_len {
                let sv = vdupq_n_f32(*in_ptr.add(in_c));
                let row_off = in_c * out_len;
                let p0 = w0_col.add(row_off);
                let p1 = w1_col.add(row_off);
                let p2 = w2_col.add(row_off);
                let p3 = w3_col.add(row_off);
                for b in 0..BLOCKS {
                    let off = b * 4;
                    a0[b] = vfmaq_f32(a0[b], vld1q_f32(p0.add(off)), sv);
                    a1[b] = vfmaq_f32(a1[b], vld1q_f32(p1.add(off)), sv);
                    a2[b] = vfmaq_f32(a2[b], vld1q_f32(p2.add(off)), sv);
                    a3[b] = vfmaq_f32(a3[b], vld1q_f32(p3.add(off)), sv);
                }
                in_c += 1;
            }

            for b in 0..BLOCKS {
                let off = out_c + b * 4;
                vst1q_f32(out_ptr.add(off), a0[b]);
                vst1q_f32(out_ptr.add(out_len + off), a1[b]);
                vst1q_f32(out_ptr.add(2 * out_len + off), a2[b]);
                vst1q_f32(out_ptr.add(3 * out_len + off), a3[b]);
            }
        }
    }

    /// Native AArch64 NEON 4-gate LSTM GEMV kernel.
    ///
    /// Eliminates scalar tails for all multiples of 4 (including `H = 12` and
    /// `H = 20`), loads 4 inputs at a time via `vld1q_f32` + `vfmaq_laneq_f32`,
    /// and completes `H = 4, 8, 12, 16` in a single pass over `in_frame`.
    #[inline]
    #[target_feature(enable = "neon")]
    #[expect(
        clippy::too_many_arguments,
        reason = "NEON 4-gate LSTM kernel mirrors gemv_4gate_avx2 signature directly"
    )]
    pub(super) unsafe fn gemv_4gate_neon(
        in_frame: &[f32],
        w0: &[f32],
        w1: &[f32],
        w2: &[f32],
        w3: &[f32],
        bias: &[f32],
        out_frame: &mut [f32],
        do_bias: bool,
    ) {
        let out_len = out_frame.len() / 4;
        let in_len = in_frame.len();
        if out_len == 0 {
            return;
        }
        let needed_w = match in_len.checked_mul(out_len) {
            Some(n) => n,
            None => return,
        };
        if w0.len() < needed_w
            || w1.len() < needed_w
            || w2.len() < needed_w
            || w3.len() < needed_w
            || (do_bias && bias.len() < out_len * 4)
        {
            return;
        }

        let in_ptr = in_frame.as_ptr();
        let w0_ptr = w0.as_ptr();
        let w1_ptr = w1.as_ptr();
        let w2_ptr = w2.as_ptr();
        let w3_ptr = w3.as_ptr();
        let bias_ptr = bias.as_ptr();
        let out_ptr = out_frame.as_mut_ptr();

        // SAFETY: all slice lengths are validated above.
        unsafe {
            match out_len {
                4 => {
                    gemv_4gate_strip::<1>(
                        in_ptr, in_len, w0_ptr, w1_ptr, w2_ptr, w3_ptr, bias_ptr, out_ptr, 0,
                        out_len, do_bias,
                    );
                    return;
                }
                8 => {
                    gemv_4gate_strip::<2>(
                        in_ptr, in_len, w0_ptr, w1_ptr, w2_ptr, w3_ptr, bias_ptr, out_ptr, 0,
                        out_len, do_bias,
                    );
                    return;
                }
                12 => {
                    gemv_4gate_strip::<3>(
                        in_ptr, in_len, w0_ptr, w1_ptr, w2_ptr, w3_ptr, bias_ptr, out_ptr, 0,
                        out_len, do_bias,
                    );
                    return;
                }
                16 => {
                    gemv_4gate_strip::<4>(
                        in_ptr, in_len, w0_ptr, w1_ptr, w2_ptr, w3_ptr, bias_ptr, out_ptr, 0,
                        out_len, do_bias,
                    );
                    return;
                }
                _ => {}
            }

            let mut out_c = 0usize;
            while out_c + 16 <= out_len {
                gemv_4gate_strip::<4>(
                    in_ptr, in_len, w0_ptr, w1_ptr, w2_ptr, w3_ptr, bias_ptr, out_ptr, out_c,
                    out_len, do_bias,
                );
                out_c += 16;
            }
            while out_c + 8 <= out_len {
                gemv_4gate_strip::<2>(
                    in_ptr, in_len, w0_ptr, w1_ptr, w2_ptr, w3_ptr, bias_ptr, out_ptr, out_c,
                    out_len, do_bias,
                );
                out_c += 8;
            }
            while out_c + 4 <= out_len {
                gemv_4gate_strip::<1>(
                    in_ptr, in_len, w0_ptr, w1_ptr, w2_ptr, w3_ptr, bias_ptr, out_ptr, out_c,
                    out_len, do_bias,
                );
                out_c += 4;
            }
            while out_c < out_len {
                let mut sum0 = if do_bias { *bias_ptr.add(out_c) } else { 0.0 };
                let mut sum1 = if do_bias {
                    *bias_ptr.add(out_len + out_c)
                } else {
                    0.0
                };
                let mut sum2 = if do_bias {
                    *bias_ptr.add(2 * out_len + out_c)
                } else {
                    0.0
                };
                let mut sum3 = if do_bias {
                    *bias_ptr.add(3 * out_len + out_c)
                } else {
                    0.0
                };
                for in_c in 0..in_len {
                    let s = *in_ptr.add(in_c);
                    let idx = in_c * out_len + out_c;
                    sum0 = s.mul_add(*w0_ptr.add(idx), sum0);
                    sum1 = s.mul_add(*w1_ptr.add(idx), sum1);
                    sum2 = s.mul_add(*w2_ptr.add(idx), sum2);
                    sum3 = s.mul_add(*w3_ptr.add(idx), sum3);
                }
                *out_ptr.add(out_c) = sum0;
                *out_ptr.add(out_len + out_c) = sum1;
                *out_ptr.add(2 * out_len + out_c) = sum2;
                *out_ptr.add(3 * out_len + out_c) = sum3;
                out_c += 1;
            }
        }
    }
}
