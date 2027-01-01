// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Dual-Frame Processing of Causal WaveNet Convolution.
//!
//! Extension of `Conv1d` with methods that process two frames simultaneously
//! (Temporal Tiling), maximizing weight reuse in registers.
//!
//! ## Cohesion justification (no split)
//!
//! This file is a cohesive unit: a single `impl Conv1d` block extending the
//! static convolution with dual-frame (Temporal Tiling) processing.

use super::conv_input::{store_4_accums, store_8_accums, store_16_accums};
use super::conv1d::Conv1d;
use crate::loader::dispatcher::wavenet::layout::select_interleave_width;
use crate::math::common::{SimdMath, prefetch_strategy_2stage, prefetch_strategy_simple};

impl<const IN: usize, const OUT: usize, const K: usize> Conv1d<IN, OUT, K> {
    /// Fused variant that processes two frames simultaneously, adding Mixin vectors
    /// (conditioning) directly to the accumulators.
    /// This approach maximizes the utilization of weights loaded into registers (Temporal Tiling).
    ///
    /// Uses full-precision f32 weights via `M::dot_product_*_f32_dual_accumulate`
    /// (AVX2/FMA or AVX-512 kernel) with fused bias+mixin initialization and
    /// K-tap accumulation in a single SIMD kernel call.
    ///
    /// # Safety
    /// `layer_buffer` and `mixin` must have appropriate sizes.
    ///
    /// The causal tap read requires `frame_idx_* >= dilation * (K - 1)` for correct
    /// audio; that invariant is owned release-stable by the layer-state construction
    /// (`WaveNetLayerState::new`, see `common.rs`), and the kernel clamps the tap
    /// offsets to the buffer start so a violating caller still cannot produce
    /// an out-of-bounds read in release builds.
    ///
    /// # Portability Note (kept kernel)
    /// Maintained for architectures with ≥ 16 YMM/ZMM registers (AVX-512, ARM
    /// NEON) and for dual-vs-single-frame parity tests. Running this kernel as
    /// a main loop on AVX2 is contraindicated — ~19% regression from register
    /// pressure; see `docs/benchmarks.md` §"Experiment Report: Temporal Tiling
    /// (Dual-Frame) on Conv1D". `WaveNetLayer::process_block_internal` must
    /// keep the Single-Frame loop on x86-64-v3.
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "WaveNet dual conv1d kernel requiring many dimension/stride parameters for causal dilated convolution"
    )]
    pub unsafe fn process_dual_frame_with_mixin<M: SimdMath>(
        &self,
        layer_buffer: &[f32],
        out_frame_f0: &mut [f32],
        out_frame_f1: &mut [f32],
        frame_idx_f0: usize,
        frame_idx_f1: usize,
        mixin_f0: &[f32],
        mixin_f1: &[f32],
    ) {
        let interleave_width = select_interleave_width(OUT);
        let num_blocks = OUT.div_ceil(interleave_width);

        let mut in_taps_f0 = [[0.0f32; IN]; K];
        let mut in_taps_f1 = [[0.0f32; IN]; K];
        for k in 0..K {
            let offset = (self.dilation as isize) * ((k as isize) + 1 - (K as isize));
            // SAFETY: Receptive-field invariant: frame_idx >= dilation*(K-1).
            debug_assert!(
                frame_idx_f0 >= self.dilation * (K - 1) && frame_idx_f1 >= self.dilation * (K - 1),
                "frame_idx f0={} f1={} must be >= dilation*K_minus_1 = {}",
                frame_idx_f0,
                frame_idx_f1,
                self.dilation * (K - 1)
            );
            // R-2 / A4: release-stable `.max(0)` clamp before the `as usize` conversion
            // (F-01 pattern, same as the dynamic kernels) — a sub-threshold frame index
            // reads the buffer start instead of wrapping into an out-of-bounds pointer.
            // On the model path the clamp is statically inactive: the invariant
            // `frame_idx >= dilation * (K-1)` is owned by the layer-state construction
            // (`WaveNetLayerState::new` enforces
            // `buffer_start >= receptive_field_size >= dilation*(K-1)`; see `common.rs`).
            let in_start_f0 = (((frame_idx_f0 as isize) + offset).max(0)) as usize * IN;
            let in_start_f1 = (((frame_idx_f1 as isize) + offset).max(0)) as usize * IN;
            // SAFETY: both `in_start_*` are non-negative by the `.max(0)` clamp above (F-01)
            // and bounded above by `frame_idx * IN < layer_buffer.len()` (the mirrored layer
            // buffer spans `2 * buffer_frames * IN` elements with
            // `frame_idx <= 2 * buffer_frames - 1` via the wrap margin), and the caller
            // contract guarantees `layer_buffer` is sized for the causal receptive field, so
            // both tap copies stay in bounds; destinations are the `[f32; IN]` stack arrays
            // `in_taps_f0[k]`/`in_taps_f1[k]`, and the buffers are distinct (no overlap).
            unsafe {
                std::ptr::copy_nonoverlapping(
                    layer_buffer.as_ptr().add(in_start_f0),
                    in_taps_f0[k].as_mut_ptr(),
                    IN,
                );
                std::ptr::copy_nonoverlapping(
                    layer_buffer.as_ptr().add(in_start_f1),
                    in_taps_f1[k].as_mut_ptr(),
                    IN,
                );
                if let Some(step) = self.dilation.checked_mul(IN) {
                    if self.dilation >= 128 {
                        prefetch_strategy_2stage(
                            layer_buffer.as_ptr().add(in_start_f0),
                            step,
                            k,
                            K,
                            self.dilation,
                        );
                    } else {
                        prefetch_strategy_simple(
                            layer_buffer.as_ptr().add(in_start_f0),
                            step,
                            k,
                            K,
                            self.dilation,
                        );
                    }
                }
            }
        }

        let flat_taps_f0: &[f32] =
            // SAFETY: `in_taps_f0` is a `[[f32; IN]; K]` stack array with all `K * IN` f32
            // elements initialized by the copies above, so reinterpreting its storage as
            // `&[f32]` of length `K * IN` is valid; the pointer is non-null and `f32`-aligned.
            unsafe { core::slice::from_raw_parts(in_taps_f0.as_ptr() as *const f32, K * IN) };
        let flat_taps_f1: &[f32] =
            // SAFETY: `in_taps_f1` is a `[[f32; IN]; K]` stack array with all `K * IN` f32
            // elements initialized by the copies above, so reinterpreting its storage as
            // `&[f32]` of length `K * IN` is valid; the pointer is non-null and `f32`-aligned.
            unsafe { core::slice::from_raw_parts(in_taps_f1.as_ptr() as *const f32, K * IN) };

        for b in 0..num_blocks {
            let out_c = b * interleave_width;
            let w = interleave_width.min(OUT - out_c);
            let w_start = b * K * IN * interleave_width;

            match interleave_width {
                16 => {
                    let mut init_f0 = [0.0f32; 16];
                    let mut init_f1 = [0.0f32; 16];
                    for (j, (item_f0, item_f1)) in init_f0
                        .iter_mut()
                        .zip(init_f1.iter_mut())
                        .enumerate()
                        .take(w)
                    {
                        let idx = out_c + j;
                        if self.do_bias {
                            // SAFETY: `Conv1dDual::try_from_parts` enforces `bias.len() >= OUT`
                            // when `do_bias` is true, and `mixin_f0`/`mixin_f1` have length `OUT`
                            // with `idx = out_c + j < out_c + w <= OUT`.
                            unsafe {
                                *item_f0 =
                                    *self.bias.get_unchecked(idx) + *mixin_f0.get_unchecked(idx);
                                *item_f1 =
                                    *self.bias.get_unchecked(idx) + *mixin_f1.get_unchecked(idx);
                            }
                        } else {
                            // SAFETY: `mixin_f0`/`mixin_f1` have length `OUT` and `idx < OUT`.
                            unsafe {
                                *item_f0 = *mixin_f0.get_unchecked(idx);
                                *item_f1 = *mixin_f1.get_unchecked(idx);
                            }
                        }
                    }
                    // SAFETY: `w_start < num_blocks * 16 * K * IN` because `b < num_blocks`, and
                    // the loader zero-pads the weights buffer to `num_blocks * 16 * K * IN` f32s,
                    // so the slice of `K * IN` `[f32; 16]` blocks lies in bounds; `AlignedVec<f32>`
                    // is 64-byte aligned.
                    let w_slice: &[[f32; 16]] = unsafe {
                        let ptr = self.weights.as_ptr().add(w_start) as *const [f32; 16];
                        core::slice::from_raw_parts(ptr, K * IN)
                    };
                    // SAFETY: `w_slice` (K*IN `[f32; 16]` blocks), `flat_taps_f0`/`flat_taps_f1`
                    // (K*IN f32s each) and `init_f0`/`init_f1` (`[f32; 16]`) match the dual
                    // 16-wide accumulate kernel's required lane counts, and `M` is selected by the
                    // runtime CPUID dispatch matching its `#[target_feature]` backend.
                    let (r_f0, r_f1) = unsafe {
                        M::dot_product_16x_f32_dual_accumulate(
                            w_slice,
                            flat_taps_f0,
                            flat_taps_f1,
                            &init_f0,
                            &init_f1,
                        )
                    };
                    // SAFETY: `out_c` is a block start with `out_c < OUT` and `out_frame_f0` has
                    // `OUT` channels (caller contract), so the store stays in bounds;
                    // `store_16_accums` only takes the full-SIMD path when all 16 lanes are valid
                    // and falls back to guarded scalar writes otherwise.
                    unsafe { store_16_accums(out_frame_f0, out_c, r_f0, OUT) };
                    // SAFETY: `out_c` is a block start with `out_c < OUT` and `out_frame_f1` has
                    // `OUT` channels (caller contract), so the store stays in bounds;
                    // `store_16_accums` only takes the full-SIMD path when all 16 lanes are valid
                    // and falls back to guarded scalar writes otherwise.
                    unsafe { store_16_accums(out_frame_f1, out_c, r_f1, OUT) };
                }
                8 => {
                    let mut init_f0 = [0.0f32; 8];
                    let mut init_f1 = [0.0f32; 8];
                    for (j, (item_f0, item_f1)) in init_f0
                        .iter_mut()
                        .zip(init_f1.iter_mut())
                        .enumerate()
                        .take(w)
                    {
                        let idx = out_c + j;
                        if self.do_bias {
                            // SAFETY: `Conv1dDual::try_from_parts` enforces `bias.len() >= OUT`
                            // when `do_bias` is true, and `mixin_f0`/`mixin_f1` have length `OUT`
                            // with `idx = out_c + j < out_c + w <= OUT`.
                            unsafe {
                                *item_f0 =
                                    *self.bias.get_unchecked(idx) + *mixin_f0.get_unchecked(idx);
                                *item_f1 =
                                    *self.bias.get_unchecked(idx) + *mixin_f1.get_unchecked(idx);
                            }
                        } else {
                            // SAFETY: `mixin_f0`/`mixin_f1` have length `OUT` and `idx < OUT`.
                            unsafe {
                                *item_f0 = *mixin_f0.get_unchecked(idx);
                                *item_f1 = *mixin_f1.get_unchecked(idx);
                            }
                        }
                    }
                    // SAFETY: `w_start < num_blocks * 8 * K * IN` because `b < num_blocks`, and
                    // the loader zero-pads the weights buffer to `num_blocks * 16 * K * IN` f32s,
                    // so the slice of `K * IN` `[f32; 8]` blocks lies in bounds; `AlignedVec<f32>`
                    // is 64-byte aligned.
                    let w_slice: &[[f32; 8]] = unsafe {
                        let ptr = self.weights.as_ptr().add(w_start) as *const [f32; 8];
                        core::slice::from_raw_parts(ptr, K * IN)
                    };
                    // SAFETY: `w_slice` (K*IN `[f32; 8]` blocks), `flat_taps_f0`/`flat_taps_f1`
                    // (K*IN f32s each) and `init_f0`/`init_f1` (`[f32; 8]`) match the dual
                    // 8-wide accumulate kernel's required lane counts, and `M` is selected by the
                    // runtime CPUID dispatch matching its `#[target_feature]` backend.
                    let (r_f0, r_f1) = unsafe {
                        M::dot_product_8x_f32_dual_accumulate(
                            w_slice,
                            flat_taps_f0,
                            flat_taps_f1,
                            &init_f0,
                            &init_f1,
                        )
                    };
                    // SAFETY: `out_c` is a block start with `out_c < OUT` and `out_frame_f0` has
                    // `OUT` channels (caller contract), so the store stays in bounds;
                    // `store_8_accums` only takes the full-SIMD path when all 8 lanes are valid
                    // and falls back to guarded scalar writes otherwise.
                    unsafe { store_8_accums(out_frame_f0, out_c, r_f0, OUT) };
                    // SAFETY: `out_c` is a block start with `out_c < OUT` and `out_frame_f1` has
                    // `OUT` channels (caller contract), so the store stays in bounds;
                    // `store_8_accums` only takes the full-SIMD path when all 8 lanes are valid
                    // and falls back to guarded scalar writes otherwise.
                    unsafe { store_8_accums(out_frame_f1, out_c, r_f1, OUT) };
                }
                _ => {
                    let mut init_f0 = [0.0f32; 4];
                    let mut init_f1 = [0.0f32; 4];
                    for (j, (item_f0, item_f1)) in init_f0
                        .iter_mut()
                        .zip(init_f1.iter_mut())
                        .enumerate()
                        .take(w)
                    {
                        let idx = out_c + j;
                        if self.do_bias {
                            // SAFETY: `Conv1dDual::try_from_parts` enforces `bias.len() >= OUT`
                            // when `do_bias` is true, and `mixin_f0`/`mixin_f1` have length `OUT`
                            // with `idx = out_c + j < out_c + w <= OUT`.
                            unsafe {
                                *item_f0 =
                                    *self.bias.get_unchecked(idx) + *mixin_f0.get_unchecked(idx);
                                *item_f1 =
                                    *self.bias.get_unchecked(idx) + *mixin_f1.get_unchecked(idx);
                            }
                        } else {
                            // SAFETY: `mixin_f0`/`mixin_f1` have length `OUT` and `idx < OUT`.
                            unsafe {
                                *item_f0 = *mixin_f0.get_unchecked(idx);
                                *item_f1 = *mixin_f1.get_unchecked(idx);
                            }
                        }
                    }
                    // SAFETY: `w_start < num_blocks * 4 * K * IN` because `b < num_blocks`, and
                    // the loader zero-pads the weights buffer to `num_blocks * 16 * K * IN` f32s,
                    // so the slice of `K * IN` `[f32; 4]` blocks lies in bounds; `AlignedVec<f32>`
                    // is 64-byte aligned.
                    let w_slice: &[[f32; 4]] = unsafe {
                        let ptr = self.weights.as_ptr().add(w_start) as *const [f32; 4];
                        core::slice::from_raw_parts(ptr, K * IN)
                    };
                    // SAFETY: `w_slice` (K*IN `[f32; 4]` blocks), `flat_taps_f0`/`flat_taps_f1`
                    // (K*IN f32s each) and `init_f0`/`init_f1` (`[f32; 4]`) match the dual
                    // 4-wide accumulate kernel's required lane counts, and `M` is selected by the
                    // runtime CPUID dispatch matching its `#[target_feature]` backend.
                    let (r_f0, r_f1) = unsafe {
                        M::dot_product_4x_f32_dual_accumulate(
                            w_slice,
                            flat_taps_f0,
                            flat_taps_f1,
                            &init_f0,
                            &init_f1,
                        )
                    };
                    // SAFETY: `out_c` is a block start with `out_c < OUT` and `out_frame_f0` has
                    // `OUT` channels (caller contract), so the store stays in bounds;
                    // `store_4_accums` only takes the full-SIMD path when all 4 lanes are valid
                    // and falls back to guarded scalar writes otherwise.
                    unsafe { store_4_accums(out_frame_f0, out_c, r_f0, OUT) };
                    // SAFETY: `out_c` is a block start with `out_c < OUT` and `out_frame_f1` has
                    // `OUT` channels (caller contract), so the store stays in bounds;
                    // `store_4_accums` only takes the full-SIMD path when all 4 lanes are valid
                    // and falls back to guarded scalar writes otherwise.
                    unsafe { store_4_accums(out_frame_f1, out_c, r_f1, OUT) };
                }
            }
        }
    }
}
