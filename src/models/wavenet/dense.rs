// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Const-generic 1x1 dense channel-mixing layer (`DenseLayer<IN, OUT>`).

use crate::common::diagnostics::NamErrorCode;
use crate::math::common::{AlignedVec, SimdMath};
use crate::models::ModelError;

/// 1x1 Dense Layer (The Channel Mixer):
/// Think of this layer as a 'digital mixing console'. It blends the various
/// audio channels coming from the previous stage to create the final timbre combination.
#[derive(Clone)]
pub struct DenseLayer<const IN: usize, const OUT: usize> {
    /// Weight matrix: Defines 'how much' of each channel goes into the mix.
    pub weights: AlignedVec<f32>,
    /// Bias: A basic 'volume' adjustment for each output channel.
    pub bias: AlignedVec<f32>,
    /// Flag indicating whether bias should be applied.
    pub do_bias: bool,
}

impl<const IN: usize, const OUT: usize> DenseLayer<IN, OUT> {
    /// Returns the number of heap bytes owned by this dense projection.
    ///
    /// Covers the weight matrix and the bias vector; both are heap-allocated
    /// [`AlignedVec`] buffers.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.weights.memory_bytes() + self.bias.memory_bytes()
    }

    /// Validated constructor (release-stable, off-RT) for a static `DenseLayer`.
    ///
    /// # Errors
    /// Returns an error if:
    /// - `IN == 0` or `OUT == 0`;
    /// - `weights.len() < IN * OUT`;
    /// - `do_bias` is true and `bias.len() < OUT`.
    #[inline]
    pub fn try_from_parts(
        weights: AlignedVec<f32>,
        bias: AlignedVec<f32>,
        do_bias: bool,
    ) -> Result<Self, ModelError> {
        if IN == 0 {
            return Err(ModelError::new(
                NamErrorCode::InvalidModelTopology,
                format!("DenseLayer IN must be >= 1, got {IN}"),
            ));
        }
        if OUT == 0 {
            return Err(ModelError::new(
                NamErrorCode::InvalidModelTopology,
                format!("DenseLayer OUT must be >= 1, got {OUT}"),
            ));
        }
        let min_weights = IN * OUT;
        if weights.len() < min_weights {
            return Err(ModelError::new(
                NamErrorCode::WeightCountMismatch,
                format!(
                    "DenseLayer weights buffer too small: expected >= {min_weights}, got {}",
                    weights.len()
                ),
            ));
        }
        if do_bias && bias.len() < OUT {
            return Err(ModelError::new(
                NamErrorCode::WeightCountMismatch,
                format!(
                    "DenseLayer bias buffer too small: expected >= {OUT}, got {}",
                    bias.len()
                ),
            ));
        }
        Ok(Self {
            weights,
            bias,
            do_bias,
        })
    }

    /// Returns whether this layer still satisfies the size contract of the
    /// unchecked GEMV kernels.
    #[inline]
    pub(crate) fn is_sound(&self) -> bool {
        if IN == 0 || OUT == 0 {
            return false;
        }
        let Some(min_weights) = IN.checked_mul(OUT) else {
            return false;
        };
        self.weights.len() >= min_weights && (!self.do_bias || self.bias.len() >= OUT)
    }

    /// Full-precision f32 fused residual batch.
    ///
    /// Fuses the 1x1 GEMV with bias and residual addition into a single SIMD
    /// pass using the native f32 weight tensor.
    ///
    /// # Safety
    /// The caller must guarantee compatible sizes and buffer validity.
    #[inline(always)]
    pub unsafe fn process_residual_batch<M: SimdMath>(
        &self,
        input: &[f32],
        residual: &[f32],
        output: &mut [f32],
        num_frames: usize,
    ) {
        // SAFETY: the const-generic GEMM kernels are only reached for their matching `IN`/`OUT`
        // shapes with buffers validated by this wrapper's caller contract, and
        // `M::fused_gemm_residual_batch_f32` requires lane counts satisfied by `input`/`output`
        // sized `num_frames` frames of `IN`/`OUT` (caller-guaranteed); `M` is selected by
        // `effective_instruction_set()` and matches its `#[target_feature]` backend (x86-64-v3
        // is a compile-time guarantee, so no runtime AVX2 rejection exists).
        unsafe {
            // Slots with specialized const-generic kernels (immediate addressing — no leaq chains).
            // Built from the shared intrinsic surface, serving both x86_64 (AVX2) and aarch64 (NEON).
            {
                if IN == 4 && OUT == 4 {
                    crate::math::gemm::gemm_batch::fused_gemm_residual_batch_f32_const::<4, 4>(
                        input,
                        &self.weights,
                        &self.bias,
                        residual,
                        output,
                        num_frames,
                        self.do_bias,
                    );
                    return;
                }
                if IN == 8 && OUT == 8 {
                    crate::math::gemm::gemm_batch::fused_gemm_residual_batch_f32_const::<8, 8>(
                        input,
                        &self.weights,
                        &self.bias,
                        residual,
                        output,
                        num_frames,
                        self.do_bias,
                    );
                    return;
                }
                if IN == 12 && OUT == 12 {
                    crate::math::gemm::gemm_batch::fused_gemm_residual_batch_f32_12x12(
                        input,
                        &self.weights,
                        &self.bias,
                        residual,
                        output,
                        num_frames,
                        self.do_bias,
                    );
                    return;
                }
                if IN == 16 && OUT == 16 {
                    crate::math::gemm::gemm_batch::fused_gemm_residual_batch_f32_const::<16, 16>(
                        input,
                        &self.weights,
                        &self.bias,
                        residual,
                        output,
                        num_frames,
                        self.do_bias,
                    );
                    return;
                }
            }
            M::fused_gemm_residual_batch_f32(
                input,
                &self.weights,
                &self.bias,
                residual,
                output,
                num_frames,
                self.do_bias,
            );
        }
    }

    /// Full-precision f32 head projection.
    ///
    /// Dispatches to the appropriate SIMD kernel via the `SimdMath` trait,
    /// replacing the previous scalar triple-nested loop with shape-dependent
    /// vectorization (frame-batching for OUT≤4, channel-batching for OUT≥8).
    ///
    /// # Safety
    /// The caller must ensure that `in_frame` and `out_frame` have sizes
    /// compatible with `IN`, `OUT`, and `num_frames`, and that the SIMD
    /// instructions for `M` are available on the host CPU.
    #[inline(always)]
    pub unsafe fn process_block<M: SimdMath>(
        &self,
        input: &[f32],
        output: &mut [f32],
        num_frames: usize,
    ) {
        // SAFETY: the broadcast GEMV kernels are reached with the target-feature guarantee
        // of the caller's dispatch path (AVX2+FMA on x86_64, NEON on aarch64), and the
        // buffer sizes (`IN`/`OUT` per frame, `num_frames` frames) satisfy the kernel lane counts
        // per this wrapper's documented contract; the generic `M::gemv_*` paths require the same
        // sizes plus `M`'s backend features validated by the runtime CPUID dispatch.
        unsafe {
            {
                if IN == 1 {
                    if self.do_bias {
                        crate::math::gemm::gemv::broadcast_scale_with_bias_f32_avx2::<OUT>(
                            input,
                            &self.weights,
                            &self.bias,
                            output,
                        );
                    } else {
                        crate::math::gemm::gemv::broadcast_scale_f32_avx2::<OUT>(
                            input,
                            &self.weights,
                            output,
                        );
                    }
                    return;
                }
            }
            if self.do_bias {
                M::gemv_with_bias_f32(input, &self.weights, &self.bias, output, num_frames);
            } else {
                M::gemv_no_bias_f32(input, &self.weights, output, num_frames);
            }
        }
    }
}
