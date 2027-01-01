// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! ConvNet feed-forward block: Conv1D → BatchNorm → Activation.
//!
//! Each block is simpler than a WaveNet layer — there is no gating mechanism
//! (no input_mixin / 1x1) and no rechannel projection. Output feeds directly
//! into the next block or the post-stack head.

use crate::common::diagnostics::NamErrorCode;
use crate::math::common::{AlignedVec, SimdMath};
use crate::models::a2::activations::ActivationType;
use crate::models::wavenet::Conv1dDyn;
use crate::models::wavenet::common::WaveNetLayerState;

use super::batch_norm::BatchNorm1D;

/// A single ConvNet feed-forward block.
///
/// Processing pipeline:
/// 1. Write input frames into the causal ring buffer
/// 2. Run causal Conv1D directly into the output slice
/// 3. Apply BatchNorm (affine transform) in-place on output
/// 4. Apply activation function in-place on output
#[derive(Clone)]
#[repr(align(64))]
pub struct ConvNetBlock {
    /// Causal 1D convolution (runtime dimensions).
    pub(crate) conv: Conv1dDyn,
    /// Batch normalization (pre-fused affine transform).
    pub(crate) bn: BatchNorm1D,
    /// Activation function applied after batch norm.
    pub(crate) activation: ActivationType,
    /// Ring buffer state for causal convolution lookback.
    pub(crate) state: WaveNetLayerState,
}

impl ConvNetBlock {
    /// Returns the number of heap bytes owned by this block.
    ///
    /// Covers the causal convolution weights, the batch-norm scale/offset and
    /// the block's ring-buffer state.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.conv.memory_bytes() + self.bn.memory_bytes() + self.state.memory_bytes()
    }

    /// Creates a new `ConvNetBlock` with zero-initialized weights.
    ///
    /// Weights must be populated via `set_conv_weights` / `set_conv_bias`
    /// and `set_bn_params` by the dispatcher.
    pub fn new(
        in_ch: usize,
        out_ch: usize,
        kernel: usize,
        dilation: usize,
        do_bias: bool,
        activation: ActivationType,
        alloc_num: usize,
    ) -> std::io::Result<Self> {
        if let Err(code) = activation.validate_finite() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("ConvNetBlock::new ({code}): non-finite activation parameter"),
            ));
        }
        if in_ch == 0 || out_ch == 0 || kernel == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "ConvNetBlock::new: dimensions must be positive (in_ch={in_ch}, out_ch={out_ch}, kernel={kernel})"
                ),
            ));
        }
        let num_blocks = out_ch.div_ceil(4);
        let weights_len = num_blocks
            .checked_mul(kernel)
            .and_then(|v| v.checked_mul(in_ch))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "ConvNetBlock::new: weight buffer size overflows usize",
                )
            })?;

        let weights = AlignedVec::new(weights_len, 0.0f32)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::OutOfMemory, format!("{e}")))?;
        let bias = AlignedVec::new(out_ch, 0.0f32)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::OutOfMemory, format!("{e}")))?;

        // Release-stable padding/bounds proof (R-2): weights_len is exactly the
        // interleaved-4 padded total, validated again by the constructor.
        let conv =
            Conv1dDyn::try_from_parts(weights, bias, do_bias, dilation, in_ch, out_ch, kernel, 4)
                .map_err(|e| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("ConvNet block conv layout validation failed: {e}"),
                )
            })?;

        let zeros = AlignedVec::new(out_ch, 0.0f32)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::OutOfMemory, format!("{e}")))?;
        let bn = BatchNorm1D::from_fused(out_ch, &zeros, &zeros)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::OutOfMemory, format!("{e}")))?;

        let receptive_field = kernel
            .checked_sub(1)
            .and_then(|k| k.checked_mul(dilation))
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "ConvNetBlock::new: receptive field overflows usize",
                )
            })?;
        let state = WaveNetLayerState::new(in_ch, receptive_field, alloc_num)?;

        Ok(Self {
            conv,
            bn,
            activation,
            state,
        })
    }

    /// Returns the causal 1D convolution layer of this block.
    #[inline(always)]
    pub fn conv(&self) -> &Conv1dDyn {
        &self.conv
    }

    /// Returns the batch normalization layer of this block.
    #[inline(always)]
    pub fn bn(&self) -> &BatchNorm1D {
        &self.bn
    }

    /// Returns the activation function of this block.
    #[inline(always)]
    pub fn activation(&self) -> &ActivationType {
        &self.activation
    }

    /// Returns the causal delay-line ring buffer state of this block.
    #[inline(always)]
    pub fn state(&self) -> &WaveNetLayerState {
        &self.state
    }

    /// Returns the receptive field contribution of this block.
    pub fn receptive_field(&self) -> usize {
        (self.conv.kernel - 1) * self.conv.dilation
    }

    /// Loads convolution weights from a flat f32 slice (legacy truncating API).
    ///
    /// Prefer [`Self::try_set_conv_weights`] for exact-length and finitude validation.
    pub fn set_conv_weights(&mut self, weights: &[f32]) {
        let len = self.conv.weights.len().min(weights.len());
        self.conv.weights[..len].copy_from_slice(&weights[..len]);
    }

    /// Validates exact length and finitude before replacing convolution weights.
    ///
    /// Leaves existing weights untouched if validation fails.
    pub fn try_set_conv_weights(&mut self, weights: &[f32]) -> Result<(), NamErrorCode> {
        if weights.len() != self.conv.weights.len() {
            return Err(NamErrorCode::WeightCountMismatch);
        }
        if !weights.iter().all(|v| v.is_finite()) {
            return Err(NamErrorCode::NamJsonWeightNotFinite);
        }
        self.conv.weights.copy_from_slice(weights);
        Ok(())
    }

    /// Loads convolution bias from a flat f32 slice (legacy truncating API).
    ///
    /// Prefer [`Self::try_set_conv_bias`] for exact-length and finitude validation.
    pub fn set_conv_bias(&mut self, bias: &[f32]) {
        let len = self.conv.bias.len().min(bias.len());
        self.conv.bias[..len].copy_from_slice(&bias[..len]);
    }

    /// Validates exact length and finitude before replacing convolution bias.
    ///
    /// Leaves existing bias untouched if validation fails.
    pub fn try_set_conv_bias(&mut self, bias: &[f32]) -> Result<(), NamErrorCode> {
        if bias.len() != self.conv.bias.len() {
            return Err(NamErrorCode::WeightCountMismatch);
        }
        if !bias.iter().all(|v| v.is_finite()) {
            return Err(NamErrorCode::NamJsonWeightNotFinite);
        }
        self.conv.bias.copy_from_slice(bias);
        Ok(())
    }

    /// Loads pre-fused batch norm parameters.
    pub fn set_bn_params(&mut self, scale: &[f32], offset: &[f32]) -> Result<(), NamErrorCode> {
        self.bn = BatchNorm1D::from_fused(self.conv.out_ch, scale, offset)?;
        Ok(())
    }

    /// Public dispatch wrapper that selects the optimal SIMD path.
    ///
    /// # Safety
    /// Input and output slices must have sizes compatible with the block dimensions:
    /// `input.len() == num_frames * in_ch`, `output.len() == num_frames * out_ch`.
    #[inline(always)]
    pub unsafe fn process_block(&mut self, input: &[f32], output: &mut [f32], num_frames: usize) {
        // SAFETY: this `unsafe fn` is only reachable under its documented
        // preconditions: `input.len() == num_frames * in_ch` and
        // `output.len() == num_frames * out_ch`; `dispatch_simd!` selects a
        // matching `#[target_feature]` backend on runtime CPUID checks.
        unsafe {
            crate::math::common::dispatch_simd!(
                self,
                process_block_internal,
                input,
                output,
                num_frames
            )
        };
    }

    /// SIMD-dispatched processing kernel.
    ///
    /// # Safety
    /// `input.len()` must equal `num_frames * in_ch`.
    /// `output.len()` must equal `num_frames * out_ch`.
    #[inline(always)]
    pub unsafe fn process_block_internal<M: SimdMath>(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        num_frames: usize,
    ) {
        let in_ch = self.conv.in_ch;
        let out_ch = self.conv.out_ch;
        let input_len = num_frames * in_ch;

        let buf_start = self.state.buffer_start * in_ch;
        self.state
            .layer_buffer
            .write_slice_at(buf_start, &input[..input_len]);

        let out_slice = &mut output[..num_frames * out_ch];
        // SAFETY: `conv.process_block::<M>` is an `unsafe fn`; its preconditions
        // hold: `layer_buffer` is large enough for `buffer_start..buffer_start + num_frames`
        // plus kernel lookback, `out_slice` has `num_frames * out_ch` elements, and `M`
        // matches the CPU ISA (top-level `dispatch_simd!`).
        unsafe {
            self.conv.process_block::<M>(
                &self.state.layer_buffer,
                out_slice,
                self.state.buffer_start,
                num_frames,
                None,
            );
        }

        // SAFETY: `out_slice.len() == num_frames * out_ch` and the batch norm was
        // built with `self.conv.out_ch` channels (`set_bn_params`/constructor),
        // satisfying `process_simd`'s `data.len() == num_frames * num_channels`
        // contract; `M` matches the CPU ISA.
        unsafe {
            self.bn.process_simd::<M>(out_slice, num_frames);
        }

        // SAFETY: `out_slice` is a valid mutable slice of `num_frames * out_ch`
        // elements and `M` matches the CPU ISA; both are `apply_simd`'s
        // documented preconditions.
        unsafe {
            self.activation.apply_simd::<M>(out_slice);
        }

        self.state.advance_frames(num_frames, in_ch);
    }
}

#[cfg(test)]
#[path = "convnet_block_test.rs"]
mod tests;
