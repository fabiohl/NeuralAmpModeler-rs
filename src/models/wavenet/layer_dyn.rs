// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Dynamic WaveNet A1 convolutional layer (`WaveNetLayerDyn`) with runtime channel and kernel dimensions.

use super::common::WavenetProcessContext;
use super::conv1d_dyn::Conv1dDyn;
use super::dense_dyn::DenseLayerDyn;
use crate::common::diagnostics::NamErrorCode;
use crate::math::common::SimdMath;
use crate::models::a2::activations::ActivationType;

/// Complete Convolutional Cell (WaveNet Layer) with runtime dimensions.
#[derive(Clone)]
pub struct WaveNetLayerDyn {
    /// This layer's parametric dilated Causal 1D convolution mesh.
    pub(crate) conv1d: Conv1dDyn,
    /// Conditional injection mixing network.
    pub(crate) input_mixin: DenseLayerDyn,
    /// 1x1 decompression linear affine transform of the layer.
    pub(crate) one_by_one: DenseLayerDyn,
    /// Activation function for this layer (default: Tanh).
    pub(crate) activation: ActivationType,
}

impl WaveNetLayerDyn {
    /// Returns the number of heap bytes owned by this layer.
    ///
    /// Covers the dilated convolution weights and the conditioning mixin and
    /// 1×1 projection (weights + biases). The mixin/conv scratch pair is owned
    /// by the enclosing [`WaveNetLayerArrayDyn`](super::layer_array_dyn::WaveNetLayerArrayDyn)
    /// and shared by every layer of the array.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.conv1d.memory_bytes()
            + self.input_mixin.memory_bytes()
            + self.one_by_one.memory_bytes()
    }

    /// Creates a new dynamic WaveNet layer.
    ///
    /// The mixin/conv scratch pair consumed by
    /// [`Self::process_block_with_precision`] is owned by the enclosing layer
    /// array, so this constructor allocates nothing for it; runtime dimensions
    /// support CH > 16.
    ///
    /// # Errors
    /// Returns [`NamErrorCode::InvalidModelTopology`] if dimensions/buffers fail
    /// soundness validation, or [`NamErrorCode::OutOfMemory`] on allocation failure.
    pub fn new(
        ch: usize,
        conv1d: Conv1dDyn,
        input_mixin: DenseLayerDyn,
        one_by_one: DenseLayerDyn,
    ) -> Result<Self, NamErrorCode> {
        let cond = input_mixin.in_ch;
        let layer = Self {
            conv1d,
            input_mixin,
            one_by_one,
            activation: ActivationType::Tanh,
        };
        if !layer.is_sound(ch, cond) {
            return Err(NamErrorCode::InvalidModelTopology);
        }
        Ok(layer)
    }

    /// Returns the dilated causal Conv1D weights.
    #[inline(always)]
    pub fn conv1d(&self) -> &Conv1dDyn {
        &self.conv1d
    }

    /// Returns the conditional input mixin dense layer.
    #[inline(always)]
    pub fn input_mixin(&self) -> &DenseLayerDyn {
        &self.input_mixin
    }

    /// Returns the 1x1 residual projection dense layer.
    #[inline(always)]
    pub fn one_by_one(&self) -> &DenseLayerDyn {
        &self.one_by_one
    }

    /// Returns the layer activation type.
    #[inline(always)]
    pub fn activation(&self) -> &ActivationType {
        &self.activation
    }

    /// Returns whether this layer still satisfies the geometry contract of
    /// [`Self::process_block_with_precision`].
    ///
    /// The scratch-capacity half of the contract is owned by the layer array
    /// (see [`WaveNetLayerArrayDyn::is_sound`](super::layer_array_dyn::WaveNetLayerArrayDyn::is_sound)).
    #[inline]
    pub(crate) fn is_sound(&self, ch: usize, cond: usize) -> bool {
        self.conv1d.in_ch == ch
            && self.conv1d.out_ch == ch
            && self.conv1d.is_sound()
            && self.input_mixin.in_ch == cond
            && self.input_mixin.out_ch == ch
            && self.input_mixin.is_sound()
            && self.one_by_one.in_ch == ch
            && self.one_by_one.out_ch == ch
            && self.one_by_one.is_sound()
    }

    /// Processes a full WaveNet layer with runtime-dimensional scratch buffers.
    ///
    /// Uses dual-frame Conv1D tiling (process_block) for SIMD amortization.
    /// The scratch pair comes from the enclosing array through
    /// [`WavenetProcessContext`], replacing the const-generic stack buffer
    /// `[f32; 1024]` to support CH > 16.
    ///
    /// Uses full-precision f32 weights (no quantization) and exact `f32::tanh`.
    ///
    /// # Safety
    /// Math dispatch via pointer to inlined intrinsic functions.
    #[inline(always)]
    pub unsafe fn process_block_internal<M: SimdMath>(&mut self, ctx: WavenetProcessContext<'_>) {
        let is_hf = crate::math::activations::activation_precision()
            == crate::math::activations::ActivationPrecision::Standard;
        // SAFETY: `ctx` satisfies `process_block_with_precision`'s identical contract.
        unsafe { self.process_block_with_precision::<M>(ctx, is_hf) }
    }

    /// Processes a full dynamic WaveNet layer with a block-hoisted activation precision flag.
    ///
    /// # Safety
    /// Same contract as [`Self::process_block_internal`].
    #[inline(always)]
    pub unsafe fn process_block_with_precision<M: SimdMath>(
        &mut self,
        ctx: WavenetProcessContext<'_>,
        is_hf: bool,
    ) {
        let ch = self.conv1d.in_ch;
        let scratch_len = ctx.num_frames * ch;
        debug_assert!(
            scratch_len <= ctx.scratch_mixin.len(),
            "process_block_with_precision: num_frames*ch ({}) exceeds scratch_mixin ({})",
            scratch_len,
            ctx.scratch_mixin.len()
        );
        debug_assert!(
            scratch_len <= ctx.scratch_conv.len(),
            "process_block_with_precision: num_frames*ch ({}) exceeds scratch_conv ({})",
            scratch_len,
            ctx.scratch_conv.len()
        );

        // SAFETY: the `debug_assert!` above bounds `scratch_len = num_frames * ch` within the
        // scratch buffers (both pre-allocated to `ch * WAVENET_MAX_NUM_FRAMES`), the
        // `layer_buffer` residual slice `lb_offset..lb_offset + scratch_len` is covered by the
        // caller contract on `buffer_start`/`num_frames`, and the inner `unsafe fn` calls
        // (`process_block`, activation and residual kernels) are reached under those same
        // validated preconditions with `M` dispatched by runtime CPUID checks.
        unsafe {
            let mixin_out = &mut ctx.scratch_mixin[..scratch_len];
            self.input_mixin
                .process_block::<M>(ctx.condition, mixin_out, ctx.num_frames);

            let conv_slice = &mut ctx.scratch_conv[..scratch_len];
            self.conv1d.process_block::<M>(
                ctx.layer_buffer,
                conv_slice,
                ctx.buffer_start,
                ctx.num_frames,
                Some(mixin_out),
            );

            if let Some(s) = ctx.seed {
                match &self.activation {
                    ActivationType::ReLU => {
                        M::relu_and_accumulate_with_seed(ctx.head_input, conv_slice, s)
                    }
                    _ if is_hf => M::tanh_and_accumulate_with_seed(ctx.head_input, conv_slice, s),
                    _ => M::tanh_and_accumulate_with_seed_fast(ctx.head_input, conv_slice, s),
                }
            } else if ctx.is_first_layer {
                match &self.activation {
                    ActivationType::ReLU => M::relu_and_overwrite_block(ctx.head_input, conv_slice),
                    _ if is_hf => M::tanh_and_overwrite_block(ctx.head_input, conv_slice),
                    _ => M::tanh_and_overwrite_block_fast(ctx.head_input, conv_slice),
                }
            } else {
                match &self.activation {
                    ActivationType::ReLU => {
                        M::relu_and_accumulate_block(ctx.head_input, conv_slice)
                    }
                    _ if is_hf => M::tanh_and_accumulate_block(ctx.head_input, conv_slice),
                    _ => M::tanh_and_accumulate_block_fast(ctx.head_input, conv_slice),
                }
            }

            let lb_offset = ctx.buffer_start * ch;
            let residual_slice = ctx
                .layer_buffer
                .get_unchecked(lb_offset..lb_offset + scratch_len);

            self.one_by_one.process_residual_batch::<M>(
                conv_slice,
                residual_slice,
                ctx.output,
                ctx.num_frames,
            );
        }
    }
}
