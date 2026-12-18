// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Const-generic WaveNet A1 convolutional layer (`WaveNetLayer<COND, CH, K>`).

use super::common::{WAVENET_MAX_NUM_FRAMES, WavenetProcessContext};
use super::conv1d::Conv1d;
use super::dense::DenseLayer;
use crate::common::diagnostics::NamErrorCode;
use crate::math::common::{AlignedVec, SimdMath};
use crate::models::a2::activations::ActivationType;

#[cfg(test)]
pub(crate) use telemetry_vars::*;

#[cfg(test)]
mod telemetry_vars {
    use std::cell::RefCell;
    use std::time::Duration;

    thread_local! {
        /// Cumulative time spent in the conditioning mixin stage (test telemetry).
        pub static ACC_MIXIN: RefCell<Duration> = const { RefCell::new(Duration::ZERO) };
        /// Cumulative time spent in the dilated Conv1D stage (test telemetry).
        pub static ACC_CONV: RefCell<Duration> = const { RefCell::new(Duration::ZERO) };
        /// Cumulative time spent in the layer activation stage (test telemetry).
        pub static ACC_TANH: RefCell<Duration> = const { RefCell::new(Duration::ZERO) };
        /// Cumulative time spent in the 1x1 projection stage (test telemetry).
        pub static ACC_ONE_BY_ONE: RefCell<Duration> = const { RefCell::new(Duration::ZERO) };
        /// Enables per-stage timing capture on the current thread during tests.
        pub static TELEMETRY_ACTIVE: RefCell<bool> = const { RefCell::new(false) };
    }
}

/// Complete Convolutional Cell (WaveNet Layer).
#[derive(Clone)]
pub struct WaveNetLayer<const COND: usize, const CH: usize, const K: usize> {
    /// This layer's parametric dilated Causal 1D convolution mesh.
    pub(crate) conv1d: Conv1d<CH, CH, K>,
    /// Conditional injection mixing network.
    pub(crate) input_mixin: DenseLayer<COND, CH>,
    /// 1x1 decompression linear affine transform of the layer.
    pub(crate) one_by_one: DenseLayer<CH, CH>,
    /// Activation function for this layer (default: Tanh).
    pub(crate) activation: ActivationType,
    /// Pre-allocated scratch buffer for conditioning mixin output
    /// (size: `CH * WAVENET_MAX_NUM_FRAMES`).
    pub(crate) scratch_mixin: AlignedVec<f32>,
    /// Pre-allocated scratch buffer for Conv1D + mixin intermediate results
    /// (size: `CH * WAVENET_MAX_NUM_FRAMES`).
    pub(crate) scratch_conv: AlignedVec<f32>,
}

impl<const COND: usize, const CH: usize, const K: usize> WaveNetLayer<COND, CH, K> {
    /// Returns the number of heap bytes owned by this layer.
    ///
    /// Covers the dilated convolution weights, the conditioning mixin and the
    /// 1×1 projection (weights + biases), and the two per-layer scratch
    /// buffers.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.conv1d.memory_bytes()
            + self.input_mixin.memory_bytes()
            + self.one_by_one.memory_bytes()
            + self.scratch_mixin.memory_bytes()
            + self.scratch_conv.memory_bytes()
    }

    /// Constructs a validated static `WaveNetLayer`.
    ///
    /// Pre-allocates the scratch buffers and validates all tensor dimensions.
    ///
    /// # Errors
    /// Returns [`NamErrorCode::InvalidModelTopology`] if dimensions or buffer
    /// invariants fail, or [`NamErrorCode::OutOfMemory`] on allocation failure.
    pub fn new(
        conv1d: Conv1d<CH, CH, K>,
        input_mixin: DenseLayer<COND, CH>,
        one_by_one: DenseLayer<CH, CH>,
        activation: ActivationType,
    ) -> Result<Self, NamErrorCode> {
        activation.validate_finite()?;
        let scratch_size = CH
            .checked_mul(WAVENET_MAX_NUM_FRAMES)
            .ok_or(NamErrorCode::InvalidModelTopology)?;
        let layer = Self {
            conv1d,
            input_mixin,
            one_by_one,
            activation,
            scratch_mixin: AlignedVec::new(scratch_size, 0.0f32)?,
            scratch_conv: AlignedVec::new(scratch_size, 0.0f32)?,
        };
        if !layer.is_sound() {
            return Err(NamErrorCode::InvalidModelTopology);
        }
        Ok(layer)
    }

    /// Returns the dilated causal Conv1D weights.
    #[inline(always)]
    pub fn conv1d(&self) -> &Conv1d<CH, CH, K> {
        &self.conv1d
    }

    /// Returns the conditional input mixin dense layer.
    #[inline(always)]
    pub fn input_mixin(&self) -> &DenseLayer<COND, CH> {
        &self.input_mixin
    }

    /// Returns the 1x1 residual projection dense layer.
    #[inline(always)]
    pub fn one_by_one(&self) -> &DenseLayer<CH, CH> {
        &self.one_by_one
    }

    /// Returns the layer activation type.
    #[inline(always)]
    pub fn activation(&self) -> &ActivationType {
        &self.activation
    }
    /// Returns whether this layer still satisfies the geometry and buffer
    /// contract of [`Self::process_block_internal`].
    #[inline]
    pub(crate) fn is_sound(&self) -> bool {
        let Some(scratch_min) = CH.checked_mul(WAVENET_MAX_NUM_FRAMES) else {
            return false;
        };
        self.conv1d.is_sound()
            && self.input_mixin.is_sound()
            && self.one_by_one.is_sound()
            && self.scratch_mixin.len() >= scratch_min
            && self.scratch_conv.len() >= scratch_min
    }

    /// Processes a full WaveNet layer, iterating `FastMath` in AVX2.
    ///
    /// Conv1D uses full-precision f32 weights; DenseLayer uses standard quantized paths.
    ///
    /// # Performance Warning (CH=12 Memory Stride Barrier)
    /// For models with `CH=12` (WaveNet Lite), the 12-float channel stride (48 bytes) does not
    /// align with the CPU's 64-byte cache line boundary. This mismatch induces frequent
    /// cache-line splits and stalls the FMA pipelines. Although specialized SIMD kernels have been
    /// written (e.g., SIMD 8+4 store path and 12x12 GEMM), the physical stride remains a bottleneck
    /// preventing the engine from reaching ≤ 38 µs. The ultimate fix is a homogeneous pad-to-16
    /// layout (CH=16 static).
    ///
    /// # Safety
    /// Math dispatch via pointer to inlined intrinsic functions.
    ///
    /// # RT-safety (F-10)
    /// The audio hot-path is 100% panic-free: the previous `assert!(...)` with
    /// `format!` allocations were removed. `num_frames` is clamped defensively
    /// to the scratch capacities, so an oversized frame count is truncated
    /// (fail-closed) instead of aborting the RT thread. Host contract
    /// violations are flagged at the pipeline boundary (`capture.rs`,
    /// `RT_STATUS_HOST_CONTRACT_VIOLATION`); the clamp here is the last line of
    /// defense and never allocates or panics.
    ///
    /// # Architectural Decision — Single-Frame Main Loop (x86-64-v3/AVX2)
    /// `process_single_frame_with_mixin` is the mandatory main-loop kernel on
    /// AVX2/FMA: throughput — not L1 bandwidth — is the Conv1D bottleneck.
    /// `process_dual_frame_with_mixin` (Temporal Tiling) exists for
    /// portability on architectures with wider register files (AVX-512, NEON
    /// — ≥ 16 YMM/ZMM registers) and for dual-vs-single parity tests.
    /// NUNCA usar process_dual_frame_with_mixin como laço principal em
    /// x86-64-v3 (AVX2) — regressão de ~19% por pressão de registradores
    /// (acumuladores YMM dobrados + overhead de blend/shuffle no frontend).
    /// Veja docs/benchmarks.md §"Experiment Report: Temporal Tiling (Dual-Frame) on Conv1D".
    /// Invariante R6 garantido via teste executável `tests/models/wavenet_dual_frame_guard.rs`.
    #[inline]
    pub unsafe fn process_block_internal<M: SimdMath>(&mut self, ctx: WavenetProcessContext<'_>) {
        let is_hf = crate::math::activations::activation_precision()
            == crate::math::activations::ActivationPrecision::Standard;
        // SAFETY: `ctx` satisfies `process_block_with_precision`'s identical contract.
        unsafe { self.process_block_with_precision::<M>(ctx, is_hf) }
    }

    /// Processes a full WaveNet layer with a block-hoisted activation precision flag.
    ///
    /// Array callers read [`activation_precision`](crate::math::activations::activation_precision)
    /// once per block and pass `is_hf`, avoiding repeated TLS reads across layers.
    ///
    /// # Safety
    /// Same contract as [`Self::process_block_internal`].
    #[inline]
    pub unsafe fn process_block_with_precision<M: SimdMath>(
        &mut self,
        ctx: WavenetProcessContext<'_>,
        is_hf: bool,
    ) {
        let WavenetProcessContext {
            condition,
            head_input,
            output,
            layer_buffer,
            buffer_start,
            num_frames,
            seed,
            is_first_layer,
            ..
        } = ctx;

        // SAFETY: `num_frames` is clamped to `WAVENET_MAX_NUM_FRAMES` (F-10) and the
        // `debug_assert!`s below bound `num_frames * CH` within `scratch_mixin`/`scratch_conv`
        // (pre-allocated as `CH * WAVENET_MAX_NUM_FRAMES`), so the `get_unchecked` scratch slices
        // and the `layer_buffer` residual slice (covered by the caller contract on
        // `buffer_start`/`num_frames`) are in bounds; the inner `unsafe fn` calls
        // (`process_block`, dual/single-frame conv, activation and residual kernels) are reached
        // under those same validated preconditions with `M` dispatched by runtime CPUID checks.
        unsafe {
            // F-10: fail-closed clamp — never panic on an oversized `num_frames`,
            // truncate it to the pre-allocated scratch capacity instead. The
            // scratch buffers are constructed as `CH * WAVENET_MAX_NUM_FRAMES`,
            // so `min(WAVENET_MAX_NUM_FRAMES)` is equivalent to
            // `min(scratch.len() / CH)` while staying division-free on the
            // audio hot-path.
            let num_frames = num_frames.min(WAVENET_MAX_NUM_FRAMES);
            debug_assert!(
                num_frames * CH <= self.scratch_mixin.len(),
                "process_block_internal: num_frames*CH ({}) exceeds scratch_mixin capacity ({})",
                num_frames * CH,
                self.scratch_mixin.len(),
            );
            debug_assert!(
                num_frames * CH <= self.scratch_conv.len(),
                "process_block_internal: num_frames*CH ({}) exceeds scratch_conv capacity ({})",
                num_frames * CH,
                self.scratch_conv.len(),
            );

            #[cfg(test)]
            let t_start = if crate::models::wavenet::layer::TELEMETRY_ACTIVE.with(|a| *a.borrow()) {
                Some(std::time::Instant::now())
            } else {
                None
            };

            let mixin_out = self.scratch_mixin.get_unchecked_mut(..num_frames * CH);
            self.input_mixin
                .process_block::<M>(condition, mixin_out, num_frames);

            #[cfg(test)]
            let t_mixin = if let Some(ts) = t_start {
                let now = std::time::Instant::now();
                crate::models::wavenet::layer::ACC_MIXIN
                    .with(|a| *a.borrow_mut() += now.duration_since(ts));
                Some(now)
            } else {
                None
            };

            let conv_slice = self.scratch_conv.get_unchecked_mut(..num_frames * CH);

            // Single-Frame main loop — mandatory on x86-64-v3 (AVX2). Guard:
            // never swap in `process_dual_frame_with_mixin` here; see the
            // architectural-decision doc on `process_block_internal` and
            // docs/benchmarks.md §"Temporal Tiling (Dual-Frame) on Conv1D".
            // Note: chunks_exact_mut(CH) yields no remainder — audio blocks hold
            // an integer number of frames (num_frames * CH samples by design).
            let mut chunks = conv_slice.chunks_exact_mut(CH);
            for (i, frame) in chunks.by_ref().enumerate() {
                let mix_idx = i * CH;
                let mixin_slice = &mixin_out[mix_idx..mix_idx + CH];
                self.conv1d.process_single_frame_with_mixin::<M>(
                    layer_buffer,
                    frame,
                    buffer_start + i,
                    mixin_slice,
                );
            }
            debug_assert!(chunks.into_remainder().is_empty());

            #[cfg(test)]
            let t_conv = if let Some(ts) = t_mixin {
                let now = std::time::Instant::now();
                crate::models::wavenet::layer::ACC_CONV
                    .with(|a| *a.borrow_mut() += now.duration_since(ts));
                Some(now)
            } else {
                None
            };

            if let Some(s) = seed {
                match &self.activation {
                    ActivationType::ReLU => {
                        M::relu_and_accumulate_with_seed(head_input, conv_slice, s)
                    }
                    _ if is_hf => M::tanh_and_accumulate_with_seed(head_input, conv_slice, s),
                    _ => M::tanh_and_accumulate_with_seed_fast(head_input, conv_slice, s),
                }
            } else if is_first_layer {
                match &self.activation {
                    ActivationType::ReLU => M::relu_and_overwrite_block(head_input, conv_slice),
                    _ if is_hf => M::tanh_and_overwrite_block(head_input, conv_slice),
                    _ => M::tanh_and_overwrite_block_fast(head_input, conv_slice),
                }
            } else {
                match &self.activation {
                    ActivationType::ReLU => M::relu_and_accumulate_block(head_input, conv_slice),
                    _ if is_hf => M::tanh_and_accumulate_block(head_input, conv_slice),
                    _ => M::tanh_and_accumulate_block_fast(head_input, conv_slice),
                }
            }

            #[cfg(test)]
            let t_tanh = if let Some(ts) = t_conv {
                let now = std::time::Instant::now();
                crate::models::wavenet::layer::ACC_TANH
                    .with(|a| *a.borrow_mut() += now.duration_since(ts));
                Some(now)
            } else {
                None
            };

            let lb_offset = buffer_start * CH;
            let residual_slice = layer_buffer.get_unchecked(lb_offset..lb_offset + num_frames * CH);

            self.one_by_one.process_residual_batch::<M>(
                conv_slice,
                residual_slice,
                output,
                num_frames,
            );

            #[cfg(test)]
            if let Some(ts) = t_tanh {
                let now = std::time::Instant::now();
                crate::models::wavenet::layer::ACC_ONE_BY_ONE
                    .with(|a| *a.borrow_mut() += now.duration_since(ts));
            }
        }
    }
}
