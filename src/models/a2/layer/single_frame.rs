// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Validated single-frame execution and scalar reference oracle for [`A2Layer`].

use super::super::conv1d::A2Conv1d;
use super::super::params::A2_LEAKY_SLOPE;
use super::{A2Layer, A2LayerError};
use crate::math::common::{InstructionSet, SimdMath, effective_instruction_set};
use crate::models::wavenet::common::MAX_KERNEL;

impl A2Layer {
    /// Processes a single frame through this layer, validating every
    /// precondition before touching any buffer or reaching the convolution
    /// kernel.
    ///
    /// This is the fallible variant of [`process_single_frame`](Self::process_single_frame).
    /// It is transactional: on `Err`, `z_buf`, `head_accum` and `layer_in_out`
    /// are left untouched, and the `unsafe` convolution kernel is not called.
    ///
    /// ## Accepted subset (D-05 option A)
    ///
    /// The helper implements the dense A2 fast-path layout only:
    /// `mixin_groups == 1`, `l1x1_groups == 1`, `!head1x1_active`, a dense
    /// mixin width equal to `channels()` and a residual width (`l1x1_b.len()`)
    /// equal to `channels()`. Configurations produced by
    /// [`new_dyn`](Self::new_dyn) with a different residual width
    /// (gating/blending), with `condition_size > 1` (wider mixin) or by an
    /// active head1x1 projection are rejected with
    /// [`A2LayerError::ResidualWidthMismatch`],
    /// [`A2LayerError::MixinWidthMismatch`],
    /// [`A2LayerError::HeadProjectionActive`],
    /// [`A2LayerError::UnsupportedMixinGroups`] or
    /// [`A2LayerError::UnsupportedResidualGroups`]. The dynamic engine has its
    /// own projection path and does not call this helper.
    ///
    /// ## Data flow (matches `_layer_forward_k` in `a2_fast.cpp:514`)
    ///
    /// 1. Dilated conv over `layer_history` → `z_buf[..CH]`.
    /// 2. Mixin: `z_buf[c] += mixin_w[c] * input_cond`.
    /// 3. LeakyReLU(0.01) in-place.
    /// 4. Head accumulator: assign (layer 0) or add (layer > 0) into `head_accum`.
    /// 5. L1x1 residual: `layer_in[c] += l1x1_b[c] + sum_u(l1x1_w[u*CH+c] * z_buf[u])`.
    ///    Skipped on the last layer (output of last layer is dead — only head matters).
    ///
    /// # Parameters
    /// * `layer_history` — per-layer ring buffer (column-major: CH rows × N cols).
    /// * `frame_idx` — absolute column index in `layer_history` for the dilated conv (already ring-masked or linear).
    /// * `input_cond` — scalar input condition for the mixin (original input signal at this frame).
    /// * `head_accum` — head accumulator ring buffer (column-major).
    /// * `head_col` — column index in `head_accum` for this frame's output.
    /// * `z_buf` — scratch buffer for conv output (length ≥ `channels()`).
    /// * `layer_in_out` — mutable reference to this frame's layer_in (will be updated).
    /// * `is_first` — layer 0 writes to head, layers 1-22 accumulate.
    /// * `is_last` — layer 22 skips l1x1 residual.
    ///
    /// # Errors
    /// Returns an [`A2LayerError`] variant naming the violated precondition:
    /// empty channels, unsupported kernel, `frame_idx` below the dilated
    /// lookback, undersized history/scratch/head/residual buffers, inconsistent
    /// conv or residual weights/bias, unsupported grouped layouts, unsupported
    /// projected topologies, or a SIMD backend the host cannot execute.
    /// No buffer is modified on error.
    #[expect(
        clippy::too_many_arguments,
        reason = "A2 neural network layer requiring many shape/stride/buffer parameters for dynamic topology construction"
    )]
    #[inline(always)]
    pub fn try_process_single_frame<M: SimdMath>(
        &self,
        layer_history: &[f32],
        frame_idx: usize,
        input_cond: f32,
        head_accum: &mut [f32],
        head_col: usize,
        z_buf: &mut [f32],
        layer_in_out: &mut [f32],
        is_first: bool,
        is_last: bool,
    ) -> Result<(), A2LayerError> {
        self.validate_frame(
            layer_history,
            frame_idx,
            head_accum,
            head_col,
            z_buf,
            layer_in_out,
            is_last,
        )?;
        let available = effective_instruction_set();
        if !isa_supported_by_host(M::ISA, available) {
            return Err(A2LayerError::UnsupportedInstructionSet {
                requested: M::ISA,
                available,
            });
        }

        let ch = self.channels();
        // SAFETY: `validate_frame` proved `z_buf.len() >= ch`, the history
        // covers `(frame_idx+1) * in_ch` and `frame_idx >= (kernel-1)*dilation`,
        // the standard/grouped weight geometry is sound, and
        // `isa_supported_by_host` proved the selected backend is available;
        // these are exactly `A2Conv1d::process_single_frame`'s preconditions.
        unsafe {
            self.conv
                .process_single_frame::<M>(layer_history, z_buf, frame_idx, None);
        }

        let mixin = &self.mixin_w;
        for c in 0..ch {
            z_buf[c] += mixin[c] * input_cond;
        }

        for z in z_buf.iter_mut().take(ch) {
            if *z < 0.0 {
                *z *= A2_LEAKY_SLOPE;
            }
        }

        let head_off = head_col * ch;
        if is_first {
            head_accum[head_off..head_off + ch].copy_from_slice(&z_buf[..ch]);
        } else {
            for (c, z_val) in z_buf.iter().enumerate().take(ch) {
                head_accum[head_off + c] += *z_val;
            }
        }

        if !is_last {
            let l1x1 = &self.l1x1_w;
            let bias = &self.l1x1_b;
            for c in 0..ch {
                let mut sum = bias[c];
                for u in 0..ch {
                    // Col-major: l1x1_w[u * ch + c] = weight from bottleneck u to output c.
                    sum += l1x1[u * ch + c] * z_buf[u];
                }
                layer_in_out[c] += sum;
            }
        }
        Ok(())
    }

    /// Processes a single frame through this layer.
    ///
    /// This is the infallible legacy wrapper around
    /// [`try_process_single_frame`](Self::try_process_single_frame). For valid
    /// inputs it produces bit-identical results.
    ///
    /// # Invalid input (D-04 option B)
    ///
    /// The preconditions are validated in every build. In debug builds a
    /// violation triggers `debug_assert!` (diagnostics only). In release builds
    /// the call returns without modifying `z_buf`, `head_accum` or
    /// `layer_in_out`, and never reaches the `unsafe` convolution kernel.
    /// Callers that need the rejection reason should use
    /// [`try_process_single_frame`](Self::try_process_single_frame).
    ///
    /// # Parameters
    /// See [`try_process_single_frame`](Self::try_process_single_frame).
    #[expect(
        clippy::too_many_arguments,
        reason = "A2 neural network layer requiring many shape/stride/buffer parameters for dynamic topology construction"
    )]
    #[inline(always)]
    pub fn process_single_frame<M: SimdMath>(
        &self,
        layer_history: &[f32],
        frame_idx: usize,
        input_cond: f32,
        head_accum: &mut [f32],
        head_col: usize,
        z_buf: &mut [f32],
        layer_in_out: &mut [f32],
        is_first: bool,
        is_last: bool,
    ) {
        let result = self.try_process_single_frame::<M>(
            layer_history,
            frame_idx,
            input_cond,
            head_accum,
            head_col,
            z_buf,
            layer_in_out,
            is_first,
            is_last,
        );
        debug_assert!(
            result.is_ok(),
            "A2Layer::process_single_frame rejected invalid input: {:?}",
            result.err()
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "pure precondition check mirroring the frame parameters of process_single_frame"
    )]
    fn validate_frame(
        &self,
        layer_history: &[f32],
        frame_idx: usize,
        head_accum: &[f32],
        head_col: usize,
        z_buf: &[f32],
        layer_in_out: &[f32],
        is_last: bool,
    ) -> Result<(), A2LayerError> {
        if self.head1x1_active {
            return Err(A2LayerError::HeadProjectionActive);
        }
        if self.conv_pre_film.is_some()
            || self.conv_post_film.is_some()
            || self.input_mixin_pre_film.is_some()
            || self.input_mixin_post_film.is_some()
            || self.activation_pre_film.is_some()
            || self.activation_post_film.is_some()
            || self.layer1x1_post_film.is_some()
            || self.head1x1_post_film.is_some()
        {
            return Err(A2LayerError::FilmActive);
        }

        let in_ch = self.conv.in_ch();
        let out_ch = self.conv.out_ch();
        if in_ch == 0 || out_ch == 0 {
            return Err(A2LayerError::EmptyChannels { in_ch, out_ch });
        }

        let kernel = self.conv.kernel_size();
        if kernel == 0 || kernel > MAX_KERNEL {
            return Err(A2LayerError::UnsupportedKernel {
                kernel,
                max: MAX_KERNEL,
            });
        }

        let dilation = self.conv.dilation();
        if dilation > isize::MAX as usize {
            return Err(A2LayerError::SizeOverflow);
        }
        let lookback = kernel
            .checked_sub(1)
            .and_then(|taps| taps.checked_mul(dilation))
            .ok_or(A2LayerError::SizeOverflow)?;
        if frame_idx < lookback {
            return Err(A2LayerError::FrameBeforeReceptiveField {
                frame_idx,
                lookback,
            });
        }

        let history_required = frame_idx
            .checked_add(1)
            .and_then(|frames| frames.checked_mul(in_ch))
            .ok_or(A2LayerError::SizeOverflow)?;
        if layer_history.len() < history_required {
            return Err(A2LayerError::HistoryTooShort {
                len: layer_history.len(),
                required: history_required,
                frame_idx,
            });
        }

        if z_buf.len() < out_ch {
            return Err(A2LayerError::OutputScratchTooSmall {
                len: z_buf.len(),
                out_ch,
            });
        }
        if layer_in_out.len() < out_ch {
            return Err(A2LayerError::ResidualBufferTooSmall {
                len: layer_in_out.len(),
                out_ch,
            });
        }

        let head_required = head_col
            .checked_mul(out_ch)
            .and_then(|offset| offset.checked_add(out_ch))
            .ok_or(A2LayerError::SizeOverflow)?;
        if head_accum.len() < head_required {
            return Err(A2LayerError::HeadAccumTooShort {
                len: head_accum.len(),
                head_col,
                required: head_required,
            });
        }

        if self.mixin_w.len() < out_ch {
            return Err(A2LayerError::MixinWeightsTooShort {
                len: self.mixin_w.len(),
                out_ch,
            });
        }
        if self.mixin_w.len() != out_ch {
            return Err(A2LayerError::MixinWidthMismatch {
                len: self.mixin_w.len(),
                out_ch,
            });
        }
        if self.mixin_groups != 1 {
            return Err(A2LayerError::UnsupportedMixinGroups {
                groups: self.mixin_groups,
            });
        }
        if self.l1x1_groups != 1 {
            return Err(A2LayerError::UnsupportedResidualGroups {
                groups: self.l1x1_groups,
            });
        }
        if self.l1x1_b.len() != out_ch {
            return Err(A2LayerError::ResidualWidthMismatch {
                residual: self.l1x1_b.len(),
                out_ch,
            });
        }

        if !is_last {
            let residual_required = out_ch
                .checked_mul(out_ch)
                .ok_or(A2LayerError::SizeOverflow)?;
            if self.l1x1_w.len() < residual_required {
                return Err(A2LayerError::ResidualWeightsTooShort {
                    len: self.l1x1_w.len(),
                    required: residual_required,
                });
            }
        }

        // Verify convolution weight/bias lengths and soundness per kernel variant.
        match &self.conv {
            A2Conv1d::Standard(conv) => {
                // Only 4-, 8-, and 16-wide SIMD weight interleaving layouts are supported.
                let width = conv.interleave_width;
                if width != 4 && width != 8 && width != 16 {
                    return Err(A2LayerError::UnsupportedInterleaveWidth { width });
                }
                // Guard lookback indexing arithmetic against `isize` pointer-offset overflow.
                if conv.dilation > isize::MAX as usize
                    || conv.dilation.checked_mul(conv.in_ch).is_none()
                {
                    return Err(A2LayerError::SizeOverflow);
                }
                // Output channels are padded up to the next SIMD block multiple (`width`).
                let required = conv
                    .out_ch
                    .div_ceil(width)
                    .checked_mul(width)
                    .and_then(|total| total.checked_mul(conv.in_ch))
                    .and_then(|total| total.checked_mul(conv.kernel))
                    .ok_or(A2LayerError::SizeOverflow)?;
                if conv.weights.len() < required {
                    return Err(A2LayerError::ConvWeightsTooShort {
                        len: conv.weights.len(),
                        required,
                    });
                }
                if conv.do_bias && conv.bias.len() < out_ch {
                    return Err(A2LayerError::ConvBiasTooShort {
                        len: conv.bias.len(),
                        out_ch,
                    });
                }
                if !conv.is_sound() {
                    return Err(A2LayerError::ConvUnsound);
                }
            }
            A2Conv1d::Grouped(conv) => {
                // Grouped conv requires `groups` to divide both input and output channels evenly.
                let groups = conv.groups();
                if groups == 0 || !in_ch.is_multiple_of(groups) || !out_ch.is_multiple_of(groups) {
                    return Err(A2LayerError::InvalidGroupedTopology {
                        groups,
                        in_ch,
                        out_ch,
                    });
                }
                let in_per_group = in_ch / groups;
                let blocks_per_group = (out_ch / groups).div_ceil(4);
                let interleaved = groups
                    .checked_mul(blocks_per_group)
                    .and_then(|blocks| blocks.checked_mul(4))
                    .and_then(|total| total.checked_mul(in_per_group))
                    .and_then(|total| total.checked_mul(kernel))
                    .ok_or(A2LayerError::SizeOverflow)?;
                // Pure depthwise layers (`groups == in_ch == out_ch`) append a tap-major SoA weight block.
                let required = if groups == in_ch && groups == out_ch {
                    kernel
                        .checked_mul(in_ch)
                        .and_then(|soa| interleaved.checked_add(soa))
                        .ok_or(A2LayerError::SizeOverflow)?
                } else {
                    interleaved
                };
                if conv.weights().len() < required {
                    return Err(A2LayerError::GroupedWeightsTooShort {
                        len: conv.weights().len(),
                        required,
                    });
                }
                if conv.do_bias() && conv.bias().len() < out_ch {
                    return Err(A2LayerError::ConvBiasTooShort {
                        len: conv.bias().len(),
                        out_ch,
                    });
                }
                if !conv.is_sound() {
                    return Err(A2LayerError::GroupedUnsound);
                }
            }
        }

        Ok(())
    }
}

/// Decides whether the dispatch layer can prove `requested` is executable on
/// this host. `Avx2` is the compile-time baseline (x86-64-v3 / NEON) and is
/// always available; AVX-512 backends are usable only when the host detection
/// (cached once in `SIMD_MATH`) selected an AVX-512 instruction set.
#[inline]
pub(super) fn isa_supported_by_host(requested: InstructionSet, available: InstructionSet) -> bool {
    match requested {
        InstructionSet::Avx2 => true,
        InstructionSet::Avx512 => {
            matches!(available, InstructionSet::Avx512)
        }
    }
}

// =============================================================================
// Scalar reference (oracle) for parity testing
// =============================================================================

/// Scalar reference for the A2Layer forward pass on a single frame.
///
/// Replicates the exact computation using the scalar conv fallback, then
/// applies mixin, LeakyReLU, head accumulation, and l1x1 residual.
/// Used as oracle in parity tests.
#[expect(
    clippy::too_many_arguments,
    reason = "A2 neural network layer requiring many shape/stride/buffer parameters for dynamic topology construction"
)]
pub fn a2_layer_single_frame_scalar_ref(
    conv_weights: &[f32],
    conv_bias: &[f32],
    conv_do_bias: bool,
    dilation: usize,
    kernel_size: usize,
    layer_history: &[f32],
    frame_idx: usize,
    mixin_w: &[f32],
    input_cond: f32,
    l1x1_w: &[f32],
    l1x1_b: &[f32],
    head_accum: &mut [f32],
    head_col: usize,
    layer_in_out: &mut [f32],
    is_first: bool,
    is_last: bool,
) {
    let ch = mixin_w.len();

    // 1. Dilated conv (scalar fallback).
    let mut z_buf = vec![0.0f32; ch];
    super::super::conv1d_fallback::a2_conv1d_single_frame_fallback(
        conv_weights,
        conv_bias,
        conv_do_bias,
        dilation,
        ch, // in_ch == out_ch for A2 fast-path
        ch,
        kernel_size,
        layer_history,
        frame_idx,
        None,
        &mut z_buf,
    );

    // 2. Mixin.
    for c in 0..ch {
        z_buf[c] += mixin_w[c] * input_cond;
    }

    // 3. LeakyReLU(0.01).
    for z in z_buf.iter_mut().take(ch) {
        if *z < 0.0 {
            *z *= A2_LEAKY_SLOPE;
        }
    }

    // 4. Head accumulator.
    let head_off = head_col * ch;
    if is_first {
        head_accum[head_off..head_off + ch].copy_from_slice(&z_buf[..ch]);
    } else {
        for c in 0..ch {
            head_accum[head_off + c] += z_buf[c];
        }
    }

    // 5. L1x1 residual.
    if !is_last {
        for c in 0..ch {
            let mut sum = l1x1_b[c];
            for u in 0..ch {
                sum += l1x1_w[u * ch + c] * z_buf[u];
            }
            layer_in_out[c] += sum;
        }
    }
}
