// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! State-preserving weight updates for dynamic A2 arrays.

use super::WaveNetA2Dyn;
use crate::common::diagnostics::NamErrorCode;
use crate::math::common::AlignedVec;
use crate::math::dsp::gain::crossfade_blend_ramp_mono_simd;
use crate::models::ModelError;
use crate::models::a2::gating::GatingMode;
use crate::models::a2::model::weight_updates::{
    A2WeightCrossfadeScratch, A2WeightUpdateError, LayerShape, layer_weight_count, take,
    validate_stream, write_layer,
};
use crate::models::a2::weights_layout::transpose_head_w;

impl WaveNetA2Dyn {
    /// Replaces loaded dynamic A2 coefficients without allocation or reset.
    ///
    /// Supports dense and grouped convolutions/projections, `head1x1`, all eight
    /// FiLM slots, arbitrary loaded channel counts, bottlenecks,
    /// input/condition widths, kernels, dilations and gating modes.
    /// The stream uses exactly [`Self::set_weights`] order, including head bias
    /// and scale for mono heads. Multichannel heads have no per-array scale in
    /// that stream; their existing output scales are preserved. An embedded
    /// condition DSP is preserved and is not updated.
    ///
    /// The loader validates the coefficient layout off-thread. All stream
    /// checks precede writes. Success preserves streaming history,
    /// buffer addresses, cursors, prewarm state and negotiated block size.
    /// Calls require exclusive access and should occur at block boundaries.
    /// Work is proportional to the loaded weight count; for an opt-in
    /// single-block linear crossfade on the audio output, use
    /// [`Self::update_weights_crossfaded`].
    ///
    /// # Real-time safety
    /// No allocation/deallocation, locks, I/O or logging, including errors.
    /// Prepare the model and caller-owned weight storage off the audio thread.
    ///
    /// # Errors
    /// Returns [`A2WeightUpdateError`] without changing the model for unloaded or
    /// unsupported topologies, incorrect stream length or non-finite weights.
    pub fn update_weights(&mut self, weights: &[f32]) -> Result<(), A2WeightUpdateError> {
        let expected = self.runtime_weight_count()?;
        validate_stream(weights, expected)?;
        let mut pos = 0;
        self.write_runtime_weights(weights, &mut pos);
        Ok(())
    }

    /// Pre-allocates scratch buffers for opt-in single-block crossfaded updates
    /// via [`Self::update_weights_crossfaded`].
    ///
    /// Call off the audio thread after [`Self::set_weights`] and
    /// `set_max_buffer_size`. Supports mono-output (`head_size == 1`) dynamic
    /// models without an embedded `condition_dsp`.
    ///
    /// # Errors
    /// Returns [`ModelError`] if the model is unloaded/unsupported, `max_block`
    /// is zero, or buffer allocation fails.
    pub fn prepare_weight_crossfade_scratch(
        &self,
        max_block: usize,
    ) -> Result<A2WeightCrossfadeScratch, ModelError> {
        if max_block == 0 {
            return Err(ModelError::new(
                NamErrorCode::InvalidModelTopology,
                "A2 weight crossfade max_block must be non-zero",
            ));
        }
        if self.input_channels != 1 || self.head_size != 1 || self.condition_dsp.is_some() {
            return Err(ModelError::new(
                NamErrorCode::InvalidModelTopology,
                "A2 weight crossfade requires a mono (1->1) model without condition_dsp",
            ));
        }
        let expected_weights = self
            .runtime_weight_count()
            .map_err(|e| ModelError::new(NamErrorCode::InvalidModelTopology, format!("{e}")))?;
        let mut layer_history_spans = Vec::with_capacity(self.layer_buffers.len());
        let mut total_history = 0usize;
        for buf in &self.layer_buffers {
            let len = buf.size();
            layer_history_spans.push((total_history, len));
            total_history = total_history.checked_add(len).ok_or_else(|| {
                ModelError::new(
                    NamErrorCode::OutOfMemory,
                    "A2 weight crossfade history size overflow",
                )
            })?;
        }
        Ok(A2WeightCrossfadeScratch {
            alt_output: AlignedVec::new(max_block, 0.0)?,
            layer_history: AlignedVec::new(total_history, 0.0)?,
            layer_history_spans,
            layer_buffer_starts: vec![0usize; self.layer_buffer_starts.len()],
            head_accum: AlignedVec::new(self.head_accum.len(), 0.0)?,
            head_write_pos: 0,
            max_block,
            expected_weights,
            num_layers: self.num_layers,
        })
    }

    /// Replaces weights and processes one mono block with a linear crossfade
    /// from the old coefficients to the new coefficients.
    ///
    /// Runs the previous weights over `input` from the current causal state
    /// `S0`, restores `S0`, installs `weights`, runs the new weights over
    /// `input` (leaving the causal state consistent with the new weights), and
    /// blends both outputs with a midpoint linear ramp across the block.
    /// When `input` is empty, `weights` are installed immediately.
    ///
    /// # Real-time safety
    /// Zero heap allocation, deallocation, locking, I/O or logging.
    ///
    /// # Errors
    /// Returns [`A2WeightUpdateError`] without mutating the model if `weights`,
    /// `scratch`, or the model topology fails validation.
    pub fn update_weights_crossfaded(
        &mut self,
        weights: &[f32],
        input: &[f32],
        output: &mut [f32],
        scratch: &mut A2WeightCrossfadeScratch,
    ) -> Result<(), A2WeightUpdateError> {
        let expected = self.runtime_weight_count()?;
        if self.input_channels != 1 || self.head_size != 1 || self.condition_dsp.is_some() {
            return Err(A2WeightUpdateError::UnsupportedTopology);
        }
        validate_stream(weights, expected)?;
        let n = input.len();
        if output.len() != n
            || n > scratch.max_block
            || scratch.expected_weights != expected
            || scratch.num_layers != self.num_layers
            || scratch.layer_history_spans.len() != self.layer_buffers.len()
            || scratch.layer_buffer_starts.len() != self.layer_buffer_starts.len()
            || scratch.head_accum.len() != self.head_accum.len()
        {
            return Err(A2WeightUpdateError::ScratchMismatch);
        }
        for (buf, &(_, len)) in self.layer_buffers.iter().zip(&scratch.layer_history_spans) {
            if buf.size() != len {
                return Err(A2WeightUpdateError::ScratchMismatch);
            }
        }
        if n == 0 {
            let mut pos = 0;
            self.write_runtime_weights(weights, &mut pos);
            return Ok(());
        }

        // Snapshot causal state before running the old-weight pass.
        for (buf, &(offset, len)) in self.layer_buffers.iter().zip(&scratch.layer_history_spans) {
            scratch.layer_history[offset..offset + len].copy_from_slice(&buf[..len]);
        }
        scratch
            .layer_buffer_starts
            .copy_from_slice(&self.layer_buffer_starts);
        scratch.head_accum.copy_from_slice(&self.head_accum);
        scratch.head_write_pos = self.head_write_pos;

        // Pass 1: evaluate previous weights into `output`.
        self.process(input, output);

        // Restore causal state S0 before installing and running new weights.
        for (buf, &(offset, len)) in self
            .layer_buffers
            .iter_mut()
            .zip(&scratch.layer_history_spans)
        {
            buf.write_slice_at(0, &scratch.layer_history[offset..offset + len]);
        }
        self.layer_buffer_starts
            .copy_from_slice(&scratch.layer_buffer_starts);
        self.head_accum.copy_from_slice(&scratch.head_accum);
        self.head_write_pos = scratch.head_write_pos;

        // Install replacement coefficients and evaluate pass 2 into `alt_output`,
        // leaving the causal state consistent with the new weights.
        let mut pos = 0;
        self.write_runtime_weights(weights, &mut pos);
        self.process(input, &mut scratch.alt_output[..n]);

        // Midpoint linear ramp: t=0 selects `output` (old), t=1 selects `alt_output` (new).
        let t_step = 1.0 / n as f32;
        let t_start = 0.5 * t_step;
        crossfade_blend_ramp_mono_simd(output, &scratch.alt_output[..n], t_start, t_step);
        Ok(())
    }

    // The entire stream and every destination must be preflighted first. The
    // cascade uses this only after validating all arrays, never one at a time.
    pub(in crate::models::a2::model) fn write_runtime_weights(
        &mut self,
        weights: &[f32],
        pos: &mut usize,
    ) {
        self.rechannel_w_f32.copy_from_slice(take(
            weights,
            pos,
            self.input_channels * self.channels,
        ));
        for i in 0..self.num_layers {
            let shape = self.update_layer_shape(i);
            write_layer(&mut self.layers[i], shape, weights, pos);
        }
        if let Some(head) = &mut self.head_conv {
            transpose_head_w(
                take(weights, pos, head.head_w.len()),
                &mut head.head_w,
                self.head_accum_size,
                self.head_kernel_size,
            );
            head.head_b = take(weights, pos, 1)[0];
            head.head_scale = take(weights, pos, 1)[0];
        } else {
            let per_output = self.head_accum_size * self.head_kernel_size;
            for dst in self.head_rechannel_w.chunks_exact_mut(per_output) {
                transpose_head_w(
                    take(weights, pos, per_output),
                    dst,
                    self.head_accum_size,
                    self.head_kernel_size,
                );
            }
            if self.head_bias {
                self.head_rechannel_b
                    .copy_from_slice(take(weights, pos, self.head_size));
            }
        }
    }

    /// Returns the exact serialized count accepted by [`Self::update_weights`].
    ///
    /// Returns the count validated during weight loading. Hosts can use this
    /// off-thread to size replacement streams. This excludes nested condition-DSP
    /// weights, exactly as [`Self::set_weights`] does.
    ///
    /// # Errors
    /// Returns [`A2WeightUpdateError::NotLoaded`] or
    /// [`A2WeightUpdateError::UnsupportedTopology`].
    pub fn runtime_weight_count(&self) -> Result<usize, A2WeightUpdateError> {
        self.runtime_weight_layout
    }

    pub(in crate::models::a2::model) fn prepare_runtime_weight_layout(&mut self) {
        self.runtime_weight_layout = self
            .checked_runtime_weight_count()
            .ok_or(A2WeightUpdateError::UnsupportedTopology);
    }

    fn checked_runtime_weight_count(&self) -> Option<usize> {
        if self.head_size == 0
            || self.head_accum_size == 0
            || (!self.head1x1_active && self.head_accum_size != self.bottleneck)
            || self.layers.is_empty()
            || self.layers.len() != self.num_layers
            || self.kernel_sizes.len() != self.num_layers
            || self.dilations.len() != self.num_layers
            || self.gating_modes.len() != self.num_layers
            || self.input_channels == 0
            || self.channels == 0
            || self.head_kernel_size == 0
        {
            return None;
        }
        let mut total = self.input_channels.checked_mul(self.channels)?;
        if self.rechannel_w_f32.len() != total {
            return None;
        }
        for (i, layer) in self.layers.iter().enumerate() {
            total = total.checked_add(layer_weight_count(layer, self.update_layer_shape(i))?)?;
        }
        let per_output = self.head_accum_size.checked_mul(self.head_kernel_size)?;
        if self.head_size == 1 {
            let head = self.head_conv.as_ref()?;
            if head.num_channels != self.head_accum_size
                || head.kernel_size != self.head_kernel_size
                || head.head_w.len() != per_output
            {
                return None;
            }
            total.checked_add(per_output)?.checked_add(2)
        } else {
            let head_weights = self.head_size.checked_mul(per_output)?;
            if self.head_conv.is_some()
                || self.head_rechannel_w.len() != head_weights
                || self.head_rechannel_b.len() != self.head_size
                || self.head_rechannel_scale.len() != self.head_size
            {
                return None;
            }
            total
                .checked_add(head_weights)?
                .checked_add(if self.head_bias { self.head_size } else { 0 })
        }
    }

    fn update_layer_shape(&self, i: usize) -> LayerShape {
        let mult = if self.gating_modes[i] == GatingMode::None {
            1
        } else {
            2
        };
        LayerShape {
            channels: self.channels,
            bottleneck: self.bottleneck,
            conv_out: self.bottleneck.saturating_mul(mult),
            condition: self.condition_size,
            head_accum_size: self.head_accum_size,
            kernel: self.kernel_sizes[i],
            dilation: self.dilations[i],
            groups_input: self.groups_input,
            mixin_groups: self.mixin_groups,
            l1x1_groups: self.l1x1_groups,
            head1x1_active: self.head1x1_active,
            head1x1_h1_in: self.head1x1_h1_in,
        }
    }
}

#[cfg(test)]
#[path = "update_weights_test.rs"]
mod tests;
