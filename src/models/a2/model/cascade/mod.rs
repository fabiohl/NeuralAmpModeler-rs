// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! WaveNet A2 Cascade — Multi-array chain of A2 Dynamic engines.
//!
//! ## Architecture
//!
//! `WaveNetA2Cascade` composes N `WaveNetA2Dyn` instances into a serial
//! pipeline matching the C++ multi-array A2 pattern:
//!
//! 1. Array 0 processes raw mono input → produces residual output
//!    (`layer_in`) and head output (`head_conv`).
//! 2. Arrays 1..N-1 receive the previous array's residual output as
//!    input and previous head_accum as seed for their head accumulator.
//! 3. The final array's head_conv output is the cascade output.
//!
//! When `condition_dsp` is `Some`, the raw audio input is first
//! pre-processed by the nested DSP before reaching the arrays.

use crate::common::diagnostics::NamErrorCode;
use crate::math::common::{AlignedVec, SimdMath};
use crate::models::ModelError;
use crate::models::NamModel;
use crate::models::StaticModel;
use crate::models::a2::model::dynamic::WaveNetA2Dyn;
use crate::models::wavenet::common::WAVENET_MAX_NUM_FRAMES;

mod update_weights;

/// Multi-array A2 cascade — serial chain of `WaveNetA2Dyn` engines.
pub struct WaveNetA2Cascade {
    /// Serial array engines (array 0 → array 1 → … → array N-1).
    pub arrays: Vec<WaveNetA2Dyn>,
    /// Combined receptive field (max per-array RF).
    pub receptive_field_size: usize,
    /// Optional condition DSP sub-model.
    pub condition_dsp: Option<Box<StaticModel>>,
    /// Pre-allocated output buffer for condition_dsp.
    pub condition_dsp_output: AlignedVec<f32>,
    /// Condition vector size.
    pub condition_size: usize,
    /// Whether to prewarm on reset.
    pub prewarm_on_reset: bool,
    /// Intermediate head output buffer: stores array N's post-rechannel head
    /// output to seed array N+1's head_accum. Size: `max_head_size * WAVENET_MAX_NUM_FRAMES`.
    intermediate_head_output: AlignedVec<f32>,
    /// Maximum frames per processing block.
    max_buffer_size: usize,
    /// Largest block size this cascade has been sized for. Distinct from
    /// [`Self::max_buffer_size`] (capped at `WAVENET_MAX_NUM_FRAMES`); keeping
    /// the negotiated maximum makes a later smaller request a true no-op, so
    /// it cannot silently wipe stabilized array/condition state.
    negotiated_max_buffer_size: usize,
    /// Model-level head scale multiplier applied to final output (C++ NAMCore `WaveNet::_head_scale`).
    pub head_scale: f32,
    /// Zeroed-sample stabilization work still pending for the deferred split
    /// pass armed by [`Self::prewarm_reset`](super::super::NamModel::prewarm_reset).
    /// Always `0` for freshly built models; the integral
    /// [`Self::prewarm`](super::super::NamModel::prewarm) /
    /// [`Self::reset`](super::super::NamModel::reset) paths complete it by
    /// construction and never consult or alter it otherwise.
    pub prewarm_pending: usize,
}

impl WaveNetA2Cascade {
    /// Returns the number of heap bytes owned by this A2 cascade.
    ///
    /// Covers every chained array engine, the optional condition-DSP
    /// sub-model and its output buffer, and the intermediate head-output
    /// buffer.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        let arrays: usize = self.arrays.iter().map(|a| a.memory_bytes()).sum();
        let condition = match &self.condition_dsp {
            Some(sub) => sub.memory_bytes() + self.condition_dsp_output.memory_bytes(),
            None => self.condition_dsp_output.memory_bytes(),
        };
        arrays + condition + self.intermediate_head_output.memory_bytes()
    }

    /// Creates a new cascade from individually-built A2 dynamic engines.
    ///
    /// The arrays must be ordered sequentially (array 0 first).
    ///
    /// Fallible: buffer allocation failures propagate to the caller as
    /// `Err` instead of panicking on the loader path.
    pub fn try_new(
        arrays: Vec<WaveNetA2Dyn>,
        condition_dsp: Option<Box<StaticModel>>,
        condition_size: usize,
    ) -> Result<Self, ModelError> {
        if arrays.is_empty() {
            return Err(ModelError::new(
                NamErrorCode::InvalidModelTopology,
                "WaveNetA2Cascade::try_new: arrays must be non-empty",
            ));
        }

        let rf = arrays
            .iter()
            .map(|a| a.receptive_field_size)
            .max()
            .unwrap_or(0);
        let max_hs = arrays.iter().map(|a| a.head_size).max().unwrap_or(1);
        let cond_buf_size = if condition_dsp.is_some() {
            condition_size
                .checked_mul(WAVENET_MAX_NUM_FRAMES)
                .ok_or_else(|| {
                    ModelError::new(
                        NamErrorCode::ModelBuildFailed,
                        "WaveNetA2Cascade::try_new: condition buffer size overflows usize",
                    )
                })?
        } else {
            0
        };

        // H-05/F-10: when the cascade feeds a processed condition, each array's
        // `condition_dsp_output` must be pre-allocated off-RT — the processing
        // path must never allocate (previously `cascade_set_condition` lazily
        // allocated on the RT thread and the hardcoded `use_cond_dsp=true`
        // would then read a length-0 buffer).
        let mut arrays = arrays;
        if condition_dsp.is_some() {
            for arr in arrays.iter_mut() {
                let len = arr
                    .condition_size
                    .max(1)
                    .checked_mul(WAVENET_MAX_NUM_FRAMES)
                    .ok_or_else(|| {
                        ModelError::new(
                            NamErrorCode::ModelBuildFailed,
                            "WaveNetA2Cascade::try_new: subarray condition buffer overflows usize",
                        )
                    })?;
                arr.condition_dsp_output = AlignedVec::new(len, 0.0f32)?;
            }
        }

        Ok(Self {
            arrays,
            receptive_field_size: rf,
            condition_dsp,
            condition_dsp_output: AlignedVec::new(cond_buf_size, 0.0f32)?,
            condition_size,
            prewarm_on_reset: true,
            intermediate_head_output: AlignedVec::new(max_hs * WAVENET_MAX_NUM_FRAMES, 0.0f32)?,
            max_buffer_size: WAVENET_MAX_NUM_FRAMES,
            negotiated_max_buffer_size: WAVENET_MAX_NUM_FRAMES,
            head_scale: 1.0f32,
            prewarm_pending: 0,
        })
    }

    /// Returns the number of channels of the first array.
    pub fn channels(&self) -> usize {
        self.arrays.first().map(|a| a.channels).unwrap_or(0)
    }

    /// Full forward pass through the cascade.
    pub fn process(&mut self, input: &[f32], output: &mut [f32]) {
        // SAFETY: `dispatch_simd!` dispatches on runtime CPUID feature checks to a
        // matching `#[target_feature]` backend; `input`/`output` are the same valid
        // slices passed to this safe wrapper.
        unsafe {
            crate::math::common::dispatch_simd!(self, process_internal, input, output);
        }
    }

    #[inline(always)]
    unsafe fn process_internal<M: SimdMath>(&mut self, input: &[f32], output: &mut [f32]) {
        // Each frame writes `last.head_size` output samples; clamp the frame
        // count so the output is never indexed beyond its actual length.
        let out_per_frame = self.arrays.last().map_or(1, |a| a.head_size.max(1));
        let total = input.len().min(output.len() / out_per_frame);
        if total == 0 {
            return;
        }

        let num_arrays = self.arrays.len();
        if num_arrays == 0 {
            return;
        }

        output[..total * out_per_frame].fill(0.0);

        let cond_size = self.condition_size;

        let mut pos = 0;
        while pos < total {
            let nf = (total - pos).min(WAVENET_MAX_NUM_FRAMES);

            // Pre-process condition_dsp at cascade level.
            if let Some(cond_dsp) = self.condition_dsp.as_mut() {
                cond_dsp.process(
                    &input[pos..pos + nf],
                    &mut self.condition_dsp_output[0..nf * cond_size],
                );
                let dsp_ch = cond_dsp.num_output_channels();
                if dsp_ch > 0 && dsp_ch < cond_size {
                    let buf = &mut self.condition_dsp_output[0..nf * cond_size];
                    if dsp_ch == 1 {
                        for f in (0..nf).rev() {
                            let val = buf[f];
                            for c in 0..cond_size {
                                buf[f * cond_size + c] = val;
                            }
                        }
                    } else {
                        for f in (0..nf).rev() {
                            for c in (0..dsp_ch).rev() {
                                buf[f * cond_size + c] = buf[f * dsp_ch + c];
                            }
                            for c in dsp_ch..cond_size {
                                buf[f * cond_size + c] = buf[f * cond_size + (c % dsp_ch)];
                            }
                        }
                    }
                }
            }

            // Determine the condition slice for all arrays.
            let cond_slice: &[f32] = if self.condition_dsp.is_some() {
                &self.condition_dsp_output[0..nf * cond_size]
            } else {
                &input[pos..pos + nf]
            };

            // Array 0: mono input, no head seed.
            {
                let arr0 = &mut self.arrays[0];
                arr0.cascade_write_mono_input(input, pos, nf);
                arr0.cascade_set_condition(cond_slice, nf, arr0.condition_size);
                arr0.cascade_layer_loop::<M>(
                    nf,
                    input,
                    pos,
                    self.condition_dsp.is_some(),
                    arr0.condition_size,
                    true,
                );

                // Compute head output for next array; residual stays in `arr0.layer_in`.
                if num_arrays > 1 {
                    let hs = arr0.head_size;
                    arr0.cascade_head_finalize(nf, &mut self.intermediate_head_output[0..nf * hs]);
                }
            }

            // Arrays 1..N-1: residual directly from previous array's `layer_in`,
            // head seed from previous array's post-rechannel head output.
            for ai in 1..num_arrays {
                let (left, right) = self.arrays.split_at_mut(ai);
                let prev = &left[ai - 1];
                let prev_ch = prev.channels;
                let prev_hs = prev.head_size;
                let curr = &mut right[0];

                // Seed head_accum from previous array's post-rechannel head output.
                curr.cascade_seed_head_from_output(
                    &self.intermediate_head_output[0..nf * prev_hs],
                    nf,
                    prev_hs,
                );

                // Write residual input directly from the previous array's `layer_in`.
                curr.cascade_write_residual_input(&prev.layer_in[0..nf * prev_ch], nf, prev_ch);
                curr.cascade_set_condition(cond_slice, nf, curr.condition_size);
                curr.cascade_layer_loop::<M>(
                    nf,
                    input,
                    pos,
                    self.condition_dsp.is_some(),
                    curr.condition_size,
                    false,
                );

                // Compute head output for next array (if not last).
                if ai < num_arrays - 1 {
                    let curr_hs = curr.head_size;
                    curr.cascade_head_finalize(
                        nf,
                        &mut self.intermediate_head_output[0..nf * curr_hs],
                    );
                }
            }

            // Finalize head on the last array.
            let last_idx = num_arrays - 1;
            let last = &mut self.arrays[last_idx];
            let out_start = pos * last.head_size;
            let out_end = out_start + nf * last.head_size;
            last.cascade_head_finalize(nf, &mut output[out_start..out_end]);
            if self.head_scale != 1.0f32 {
                for s in &mut output[out_start..out_end] {
                    *s *= self.head_scale;
                }
            }

            pos += nf;
        }
    }

    /// Resets internal state without inflating scratch or subarray ring buffers
    /// beyond `WAVENET_MAX_NUM_FRAMES` (64), propagating the capped block size
    /// to `condition_dsp` if present. A request smaller than the largest size
    /// already negotiated is a no-op, including equality (idempotent sizing so
    /// a repeated host quantum cannot wipe stabilized state). Callers that
    /// need a deliberate reset must call [`Self::reset`].
    pub fn set_max_buffer_size(&mut self, max_buf: usize) -> Result<(), ModelError> {
        if max_buf <= self.negotiated_max_buffer_size {
            return Ok(());
        }
        for arr in &mut self.arrays {
            arr.set_max_buffer_size(max_buf)?;
        }
        if let Some(ref mut cond_dsp) = self.condition_dsp {
            cond_dsp.set_max_buffer_size(max_buf.min(WAVENET_MAX_NUM_FRAMES))?;
            // The capped child may be a no-op at the same negotiated size;
            // growth must still reset its temporal state coherently.
            crate::models::NamModel::clear_state(&mut **cond_dsp);
        }
        self.condition_dsp_output.fill(0.0);
        self.intermediate_head_output.fill(0.0);
        self.negotiated_max_buffer_size = max_buf;
        Ok(())
    }

    /// Resets internal state.
    pub fn reset(&mut self, sample_rate: u32, max_buffer_size: usize) -> Result<(), ModelError> {
        self.set_max_buffer_size(max_buffer_size)?;
        for arr in &mut self.arrays {
            arr.reset(sample_rate, max_buffer_size)?;
        }
        self.clear_state();
        if self.prewarm_on_reset {
            self.prewarm();
        }
        Ok(())
    }

    /// Zero phase of the deferred split stabilization: clears every subarray
    /// state **and** the cascade-level scratch buffers and the nested
    /// condition-DSP state (via [`Self::clear_state`], which is the
    /// allocation-free counterpart of the integral `reset`'s state clearing),
    /// arms the per-subarray split passes (without integral prewarm), and
    /// records the cascade-level zero-feed units. Allocation- and lock-free: a
    /// real-time consumer may call it on its audio thread and amortize
    /// [`WaveNetA2Cascade::prewarm_step`] within per-callback budgets.
    ///
    /// The cascade-level scratch (`condition_dsp_output`, `intermediate_head_output`)
    /// and the nested `condition_dsp` temporal state are **not** zeroed by the
    /// below — that call early-returns as a no-op when the size is unchanged —
    /// so a split reset after a dirty run must clear them explicitly here to
    /// match the integral `reset` path bit-for-bit.
    pub fn prewarm_reset(&mut self) {
        // Order matters (A2-Max class): the subarray zero-feeds must run
        // BEFORE the cascade-level scratch is touched, because the subarray
        // `prewarm_reset()` calls `set_max_buffer_size(max)` on models whose
        // nested condition path is only valid at their build size — the same
        // sizing the old integral cascade prewarm relied on (it fed
        // `max_buffer_size`-sized blocks from a fresh build without
        // re-sizing). Re-sizing the cascade level first (which recreates
        // level scratch at a larger `max_buffer_size`) would leave the
        // subarrays' condition paths undersized for the blocks the armed
        // feeds later process.
        for arr in &mut self.arrays {
            // NOTE: `arr.reset()` would invoke the subarray's own integral
            // `prewarm()` (a full RF feed through the subarray), which is
            // exactly what the split flow must NOT do — the subarray feeds
            // stay armed and drain through `prewarm_step`. `reset()` is also
            // wrong for a second reason: the integral `prewarm()` panics on
            // models whose nested condition path is not yet fully sized (the
            // A2-Max class: `cond_dsp` cascade whose subarrays were built at
            // `max_buf=64` while the parent processes larger blocks; the old
            // integral cascade prewarm only ever fed `max_buffer_size`-sized
            // blocks and never hit this). The split flow therefore reproduces
            // only the *zeroing* half of the integral reset here (`arr` was
            // already sized by the `set_max_buffer_size` above, which takes
            // the in-place zeroing path when the size is unchanged) and arms
            // the subarray feed via `prewarm_reset()` — without calling
            // `self.clear_state()` first, which would double-zero every
            // subarray buffer and nested condition model.
            if arr.set_max_buffer_size(self.max_buffer_size).is_err() {
                arr.clear_state();
            }
            let prev_policy = arr.prewarm_on_reset;
            arr.set_prewarm_on_reset(false);
            arr.prewarm_reset();
            arr.set_prewarm_on_reset(prev_policy);
        }

        // Clear only cascade-level scratch buffers and reset the cascade's own
        // condition_dsp once (subarrays already cleared themselves above).
        self.condition_dsp_output.fill(0.0);
        self.intermediate_head_output.fill(0.0);
        if let Some(ref mut cond_dsp) = self.condition_dsp {
            cond_dsp.prewarm_reset();
        }

        self.prewarm_pending = self.receptive_field_size.max(2048);
    }

    /// Clears every subarray's state (including nested condition-DSP state)
    /// and the cascade scratch buffers to the freshly-built condition, in
    /// place and without allocating.
    ///
    /// Counterpart of the C++ `DSP::Reset → SetMaxBufferSize` chain for the
    /// cascade: it removes all FIR/recurrent memory even when the optional
    /// stabilization pass is disabled.
    pub fn clear_state(&mut self) {
        for arr in &mut self.arrays {
            arr.clear_state();
        }
        self.condition_dsp_output.fill(0.0);
        self.intermediate_head_output.fill(0.0);
        if let Some(ref mut cond_dsp) = self.condition_dsp {
            cond_dsp.clear_state();
        }
    }

    /// Advances the armed stabilization by at most `samples` zeroed samples
    /// (counted across subarrays and level) and returns the work still pending
    /// (0 = converged). The integral order is preserved: subarray feeds
    /// complete first — driven through the chained [`Self::process`] path
    /// (never by direct subarray `process`, which would feed mono zeros into
    /// a multi-channel residual input and index out of bounds) — then the
    /// cascade-level feed continues through the same chained path.
    /// Allocation- and lock-free.
    pub fn prewarm_step(&mut self, samples: usize) -> usize {
        // Subarray zero-feeds run *through the chain*: each chained `process`
        // advances every subarray's feed by `nf` (each subarray's
        // `prewarm_step` is driven by the chained call below, not here —
        // calling `arr.prewarm_step` directly would feed mono zeros into
        // residual inputs of width `input_channels > 1`). Drive the chain in
        // `WAVENET_MAX_NUM_FRAMES`-capped blocks until either the caller's
        // `samples` budget or all pending work (subarrays + level) drains.
        let mut budget = samples;
        loop {
            let sub_pending: usize = self
                .arrays
                .iter()
                .map(|a| a.prewarm_pending_stabilization())
                .max()
                .unwrap_or(0);
            let total = sub_pending + self.prewarm_pending;
            if total == 0 || budget == 0 {
                return total;
            }
            let out_ch = self.arrays.last().map(|a| a.head_size.max(1)).unwrap_or(1);
            // The cascade input is mono (array 0), so `nf` frames need `nf`
            // zeroed input floats; the discard sink needs `nf * out_ch`.
            // `out_ch` is bounded by the A2 constructor's prewarm scratch
            // bound, so one frame always fits and the feed never retires
            // accounting without feeding. Derive the local sink from the
            // shared constant so a bound change cannot desynchronize them.
            const CASCADE_STACK_FLOATS: usize = super::dynamic::PREWARM_STACK_WIDTH;
            let max_frames = (CASCADE_STACK_FLOATS / out_ch).clamp(1, WAVENET_MAX_NUM_FRAMES);
            let nf = budget.min(total).min(max_frames);
            let zeros = [0.0f32; WAVENET_MAX_NUM_FRAMES];
            let mut discard = [0.0f32; CASCADE_STACK_FLOATS];
            self.process(&zeros[..nf], &mut discard[..nf * out_ch]);
            // The chained pass advances each subarray feed by exactly `nf`.
            for arr in &mut self.arrays {
                arr.prewarm_advance(nf);
            }
            self.prewarm_pending = self.prewarm_pending.saturating_sub(nf);
            budget -= nf;
        }
    }

    /// Deferred pass pending? (`true` when nothing is armed/left.)
    pub fn prewarm_complete(&self) -> bool {
        self.prewarm_pending == 0 && self.arrays.iter().all(|a| a.prewarm_complete())
    }

    /// Pre-warms all arrays.
    #[cold]
    pub fn prewarm(&mut self) {
        self.prewarm_reset();
        crate::models::drain_prewarm_until_complete(self);
    }
}

#[cfg(test)]
#[path = "../cascade_test.rs"]
mod tests;
