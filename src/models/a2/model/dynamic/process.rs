// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! WaveNet A2 Dynamic model — processing methods.
//!
//! ## Architecture
//!
//! 1. Input rechannel: `Conv1x1(1 → channels)` (bias, no activation)
//! 2. Per-layer (per-frame):
//!    - Dilated causal conv: `channels → bottleneck` (or `2*bottleneck` if gating/blending)
//!    - FiLM post-conv (optional)
//!    - Input mixin: `+ mixin_w[c] * input_cond`
//!    - FiLM post-mixin (optional)
//!    - Activation (heterogeneous) or Gating/Blending
//!    - FiLM post-activation (optional)
//!    - Head accumulator: direct or via head1x1 projection `bottleneck → channels`
//!    - L1x1 residual: `bottleneck → channels` added to `layer_in` (skip last layer)
//!    - FiLM post-l1x1 (optional)
//! 3. Head conv: `Conv1D(channels → 1, K=16, bias)` × head_scale
//!
//! ## Ring buffer architecture
//!
//! Same MirroredBuffer + pow2 head ring as `WaveNetA2<CH>`. Per-layer history
//! stores `channels`-wide data. The dilated conv reads `channels`-wide history
//! and produces `bottleneck` (or `2*bottleneck`) outputs.
//!
//! ## RT-Safety
//!
//! All scratch buffers and gating/blending configs are pre-allocated at
//! construction time. Zero heap alloc on the hot-path.

use crate::math::common::SimdMath;
use crate::models::NamModel;
use crate::models::a2::gating::GatingMode;
use crate::models::wavenet::common::WAVENET_MAX_NUM_FRAMES;

use crate::models::a2::film::film_block_apply;

use super::process_frame::process_frame_dyn;
#[cfg(target_arch = "x86_64")]
use super::process_frame::{
    activation_row, add_row, head_accumulate_row, head1x1_row, l1x1_row, mixin_accumulate_row,
    mixin_store_row,
};

use crate::arch::simd::{_mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps};

#[cfg(any(test, feature = "testing"))]
use crate::math::common::AlignedVec;
#[cfg(any(test, feature = "testing"))]
use crate::testing::diagnostics::{ConditionDspSnapshot, HeadPerLayerSnapshot};

use super::{WaveNetA2Dyn, Z_BLOCK_MAX_CH};

/// `true` when at least one of the eight FiLM insertion points of `layer` is active.
#[cfg(target_arch = "x86_64")]
fn layer_has_film(layer: &crate::models::a2::layer::A2Layer) -> bool {
    layer.conv_post_film.is_some()
        || layer.input_mixin_pre_film.is_some()
        || layer.input_mixin_post_film.is_some()
        || layer.activation_pre_film.is_some()
        || layer.activation_post_film.is_some()
        || layer.layer1x1_post_film.is_some()
        || layer.head1x1_post_film.is_some()
        || layer.conv_pre_film.is_some()
}

impl WaveNetA2Dyn {
    /// Full forward pass through the dynamic A2 model.
    ///
    /// Uses per-frame processing with the polymorphic `A2Conv1d::process_single_frame`
    /// for maximum flexibility. Each layer applies activation or gating/blending
    /// according to its per-layer config.
    ///
    /// # Block Size Contract
    /// Any input size is processed in full: processing is internally chunked
    /// into sub-blocks of ≤ `WAVENET_MAX_NUM_FRAMES` (64).
    ///
    /// **SIMD Dispatch:** The `dispatch_simd!` macro evaluates the hardware once
    /// and monomorphizes `process_internal` to the detected ISA (AVX2/AVX-512),
    /// eliminating per-frame `is_x86_feature_detected` branches.
    pub fn process(&mut self, input: &[f32], output: &mut [f32]) {
        // SAFETY: `dispatch_simd!` dispatches on runtime CPUID feature checks to a
        // matching `#[target_feature]` backend; `input`/`output` are the same valid
        // slices passed to this safe wrapper.
        unsafe {
            crate::math::common::dispatch_simd!(self, process_internal, input, output);
        }
    }

    /// Monomorphized inner loop — see [`process`](Self::process) for contract.
    #[inline(always)]
    unsafe fn process_internal<M: SimdMath>(&mut self, input: &[f32], output: &mut [f32]) {
        // `head_size` interleaved channels are written per frame; the frame
        // count is bounded by both the input length and the output capacity in
        // frames.
        let in_ch = self.input_channels.max(1);
        let out_ch = self.head_size.max(1);
        let total = (input.len() / in_ch).min(output.len() / out_ch);
        if total == 0 {
            return;
        }

        output[..total * out_ch].fill(0.0);

        if self.layers.is_empty() {
            self.head_write_pos = (self.head_write_pos + total) & self.head_ring_mask;
            return;
        }

        #[cfg(any(test, feature = "testing"))]
        {
            if let Some(ref mut dump) = self.diag.dump {
                dump.total_frames = total;
            }
        }

        let cond_size = self.condition_size;

        let mut pos = 0;
        while pos < total {
            let nf = (total - pos).min(WAVENET_MAX_NUM_FRAMES);

            // Pre-process input through condition_dsp if present.
            // The condition_dsp output replaces the raw input as the parameter
            // for per-layer mixin and FiLM (C++ _process_condition pattern).
            if let Some(cond_dsp) = self.condition_dsp.as_mut() {
                cond_dsp.process(
                    &input[pos * in_ch..(pos + nf) * in_ch],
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
            let use_cond_dsp = self.condition_dsp.is_some();

            #[cfg(any(test, feature = "testing"))]
            {
                if let Some(ref mut dump) = self.diag.dump
                    && use_cond_dsp
                    && dump.total_frames > 0
                    && self.diag.config.capture_condition_dsp
                {
                    let d = &self.condition_dsp_output[..nf * cond_size];
                    let mut snap = AlignedVec::new(d.len(), 0.0f32).expect("diagnostic alloc");
                    snap.copy_from_slice(d);
                    dump.condition_dsp_snapshots.push(ConditionDspSnapshot {
                        channels: cond_size,
                        num_frames: nf,
                        data: snap,
                    });
                }
            }

            self.rechannel_prescale(input, pos, nf);
            let head_wp = self.advance_head_ring(nf);

            #[cfg(target_arch = "aarch64")]
            {
                let cond_ch = cond_size.max(1);
                let cond_buf: &[f32] = if use_cond_dsp {
                    &self.condition_dsp_output[..nf * cond_size]
                } else {
                    &input[pos * cond_ch..(pos + nf) * cond_ch]
                };
                // SAFETY: NEON is baseline on aarch64 and `pack_condition_tiles_neon` validates
                // slice lengths before reading or writing.
                self.cond_packed_frames = unsafe {
                    super::post_conv_neon::pack_condition_tiles_neon(
                        cond_buf,
                        &mut self.cond_packed_scratch,
                        nf,
                        cond_size,
                    )
                };
            }

            for li in 0..self.num_layers {
                self.layer_forward_dispatch::<M>(
                    li,
                    nf,
                    input,
                    pos,
                    head_wp,
                    use_cond_dsp,
                    cond_size,
                    true,
                    true,
                );

                #[cfg(any(test, feature = "testing"))]
                {
                    if let Some(ref mut dump) = self.diag.dump
                        && dump.total_frames > 0
                        && self.diag.config.capture_head_per_layer
                    {
                        let accum_size = self.head_accum_size;
                        let region_len = nf * accum_size;
                        let start = head_wp * accum_size;
                        let mut data =
                            AlignedVec::new(region_len, 0.0f32).expect("diagnostic alloc");
                        let end = start + region_len;
                        if end <= self.head_accum.len() {
                            data.copy_from_slice(&self.head_accum[start..end]);
                        } else {
                            let head_cap = self.head_ring_mask + 1;
                            let first_part = head_cap * accum_size - start;
                            data[..first_part].copy_from_slice(&self.head_accum[start..]);
                            data[first_part..]
                                .copy_from_slice(&self.head_accum[..region_len - first_part]);
                        }
                        dump.head_per_layer_snapshots.push(HeadPerLayerSnapshot {
                            layer: li,
                            accum_size,
                            num_frames: nf,
                            head_wp,
                            data,
                        });
                    }
                }
            }

            self.head_finalize(head_wp, nf, &mut output[pos * out_ch..(pos + nf) * out_ch]);
            pos += nf;
        }

        #[cfg(any(test, feature = "testing"))]
        {
            if let Some(ref mut dump) = self.diag.dump
                && dump.total_frames > 0
                && self.diag.config.capture_final_output
            {
                let mut out = AlignedVec::new(total, 0.0f32).expect("diagnostic alloc");
                out.copy_from_slice(&output[..total]);
                dump.final_output = Some(out);
            }
        }
    }

    /// Phase 0: rechannel pre-scaling — `input × rechannel_w_f32 → layer_in`.
    /// For mono input (input_channels == 1): `layer_in[c] = rechannel_w_f32[c] * x`.
    /// For multi-channel input (input_channels > 1): matrix multiply per frame.
    #[inline(always)]
    pub(crate) fn rechannel_prescale(&mut self, input: &[f32], pos: usize, nf: usize) {
        let channels = self.channels;
        let in_ch = self.input_channels;
        if in_ch == 1 {
            if channels >= 8 {
                let channels_aligned = channels & !7;
                for (f, &x) in input[pos..pos + nf].iter().enumerate() {
                    let base = f * channels;
                    // SAFETY: `channels_aligned = channels & !7` is a multiple of 8, so
                    // at each `while c < channels_aligned` iteration `c + 8 <= channels_aligned`;
                    // the 8-lane `loadu`/`storeu` at offsets `c` and `base + c` stay within
                    // `rechannel_w_f32` (len `channels`) and `layer_in` (`base = f*channels`,
                    // capacity ≥ `nf*channels`); `loadu`/`storeu` need no alignment.
                    unsafe {
                        let x_vec = _mm256_set1_ps(x);
                        let mut c = 0;
                        while c < channels_aligned {
                            let rw = _mm256_loadu_ps(self.rechannel_w_f32.as_ptr().add(c));
                            _mm256_storeu_ps(
                                self.layer_in.as_mut_ptr().add(base + c),
                                _mm256_mul_ps(rw, x_vec),
                            );
                            c += 8;
                        }
                        for c in channels_aligned..channels {
                            self.layer_in[base + c] = self.rechannel_w_f32[c] * x;
                        }
                    }
                }
            } else {
                for (f, &x) in input[pos..pos + nf].iter().enumerate() {
                    let base = f * channels;
                    for c in 0..channels {
                        self.layer_in[base + c] = self.rechannel_w_f32[c] * x;
                    }
                }
            }
        } else {
            for f in 0..nf {
                let base = f * channels;
                let in_base = (pos + f) * in_ch;
                for c in 0..channels {
                    let mut sum = 0.0f32;
                    for ic in 0..in_ch {
                        sum += input[in_base + ic] * self.rechannel_w_f32[c * in_ch + ic];
                    }
                    self.layer_in[base + c] = sum;
                }
            }
        }
    }

    /// Advances the head accumulator ring buffer.
    ///
    /// When the write cursor plus `nf` would overflow the ring capacity,
    /// the tail `K-1` samples are memmove'd to the start and the write
    /// position wraps around. Returns the (possibly wrapped) write position
    /// for use by the layer loop.
    #[inline(always)]
    pub(crate) fn advance_head_ring(&mut self, nf: usize) -> usize {
        let head_keep = self.head_kernel_size.saturating_sub(1);
        let head_cap = self.head_ring_mask + 1;
        if self.head_write_pos + nf > head_cap {
            let keep_start = self.head_write_pos - head_keep;
            let keep_bytes = head_keep * self.head_accum_size;
            let src = keep_start * self.head_accum_size;
            self.head_accum.copy_within(src..src + keep_bytes, 0);
            self.head_write_pos = head_keep;
        }
        self.head_write_pos
    }

    /// Per-layer forward dispatch for a single layer index.
    ///
    /// # Safety
    ///
    /// Caller must ensure `li < self.num_layers` and that `nf` frames of valid
    /// data are available at `input[pos..pos+nf]`. Internal conv/film/head
    /// accesses assume caller-verified buffer capacities.
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "A2 dynamic model process function requiring many buffer/stride parameters for real-time audio inference"
    )]
    pub(crate) fn layer_forward_dispatch<M: SimdMath>(
        &mut self,
        li: usize,
        nf: usize,
        input: &[f32],
        pos: usize,
        head_wp: usize,
        use_cond_dsp: bool,
        cond_size: usize,
        is_first_array: bool,
        skip_last_residual: bool,
    ) {
        let channels = self.channels;
        let bottleneck = self.bottleneck;
        let is_first = is_first_array && li == 0;
        let is_last = skip_last_residual && li == self.num_layers - 1;
        let ring_size = self.layer_ring_sizes[li];
        let lookback = self.layer_lookbacks[li];
        let max_lookback_cols = lookback / channels;
        let bs = self.layer_buffer_starts[li];
        let use_gating = self.gating_modes[li] == GatingMode::Gated;
        let use_blending = self.gating_modes[li] == GatingMode::Blended;
        let z_out_ch = if use_gating || use_blending {
            bottleneck * 2
        } else {
            bottleneck
        };

        // Copy layer_in → history buffer.
        {
            let buf = self.layer_buffers[li].window_mut(bs, nf * channels);
            buf.copy_from_slice(&self.layer_in[..nf * channels]);
            // Apply conv_pre_film on new frames.
            // With condition_dsp, the condition signal is multi-channel (cond_size > 1).
            // Without condition_dsp, the conditioning signal is the parent input (stride `cond_size`,
            // which equals `parent_in_channels`, NOT the previous cascade array's `input_channels`).
            let cond_ch = cond_size.max(1);
            let cond_buf: &[f32] = if use_cond_dsp {
                &self.condition_dsp_output[..nf * cond_size]
            } else {
                &input[pos * cond_ch..(pos + nf) * cond_ch]
            };
            if let Some(ref mut film) = self.layers[li].conv_pre_film {
                #[cfg(target_arch = "aarch64")]
                {
                    // SAFETY: NEON is baseline on aarch64; `process_block_neon` checks all
                    // slice lengths fail-closed before raw pointer access.
                    unsafe {
                        film.process_block_neon(buf, cond_buf, nf, channels);
                    }
                }
                #[cfg(target_arch = "x86_64")]
                {
                    // SAFETY: AVX2+FMA is the x86-64-v3 build contract; `process_block_avx2`
                    // checks all slice lengths fail-closed before raw pointer access.
                    unsafe {
                        film.process_block_avx2(buf, cond_buf, nf, channels);
                    }
                }
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                for f in 0..nf {
                    let cond_slice = &cond_buf[f * cond_size..(f + 1) * cond_size];
                    // SAFETY: `cond_slice` has length exactly `cond_size`, matching this
                    // FiLM layer's `cond_size`, and `&mut buf[f * channels..(f + 1) * channels]`
                    // is an in-bounds sub-slice of length `channels`; both satisfy `film.process`'s
                    // documented preconditions.
                    unsafe {
                        film.process(&mut buf[f * channels..(f + 1) * channels], cond_slice);
                    }
                }
            }
        }

        // Advance buffer start with wrap.
        if bs + nf * channels + WAVENET_MAX_NUM_FRAMES * channels > ring_size * 2 {
            self.layer_buffer_starts[li] = bs + nf * channels - ring_size;
        } else {
            self.layer_buffer_starts[li] = bs + nf * channels;
        }

        debug_assert!(bs >= lookback);
        debug_assert!(bs + nf * channels <= ring_size * 2);

        let can_use_conv_ch = !use_gating
            && !use_blending
            && channels == bottleneck
            && cond_size == 1
            && !self.layers[li].head1x1_active
            && self.head_accum_size == channels
            && self.layers[li].mixin_groups <= 1
            && self.layers[li].l1x1_groups <= 1
            && matches!(
                self.activations[li],
                crate::models::a2::activations::ActivationType::LeakyReLU { negative_slope }
                    if negative_slope == crate::models::a2::params::A2_LEAKY_SLOPE
            )
            && self.layers[li].conv_ch.is_some();

        // Batch the convolution across the block for every conditioned layer.
        // The tiled kernel reuses each weight across frames, which beats the
        // per-frame loop on both x86-64-v3 (AVX2/FMA) and aarch64 (NEON) for
        // ungated layers with multiple conditioning inputs. On NEON, also tile
        // any remaining non-`conv_ch` layer down to `kernel >= 2`. On x86-64, grouped
        // convolutions are tiled the same way (`kernel >= 2`) through the AVX2 block kernel.
        let tile_conditioned = cond_size > 1;
        let tile_neon = cfg!(target_arch = "aarch64") && !can_use_conv_ch;
        let tile_grouped_x86 = cfg!(target_arch = "x86_64")
            && !can_use_conv_ch
            && matches!(
                self.layers[li].conv,
                crate::models::a2::conv1d::A2Conv1d::Grouped(_)
            );
        let min_tiled_kernel = if tile_neon || tile_grouped_x86 { 2 } else { 6 };
        let conv_supports_block = match self.layers[li].conv {
            crate::models::a2::conv1d::A2Conv1d::Standard(ref conv_std) => {
                conv_std.interleave_width == 4
                    && conv_std.do_bias
                    && conv_std.kernel >= min_tiled_kernel
                    && max_lookback_cols >= (conv_std.kernel - 1) * conv_std.dilation
            }
            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
            crate::models::a2::conv1d::A2Conv1d::Grouped(ref conv_grp) => {
                conv_grp.kernel >= min_tiled_kernel
                    && max_lookback_cols >= (conv_grp.kernel - 1) * conv_grp.dilation
                    && conv_grp.in_ch == channels
                    && conv_grp.out_ch == z_out_ch
            }
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            crate::models::a2::conv1d::A2Conv1d::Grouped(_) => false,
        };
        #[cfg(target_arch = "x86_64")]
        if self.layers[li].conv_ch.is_none()
            && layer_has_film(&self.layers[li])
            && z_out_ch <= Z_BLOCK_MAX_CH
            && cond_size == self.condition_size
            && self.staged_block_fits(li, nf, z_out_ch)
        {
            let cond_input: &[f32] = if use_cond_dsp {
                &[]
            } else {
                let cond_ch = cond_size.max(1);
                &input[pos * cond_ch..(pos + nf) * cond_ch]
            };
            let flags = (is_first as u8)
                | ((is_last as u8) << 1)
                | ((use_gating as u8) << 2)
                | ((use_blending as u8) << 3)
                | ((use_cond_dsp as u8) << 4)
                | ((conv_supports_block as u8) << 5);
            // SAFETY: `staged_block_fits` verified every block scratch length, the FiLM
            // channel widths, and `z_out_ch <= Z_BLOCK_MAX_CH`; the AVX2+FMA x86-64-v3
            // build contract covers the block kernels.
            unsafe {
                self.layer_forward_dyn_staged::<M>(li, nf, bs, head_wp, cond_input, flags);
            }
            return;
        }

        if (use_gating || use_blending || tile_conditioned || tile_neon || tile_grouped_x86)
            && z_out_ch <= Z_BLOCK_MAX_CH
            && conv_supports_block
        {
            let cond_input: &[f32] = if use_cond_dsp {
                &[]
            } else {
                let cond_ch = cond_size.max(1);
                &input[pos * cond_ch..(pos + nf) * cond_ch]
            };
            let flags = (is_first as u8)
                | ((is_last as u8) << 1)
                | ((use_gating as u8) << 2)
                | ((use_blending as u8) << 3)
                | ((use_cond_dsp as u8) << 4);
            // SAFETY: `self.layers[li].conv` satisfies `interleave_width == 4`, `do_bias`,
            // `kernel >= 6`, `max_lookback_cols >= (kernel - 1) * dilation`, and
            // `z_out_ch <= Z_BLOCK_MAX_CH`. The caller supplies one bounded chunk.
            unsafe {
                self.layer_forward_dyn_block_conv::<M>(li, nf, bs, head_wp, cond_input, flags);
            }
            return;
        }

        {
            let history = &self.layer_buffers[li][bs - lookback..bs + nf * channels];
            let layer = &mut self.layers[li];

            let cond_ch = cond_size.max(1);
            let cond_buf: &[f32] = if use_cond_dsp {
                &self.condition_dsp_output[..nf * cond_size]
            } else {
                &input[pos * cond_ch..(pos + nf) * cond_ch]
            };

            if !use_gating
                && !use_blending
                && channels == bottleneck
                && cond_size == 1
                && !layer.head1x1_active
                && self.head_accum_size == channels
                && layer.mixin_groups <= 1
                && layer.l1x1_groups <= 1
                && matches!(
                    self.activations[li],
                    crate::models::a2::activations::ActivationType::LeakyReLU { negative_slope }
                        if negative_slope == crate::models::a2::params::A2_LEAKY_SLOPE
                )
                && let Some(conv_ch) = layer.conv_ch.as_ref()
            {
                let mixin_w = &layer.mixin_w;
                let l1x1_w = &layer.l1x1_w;
                let l1x1_b = &layer.l1x1_b;
                let mut film_block = crate::models::a2::film::FilmBlock {
                    conv_pre_film: layer.conv_pre_film.as_mut(),
                    conv_post_film: layer.conv_post_film.as_mut(),
                    input_mixin_pre_film: layer.input_mixin_pre_film.as_mut(),
                    input_mixin_post_film: layer.input_mixin_post_film.as_mut(),
                    activation_pre_film: layer.activation_pre_film.as_mut(),
                    activation_post_film: layer.activation_post_film.as_mut(),
                    layer1x1_post_film: layer.layer1x1_post_film.as_mut(),
                    head1x1_post_film: layer.head1x1_post_film.as_mut(),
                };
                let input_cond = &cond_buf[..nf];
                match conv_ch {
                    crate::models::a2::layer::A2ConvCh::Ch3(ch3_conv) => {
                        // SAFETY: `layer_forward_ch3_block` requires `nf <= MAX_KERNEL_FRAMES`,
                        // `history` covering `bs - lookback .. bs + nf * 3` (asserted above),
                        // `input_cond.len() >= nf`, and `head_accum`/`layer_in` sized for CH=3
                        // (`head_accum_size == channels == 3`, `advance_head_ring` keeps `head_wp + nf`
                        // in bounds).
                        unsafe {
                            crate::models::a2::conv1d_ch3::layer_forward_ch3_block(
                                ch3_conv,
                                mixin_w,
                                l1x1_w,
                                l1x1_b,
                                &mut film_block,
                                false,
                                history,
                                max_lookback_cols,
                                nf,
                                input_cond,
                                &mut self.head_accum,
                                head_wp,
                                &mut self.layer_in,
                                is_first,
                                is_last,
                            );
                        }
                    }
                    crate::models::a2::layer::A2ConvCh::Ch8(ch8_conv) => {
                        // SAFETY: `layer_forward_ch8_block*` require `nf <= MAX_KERNEL_FRAMES`,
                        // `history` covering `bs - lookback .. bs + nf * 8` (asserted above),
                        // `input_cond.len() >= nf`, and `head_accum`/`layer_in` sized for CH=8
                        // (`head_accum_size == channels == 8`, `advance_head_ring` keeps `head_wp + nf`
                        // in bounds).
                        unsafe {
                            match M::ISA {
                                crate::math::common::InstructionSet::Avx512 => {
                                    crate::models::a2::conv1d_ch8::layer_forward_ch8_block_simdmath::<
                                        M,
                                    >(
                                        ch8_conv,
                                        mixin_w,
                                        l1x1_w,
                                        l1x1_b,
                                        &mut film_block,
                                        false,
                                        history,
                                        max_lookback_cols,
                                        nf,
                                        input_cond,
                                        &mut self.head_accum,
                                        head_wp,
                                        &mut self.layer_in,
                                        is_first,
                                        is_last,
                                    );
                                }
                                _ => {
                                    crate::models::a2::conv1d_ch8::layer_forward_ch8_block(
                                        ch8_conv,
                                        mixin_w,
                                        l1x1_w,
                                        l1x1_b,
                                        &mut film_block,
                                        false,
                                        history,
                                        max_lookback_cols,
                                        nf,
                                        input_cond,
                                        &mut self.head_accum,
                                        head_wp,
                                        &mut self.layer_in,
                                        is_first,
                                        is_last,
                                    );
                                }
                            }
                        }
                    }
                }
                return;
            }

            let z_scratch = &mut self.z_scratch;
            let mixin_scratch = &mut self.mixin_scratch;
            let l1x1_scratch = &mut self.l1x1_scratch;
            let head_accum = &mut self.head_accum;
            let layer_in = &mut self.layer_in;
            let head1x1_scratch = &mut self.head1x1_scratch;
            let cond_scratch = &mut self.cond_scratch;
            let gating_config = self.gating_configs[li].as_ref();
            let mut blending_config = self.blending_configs[li].as_mut();
            let activation = &self.activations[li];

            // Read `activation_precision()` once per block to avoid per-frame TLS reads,
            // mirroring the hoisting pattern in LSTM `layer_kernels.rs:43-55`.
            let is_hf = crate::math::activations::activation_precision()
                == crate::math::activations::ActivationPrecision::Standard;

            for f in 0..nf {
                let bc = blending_config.as_deref_mut();
                // SAFETY: `process_frame_dyn` is an `unsafe fn`; the caller has verified
                // its documented preconditions: `li < self.num_layers`, `nf` frames of
                // valid data, all scratch/ring buffers sized for the model's topology,
                // and `M` matches the CPU ISA (top-level `dispatch_simd!`).
                unsafe {
                    process_frame_dyn::<M, true>(
                        layer,
                        history,
                        f,
                        max_lookback_cols,
                        head_wp,
                        z_out_ch,
                        use_gating,
                        use_blending,
                        is_first,
                        is_last,
                        self.channels,
                        self.head_accum_size,
                        self.bottleneck,
                        z_scratch,
                        mixin_scratch,
                        l1x1_scratch,
                        head_accum,
                        layer_in,
                        head1x1_scratch,
                        cond_scratch,
                        gating_config,
                        bc,
                        activation,
                        cond_buf,
                        cond_size,
                        is_hf,
                        false,
                    );
                }
            }
        }
    }

    /// Out-of-line block-tiled conv1d + post-conv forward pass for non-`conv_ch` layers
    /// with `kernel >= 6` and `z_out_ch <= Z_BLOCK_MAX_CH`.
    #[inline(never)]
    unsafe fn layer_forward_dyn_block_conv<M: SimdMath>(
        &mut self,
        li: usize,
        nf: usize,
        bs: usize,
        head_wp: usize,
        cond_input: &[f32],
        flags: u8,
    ) {
        let is_first = (flags & 1) != 0;
        let is_last = (flags & 2) != 0;
        let use_gating = (flags & 4) != 0;
        let use_blending = (flags & 8) != 0;
        let use_cond_dsp = (flags & 16) != 0;
        let channels = self.channels;
        let bottleneck = self.bottleneck;
        let cond_size = self.condition_size;
        let z_out_ch = if use_gating || use_blending {
            bottleneck * 2
        } else {
            bottleneck
        };
        if z_out_ch == 0 {
            return;
        }
        let layer = &mut self.layers[li];
        let cond_buf: &[f32] = if use_cond_dsp {
            &self.condition_dsp_output[..nf * cond_size]
        } else {
            cond_input
        };
        let lookback = self.layer_lookbacks[li];
        let max_lookback_cols = lookback / channels;
        let history = &self.layer_buffers[li][bs - lookback..bs + nf * channels];
        let z_block = &mut self.z_block_scratch;
        match layer.conv {
            crate::models::a2::conv1d::A2Conv1d::Standard(ref conv_std) => {
                // SAFETY: The dispatcher checks convolution layout, bias, history and
                // output width. The scratch buffer covers every frame in this chunk.
                unsafe {
                    conv_std.process_block_no_mixin_4wide(history, z_block, max_lookback_cols, nf);
                }
            }
            #[cfg(target_arch = "aarch64")]
            crate::models::a2::conv1d::A2Conv1d::Grouped(ref conv_grp) => {
                // SAFETY: NEON is baseline on aarch64 and `process_block_no_mixin_neon`
                // validates all slice lengths and lookback geometry fail-closed.
                unsafe {
                    conv_grp.process_block_no_mixin_neon(history, z_block, max_lookback_cols, nf);
                }
            }
            #[cfg(target_arch = "x86_64")]
            crate::models::a2::conv1d::A2Conv1d::Grouped(ref conv_grp) => {
                // SAFETY: AVX2+FMA is the x86-64-v3 build contract and
                // `process_block_no_mixin_avx2` validates all slice lengths and lookback
                // geometry fail-closed.
                unsafe {
                    conv_grp.process_block_no_mixin_avx2(history, z_block, max_lookback_cols, nf);
                }
            }
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            crate::models::a2::conv1d::A2Conv1d::Grouped(_) => return,
        }

        let is_hf = crate::math::activations::activation_precision()
            == crate::math::activations::ActivationPrecision::Standard;

        #[cfg(target_arch = "aarch64")]
        {
            let fast_block_post = layer.input_mixin_pre_film.is_none()
                && layer.input_mixin_post_film.is_none()
                && layer.layer1x1_post_film.is_none()
                && layer.head1x1_post_film.is_none()
                && !layer.head1x1_active
                && self.head_accum_size == bottleneck
                && layer.mixin_groups <= 1
                && layer.l1x1_groups <= 1
                && (!use_gating || self.gating_configs[li].is_some())
                && (!use_blending || self.blending_configs[li].is_some());
            if fast_block_post {
                let activation = &self.activations[li];
                let gating_config = self.gating_configs[li].as_ref();
                let blending_config = self.blending_configs[li].as_mut();
                // SAFETY: `z_block`, `head_accum`, `layer_in`, and `cond_buf` are valid chunk
                // buffers, `layer_post_conv_block_neon` validates lengths before raw pointer
                // access, and `M` matches the dispatched CPU ISA.
                unsafe {
                    super::post_conv_neon::layer_post_conv_block_neon::<M>(
                        layer,
                        z_block,
                        &mut self.head_accum,
                        &mut self.layer_in,
                        cond_buf,
                        &self.cond_packed_scratch,
                        self.cond_packed_frames,
                        activation,
                        use_gating,
                        use_blending,
                        gating_config,
                        blending_config,
                        nf,
                        channels,
                        bottleneck,
                        head_wp,
                        cond_size,
                        is_first,
                        is_last,
                        is_hf,
                    );
                }
                return;
            }
        }

        // Batch the `conv_post_film` slot (first FiLM stage, applied to the raw
        // conv output) over the whole block: `film_block_apply` is bit-exact with
        // the per-frame `film.process` loop but shares weight loads across frames.
        // The per-frame tail then skips this slot.
        let batched_conv_post = z_block.len() >= nf * z_out_ch
            && cond_buf.len() >= nf * cond_size
            && layer.conv_post_film.is_some();
        if batched_conv_post && let Some(ref mut film) = layer.conv_post_film {
            // SAFETY: AVX2+FMA / NEON build contract; `film_block_apply` validates
            // slice lengths fail-closed.
            unsafe {
                film_block_apply(film, &mut z_block[..nf * z_out_ch], cond_buf, nf, z_out_ch);
            }
        }

        let mixin_scratch = &mut self.mixin_scratch;
        let l1x1_scratch = &mut self.l1x1_scratch;
        let head_accum = &mut self.head_accum;
        let layer_in = &mut self.layer_in;
        let head1x1_scratch = &mut self.head1x1_scratch;
        let cond_scratch = &mut self.cond_scratch;
        let gating_config = self.gating_configs[li].as_ref();
        let mut blending_config = self.blending_configs[li].as_mut();
        let activation = &self.activations[li];

        for (f, z_frame) in z_block.chunks_exact_mut(z_out_ch).take(nf).enumerate() {
            let bc = blending_config.as_deref_mut();
            // SAFETY: `z_frame` holds the precomputed conv output for frame `f`; remaining
            // preconditions match `process_frame_dyn::<M, false>`.
            unsafe {
                process_frame_dyn::<M, false>(
                    layer,
                    &[],
                    f,
                    0,
                    head_wp,
                    z_out_ch,
                    use_gating,
                    use_blending,
                    is_first,
                    is_last,
                    channels,
                    self.head_accum_size,
                    bottleneck,
                    z_frame,
                    mixin_scratch,
                    l1x1_scratch,
                    head_accum,
                    layer_in,
                    head1x1_scratch,
                    cond_scratch,
                    gating_config,
                    bc,
                    activation,
                    cond_buf,
                    cond_size,
                    is_hf,
                    batched_conv_post,
                );
            }
        }
    }

    /// Returns `true` when the stage-major FiLM driver can run on layer `li` for `nf`
    /// frames: every active FiLM slot covers its stage width and every block scratch
    /// buffer holds `nf` rows. Fail-closed: `false` keeps the per-frame driver.
    #[cfg(target_arch = "x86_64")]
    fn staged_block_fits(&self, li: usize, nf: usize, z_out_ch: usize) -> bool {
        let layer = &self.layers[li];
        let bn = self.bottleneck;
        let ch = self.channels;
        let has = self.head_accum_size;
        let cond_size = self.condition_size;
        let film_ok = |film: &Option<crate::models::a2::film::FiLMLayer>, need: usize| {
            film.as_ref().is_none_or(|f| f.channels >= need)
        };
        let films_ok = film_ok(&layer.conv_post_film, z_out_ch)
            && film_ok(&layer.input_mixin_pre_film, cond_size)
            && film_ok(&layer.input_mixin_post_film, z_out_ch)
            && film_ok(&layer.activation_pre_film, z_out_ch)
            && film_ok(&layer.activation_post_film, bn)
            && film_ok(&layer.head1x1_post_film, has)
            && film_ok(&layer.layer1x1_post_film, ch);
        films_ok
            && self.z_block_scratch.len() >= nf * z_out_ch
            && self.cond_blk_scratch.len() >= nf * cond_size
            && self.mixin_blk_scratch.len() >= nf * z_out_ch
            && self.act_blk_scratch.len() >= nf * bn
            && self.head1x1_blk_scratch.len() >= nf * has
            && self.l1x1_blk_scratch.len() >= nf * ch
    }

    /// Stage-major block forward for a FiLM-bearing layer (x86-64 path).
    ///
    /// Each stage runs over all `nf` frames before the next stage starts, so every FiLM
    /// slot is applied once per block through [`film_block_apply`] instead of once per
    /// frame. Non-FiLM arithmetic goes through the same helpers as the per-frame driver
    /// (`process_frame.rs`); only the loop order differs, and the layer's frames are
    /// independent inside one layer (the history comes from the pre-block buffer).
    ///
    /// Callers must have checked [`Self::staged_block_fits`].
    ///
    /// # Safety
    /// AVX2+FMA must be available (x86-64-v3 build contract) and `M` must match the CPU ISA.
    #[cfg(target_arch = "x86_64")]
    #[inline(never)]
    unsafe fn layer_forward_dyn_staged<M: SimdMath>(
        &mut self,
        li: usize,
        nf: usize,
        bs: usize,
        head_wp: usize,
        cond_input: &[f32],
        flags: u8,
    ) {
        let conv_block = (flags & 32) != 0;
        let is_first = (flags & 1) != 0;
        let is_last = (flags & 2) != 0;
        let use_gating = (flags & 4) != 0;
        let use_blending = (flags & 8) != 0;
        let use_cond_dsp = (flags & 16) != 0;
        let channels = self.channels;
        let bn = self.bottleneck;
        let has = self.head_accum_size;
        let cond_size = self.condition_size;
        let zo = if use_gating || use_blending {
            bn * 2
        } else {
            bn
        };
        let cond_len = nf * cond_size;
        let cond_buf: &[f32] = if use_cond_dsp {
            &self.condition_dsp_output[..cond_len]
        } else {
            cond_input
        };
        let lookback = self.layer_lookbacks[li];
        let max_lookback_cols = lookback / channels;
        let is_hf = crate::math::activations::activation_precision()
            == crate::math::activations::ActivationPrecision::Standard;
        let history = &self.layer_buffers[li][bs - lookback..bs + nf * channels];
        let layer = &mut self.layers[li];

        // Stage 0: dilated convolution for the whole block into `z_block[nf][zo]`.
        let z_block = &mut self.z_block_scratch[..nf * zo];
        // SAFETY: `conv_block` is only set when `conv_supports_block` held for this layer
        // (block kernel geometry validated by the dispatcher); otherwise each frame runs
        // the single-frame kernel with the same lookback indexing as the per-frame driver.
        unsafe {
            if conv_block {
                match layer.conv {
                    crate::models::a2::conv1d::A2Conv1d::Standard(ref conv_std) => {
                        conv_std.process_block_no_mixin_4wide(
                            history,
                            z_block,
                            max_lookback_cols,
                            nf,
                        );
                    }
                    crate::models::a2::conv1d::A2Conv1d::Grouped(ref conv_grp) => {
                        conv_grp.process_block_no_mixin_avx2(
                            history,
                            z_block,
                            max_lookback_cols,
                            nf,
                        );
                    }
                }
            } else {
                for f in 0..nf {
                    let frame_idx = max_lookback_cols + f;
                    layer.conv.process_single_frame::<M>(
                        history,
                        &mut z_block[f * zo..(f + 1) * zo],
                        frame_idx,
                        None,
                    );
                }
            }
        }

        // Stage 1: FiLM after conv (block-wide).
        if let Some(ref mut film) = layer.conv_post_film {
            // SAFETY: `staged_block_fits` guarantees `film.channels >= zo`, `z_block` covers
            // `nf * zo`, and `cond_buf` covers `nf * cond_size`.
            unsafe { film_block_apply(film, z_block, cond_buf, nf, zo) };
        }

        // Stage 2: optional FiLM on the condition feeding the mixin (block-wide).
        let mut cond_is_modulated = false;
        if let Some(ref mut film) = layer.input_mixin_pre_film {
            let cond_blk = &mut self.cond_blk_scratch[..cond_len];
            cond_blk.copy_from_slice(&cond_buf[..cond_len]);
            // SAFETY: `staged_block_fits` guarantees `film.channels >= cond_size` and the
            // scratch/condition lengths above.
            unsafe { film_block_apply(film, cond_blk, cond_buf, nf, cond_size) };
            cond_is_modulated = true;
        }
        let cond_mixin: &[f32] = if cond_is_modulated {
            &self.cond_blk_scratch[..cond_len]
        } else {
            cond_buf
        };

        // Stage 3: input mixin per frame, then optional FiLM on the mixin output.
        if layer.input_mixin_post_film.is_none() {
            for f in 0..nf {
                // SAFETY: rows are exact `cond_size` / `zo` windows inside their buffers.
                unsafe {
                    mixin_accumulate_row(
                        &layer.mixin_w,
                        &cond_mixin[f * cond_size..(f + 1) * cond_size],
                        cond_size,
                        layer.mixin_groups,
                        zo,
                        &mut z_block[f * zo..(f + 1) * zo],
                    );
                }
            }
        } else {
            let mix_blk = &mut self.mixin_blk_scratch[..nf * zo];
            for f in 0..nf {
                // SAFETY: rows are exact `cond_size` / `zo` windows inside their buffers.
                unsafe {
                    mixin_store_row(
                        &layer.mixin_w,
                        &cond_mixin[f * cond_size..(f + 1) * cond_size],
                        cond_size,
                        layer.mixin_groups,
                        zo,
                        &mut mix_blk[f * zo..(f + 1) * zo],
                    );
                }
            }
            if let Some(ref mut film) = layer.input_mixin_post_film {
                // SAFETY: `staged_block_fits` guarantees `film.channels >= zo` and coverage.
                unsafe { film_block_apply(film, mix_blk, cond_buf, nf, zo) };
            }
            for f in 0..nf {
                // SAFETY: both rows hold exactly `zo` values.
                unsafe {
                    add_row(
                        &mut z_block[f * zo..(f + 1) * zo],
                        &mix_blk[f * zo..(f + 1) * zo],
                    );
                }
            }
        }

        // Stage 4: FiLM before activation (block-wide).
        if let Some(ref mut film) = layer.activation_pre_film {
            // SAFETY: coverage and width checked by `staged_block_fits`.
            unsafe { film_block_apply(film, z_block, cond_buf, nf, zo) };
        }

        // Stage 5: activation or gating/blending per frame; compact the first `bn` lanes of
        // each frame into `act_blk[nf][bn]` for the post-activation stages.
        let act_blk = &mut self.act_blk_scratch[..nf * bn];
        let gating_config = self.gating_configs[li].as_ref();
        let mut blending_config = self.blending_configs[li].as_mut();
        let activation = &self.activations[li];
        for f in 0..nf {
            let bc = blending_config.as_deref_mut();
            let z_row = &mut z_block[f * zo..(f + 1) * zo];
            // SAFETY: `z_row` has exactly `zo` lanes; `M` matches the CPU ISA.
            unsafe {
                activation_row::<M>(
                    z_row,
                    bn,
                    use_gating,
                    use_blending,
                    gating_config,
                    bc,
                    activation,
                    is_hf,
                );
            }
            act_blk[f * bn..(f + 1) * bn].copy_from_slice(&z_row[..bn]);
        }

        // Stage 6: FiLM after activation (block-wide).
        if let Some(ref mut film) = layer.activation_post_film {
            // SAFETY: coverage and width checked by `staged_block_fits`.
            unsafe { film_block_apply(film, act_blk, cond_buf, nf, bn) };
        }
        let act_blk: &[f32] = act_blk;

        // Stage 7: head projection and head ring accumulation.
        if layer.head1x1_active {
            let h1_blk = &mut self.head1x1_blk_scratch[..nf * has];
            for f in 0..nf {
                // SAFETY: `act_blk` row has `bn` lanes; `h1_blk` row has `has` lanes.
                unsafe {
                    head1x1_row(
                        &layer.head1x1_w,
                        &layer.head1x1_b,
                        &act_blk[f * bn..(f + 1) * bn],
                        bn,
                        has,
                        &mut h1_blk[f * has..(f + 1) * has],
                    );
                }
            }
            if let Some(ref mut film) = layer.head1x1_post_film {
                // SAFETY: coverage and width checked by `staged_block_fits`.
                unsafe { film_block_apply(film, h1_blk, cond_buf, nf, has) };
            }
            for f in 0..nf {
                let head_off = (head_wp + f) * has;
                // SAFETY: `advance_head_ring` keeps `head_wp + nf <= head_cap`, so the ring
                // slot `head_off..head_off + has` lies inside `head_accum`.
                unsafe {
                    head_accumulate_row(
                        &mut self.head_accum[head_off..head_off + has],
                        &h1_blk[f * has..(f + 1) * has],
                        is_first,
                    );
                }
            }
        } else {
            debug_assert_eq!(
                bn, has,
                "head1x1 must be active when bottleneck != head_accum_size"
            );
            for f in 0..nf {
                let head_off = (head_wp + f) * has;
                // SAFETY: same ring bound as above; `bn == has` (debug_assert).
                unsafe {
                    head_accumulate_row(
                        &mut self.head_accum[head_off..head_off + bn],
                        &act_blk[f * bn..(f + 1) * bn],
                        is_first,
                    );
                }
            }
        }

        // Stage 8: l1x1 residual into `layer_in` (skipped on the last layer).
        if !is_last {
            let l1_blk = &mut self.l1x1_blk_scratch[..nf * channels];
            for f in 0..nf {
                // SAFETY: `act_blk` row has `bn` lanes; `l1_blk` row has `channels` lanes.
                unsafe {
                    l1x1_row(
                        &layer.l1x1_w,
                        &layer.l1x1_b,
                        &act_blk[f * bn..(f + 1) * bn],
                        bn,
                        channels,
                        layer.l1x1_groups,
                        &mut l1_blk[f * channels..(f + 1) * channels],
                    );
                }
            }
            if let Some(ref mut film) = layer.layer1x1_post_film {
                // SAFETY: coverage and width checked by `staged_block_fits`.
                unsafe { film_block_apply(film, l1_blk, cond_buf, nf, channels) };
            }
            for f in 0..nf {
                // SAFETY: `layer_in` holds `nf * channels` values for the block.
                unsafe {
                    add_row(
                        &mut self.layer_in[f * channels..(f + 1) * channels],
                        &l1_blk[f * channels..(f + 1) * channels],
                    );
                }
            }
        }
    }

    /// Finalizes the head convolution and advances the head write position.
    #[inline(always)]
    fn head_finalize(&mut self, head_wp: usize, nf: usize, output: &mut [f32]) {
        self.head_write_pos = (head_wp + nf) & self.head_ring_mask;

        let head_size = self.head_size;
        if head_size == 1 {
            if let Some(ref head) = self.head_conv {
                head.process(
                    &self.head_accum,
                    self.head_write_pos,
                    self.head_ring_mask,
                    nf,
                    output,
                );
            }
        } else {
            // Multi-output head: same projection as `cascade_head_finalize`
            // via the shared `project_heads` helper (`head_size` interleaved
            // channels per frame, `head_rechannel_w` Conv1D over
            // `head_accum_size`, bias, then per-channel scale).
            super::process_cascade::project_heads(
                &self.head_accum,
                &self.head_rechannel_w,
                &self.head_rechannel_b,
                &self.head_rechannel_scale,
                self.head_write_pos,
                self.head_ring_mask,
                head_size,
                self.head_accum_size,
                self.head_kernel_size,
                nf,
                output,
            );
        }
    }
}
