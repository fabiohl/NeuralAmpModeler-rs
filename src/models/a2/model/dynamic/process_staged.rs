// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Stage-major FiLM block forward driver for `WaveNetA2Dyn` (x86-64 path).

use crate::math::common::SimdMath;
use crate::models::a2::film::film_block_apply;

use super::WaveNetA2Dyn;
use super::process::{
    FLAG_CONV_BLOCK, FLAG_IS_FIRST, FLAG_IS_LAST, FLAG_USE_BLENDING, FLAG_USE_COND_DSP,
    FLAG_USE_GATING,
};
use super::process_frame::{
    activation_row, add_row, head_accumulate_row, head1x1_row, l1x1_row, mixin_accumulate_row,
    mixin_store_row,
};

impl WaveNetA2Dyn {
    /// Returns `true` when the stage-major FiLM driver can run on layer `li` for `nf`
    /// frames: every active FiLM slot covers its stage width and every block scratch
    /// buffer holds `nf` rows. Fail-closed: `false` keeps the per-frame driver.
    pub(super) fn staged_block_fits(&self, li: usize, nf: usize, z_out_ch: usize) -> bool {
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
    #[inline(never)]
    pub(super) unsafe fn layer_forward_dyn_staged<M: SimdMath>(
        &mut self,
        li: usize,
        nf: usize,
        bs: usize,
        head_wp: usize,
        cond_input: &[f32],
        flags: u8,
    ) {
        let conv_block = (flags & FLAG_CONV_BLOCK) != 0;
        let is_first = (flags & FLAG_IS_FIRST) != 0;
        let is_last = (flags & FLAG_IS_LAST) != 0;
        let use_gating = (flags & FLAG_USE_GATING) != 0;
        let use_blending = (flags & FLAG_USE_BLENDING) != 0;
        let use_cond_dsp = (flags & FLAG_USE_COND_DSP) != 0;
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
}
