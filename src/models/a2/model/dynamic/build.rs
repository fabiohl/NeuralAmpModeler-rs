// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Weight loading for the dynamic A2 model.
//!
//! Parses a flat f32 weight stream in NAM JSON order and populates
//! the model layers with runtime-dimensioned weights. Supports
//! gating/blending (2× bottleneck), head1x1, and per-layer FiLM.

use crate::common::diagnostics::NamErrorCode;
use crate::math::common::AlignedVec;
use crate::models::ModelError;
use crate::models::a2::gating::GatingMode;
use crate::models::a2::head::A2HeadConv;
use crate::models::a2::layer::A2Layer;
use crate::models::a2::weights_layout::{
    transpose_conv1d_interleaved_4wide, transpose_dense_f32, transpose_head_w,
};

use super::WaveNetA2Dyn;

enum StagedHead {
    Mono(A2HeadConv),
    Multi {
        w: AlignedVec<f32>,
        b: AlignedVec<f32>,
        scale: AlignedVec<f32>,
    },
}

struct StagedWeights {
    rechannel_w_f32: AlignedVec<f32>,
    layers: Vec<A2Layer>,
    head: StagedHead,
    #[cfg(target_arch = "aarch64")]
    cond_packed_scratch: AlignedVec<f32>,
}

impl WaveNetA2Dyn {
    /// Loads weights after rejecting non-finite values before any mutation.
    ///
    /// This is the additive, validation-first entry point for untrusted weight
    /// streams. It scans the complete slice for `NaN`/`±Inf` before delegating
    /// to [`Self::set_weights`]. A non-finite value returns
    /// [`NamErrorCode::NamJsonWeightNotFinite`] and leaves coefficients,
    /// cached layout and streaming state untouched.
    ///
    /// [`Self::set_weights`] stages and validates the complete stream before
    /// committing, so errors leave the previously loaded weights and cached
    /// layout intact.
    ///
    /// [`Self::set_weights`] remains available for compatibility and does not
    /// scan every coefficient for non-finiteness up front.
    pub fn try_set_weights_finite(&mut self, weights: &[f32]) -> Result<(), ModelError> {
        super::super::set_weights::ensure_finite_weights(weights, "try_set_weights_finite")?;
        self.set_weights(weights)
    }

    /// Loads weights from a flat f32 slice in A2 stream order.
    ///
    /// Convenience wrapper: starts at position 0 and checks exhaustion before
    /// committing so wrong-length or malformed streams leave `self` untouched.
    pub fn set_weights(&mut self, weights: &[f32]) -> Result<(), ModelError> {
        let total = weights.len();
        let mut pos: usize = 0;
        let staged = self.stage_weights_inner(weights, &mut pos, total)?;
        if pos != total {
            return Err(ModelError::new(
                NamErrorCode::WeightCountMismatch,
                format!(
                    "set_weights: stream has {} unconsumed f32 (consumed {}, total {})",
                    total - pos,
                    pos,
                    total
                ),
            ));
        }
        self.commit_staged_weights(staged);
        Ok(())
    }

    /// Loads weights starting at `*pos` in the stream.
    ///
    /// Advances `*pos` past the consumed weights. Does NOT check for
    /// exhaustion — the caller is responsible for managing the total
    /// weight stream (used for multi-array cascade loading).
    ///
    /// Stages every allocation and validation step before mutating `self`,
    /// so any error leaves the previous weights and cached layout unchanged.
    pub(crate) fn load_weights_inner(
        &mut self,
        weights: &[f32],
        pos: &mut usize,
        total: usize,
    ) -> Result<(), ModelError> {
        let staged = self.stage_weights_inner(weights, pos, total)?;
        self.commit_staged_weights(staged);
        Ok(())
    }

    /// Parses, validates, and allocates all replacement buffers using `&self`
    /// so a failure can never leave the model partially mutated.
    fn stage_weights_inner(
        &self,
        weights: &[f32],
        pos: &mut usize,
        total: usize,
    ) -> Result<StagedWeights, ModelError> {
        let rechannel_w_f32 = self.load_rechannel_weights(weights, pos, total)?;

        let mut layers = Vec::with_capacity(self.num_layers);
        for i in 0..self.num_layers {
            let layer = self.load_per_layer_weights(weights, pos, total, i)?;
            layers.push(layer);
        }

        let head = self.load_head_conv_and_scale(weights, pos, total)?;

        #[cfg(target_arch = "aarch64")]
        let cond_packed_scratch = {
            let packed_len = if self.condition_size > 1 {
                self.max_buffer_size
                    .checked_mul(self.condition_size)
                    .ok_or_else(|| {
                        ModelError::new(
                            NamErrorCode::ModelBuildFailed,
                            "A2 condition packed scratch size overflow",
                        )
                    })?
            } else {
                0
            };
            AlignedVec::new(packed_len, 0.0f32).map_err(|e| {
                ModelError::new(
                    NamErrorCode::OutOfMemory,
                    format!("A2 condition packed scratch allocation failed: {e}"),
                )
            })?
        };

        Ok(StagedWeights {
            rechannel_w_f32,
            layers,
            head,
            #[cfg(target_arch = "aarch64")]
            cond_packed_scratch,
        })
    }

    /// Infallibly swaps validated weight buffers into `self` and rebuilds the
    /// runtime weight layout.
    fn commit_staged_weights(&mut self, staged: StagedWeights) {
        self.runtime_weight_layout = Err(super::super::A2WeightUpdateError::NotLoaded);
        self.rechannel_w_f32 = staged.rechannel_w_f32;
        self.layers = staged.layers;
        match staged.head {
            StagedHead::Mono(head_conv) => {
                self.head_conv = Some(head_conv);
            }
            StagedHead::Multi { w, b, scale } => {
                self.head_rechannel_w = w;
                self.head_rechannel_b = b;
                self.head_rechannel_scale = scale;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            self.cond_packed_scratch = staged.cond_packed_scratch;
            self.cond_packed_frames = 0;
        }
        self.prepare_runtime_weight_layout();
    }

    /// Loads rechannel weights from the stream: `Conv1x1(input_channels → channels)` (no bias).
    fn load_rechannel_weights(
        &self,
        weights: &[f32],
        pos: &mut usize,
        total: usize,
    ) -> Result<AlignedVec<f32>, ModelError> {
        let channels = self.channels;
        let in_ch = self.input_channels;
        let rw_count = in_ch * channels;
        let rw_f32 =
            super::super::set_weights::read_slice(weights, pos, rw_count, total, "rechannel_w")?;
        let mut rechannel_w_f32 = AlignedVec::new(rw_count, 0.0f32).map_err(|e| {
            ModelError::new(
                NamErrorCode::OutOfMemory,
                format!("A2 weight buffer allocation failed: {e}"),
            )
        })?;
        rechannel_w_f32.copy_from_slice(rw_f32);
        Ok(rechannel_w_f32)
    }

    /// Loads a single layer's weights (conv, mixin, l1x1, optional FiLM).
    fn load_per_layer_weights(
        &self,
        weights: &[f32],
        pos: &mut usize,
        total: usize,
        i: usize,
    ) -> Result<A2Layer, ModelError> {
        let channels = self.channels;
        let bottleneck = self.bottleneck;
        let ksize = self.kernel_sizes[i];
        let dilation = self.dilations[i];
        let use_gating = self.gating_modes[i] == GatingMode::Gated
            || self.gating_modes[i] == GatingMode::Blended;
        let conv_out = if use_gating {
            bottleneck * 2
        } else {
            bottleneck
        };

        // 2a. Dilated conv weights — interleave-4-wide (standard) or grouped-interleaved-4-wide.
        // Defense in depth (F-RES2-01): the loader rejects non-divisor group
        // counts at the parsing point, but `WaveNetA2Dyn::new` + `set_weights`
        // form a public construction path that bypasses that parsing — the
        // reshape arithmetic below must never see a non-divisor group count
        // (it would silently truncate `conv_w_count` and desynchronize the
        // weight stream).
        let groups_in = self.groups_input.max(1) as usize;
        if !channels.is_multiple_of(groups_in) || !conv_out.is_multiple_of(groups_in) {
            log::warn!(
                "A2 grouped conv: groups_input={groups_in} does not exactly divide \
                 channels={channels} / conv_out={conv_out} — rejecting weight stream"
            );
            return Err(ModelError::new(
                NamErrorCode::InvalidModelTopology,
                format!(
                    "A2 grouped conv: groups_input ({groups_in}) must exactly divide \
                     channels ({channels}) and conv_out ({conv_out})"
                ),
            ));
        }
        let conv_w_count = (channels * conv_out / groups_in) * ksize;
        let conv_w_f32 = super::super::set_weights::read_slice(
            weights,
            pos,
            conv_w_count,
            total,
            &format!("layer[{i}].conv_w"),
        )?;

        // 2b. Conv bias.
        let conv_b_f32 = super::super::set_weights::read_slice(
            weights,
            pos,
            conv_out,
            total,
            &format!("layer[{i}].conv_b"),
        )?;
        let conv_b = AlignedVec::from_vec(conv_b_f32.to_vec()).map_err(|e| {
            ModelError::new(
                NamErrorCode::OutOfMemory,
                format!("A2 weight buffer allocation failed: {e}"),
            )
        })?;

        let conv = if groups_in > 1 {
            crate::models::a2::conv1d::A2Conv1d::new_grouped(
                conv_w_f32, conv_b_f32, true, dilation, channels, conv_out, ksize, groups_in,
            )
            .map_err(|e| {
                log::warn!(
                    "A2 grouped conv rejected (layer[{i}], channels={channels}, \
                     conv_out={conv_out}, kernel={ksize}, groups={groups_in}): {e:?}"
                );
                ModelError::new(e, format!("A2 grouped conv creation failed: {e:?}"))
            })?
        } else {
            let conv_w_padded = conv_out.div_ceil(4) * 4 * channels * ksize;
            let mut conv_w = AlignedVec::new(conv_w_padded, 0.0f32).map_err(|e| {
                ModelError::new(
                    NamErrorCode::OutOfMemory,
                    format!("A2 weight buffer allocation failed: {e}"),
                )
            })?;
            transpose_conv1d_interleaved_4wide(conv_w_f32, &mut conv_w, channels, conv_out, ksize);
            crate::models::a2::conv1d::A2Conv1d::try_new(
                conv_w, conv_b, true, dilation, channels, conv_out, ksize,
            )?
        };

        // 2c. Mixin (group-aware).
        // C++ Conv1x1 with groups: the weight stream stores only block-diagonal
        // entries — G × out_per_group × in_per_group. Compact storage:
        // [out_ch × in_per_group] row-major; group is determined by output index.
        //
        // After reorder: transpose from row-major [out_ch][in_pg] to
        // col-major [in_pg][out_ch] so the hot path can use contiguous
        // 8-wide SIMD loads across output channels with broadcast condition
        // (AVX2 SIMD vectorization via 8-wide broadcast FMA).
        let mg: u32 = self.mixin_groups.max(1);
        // Defense in depth (F-RES2-06): same non-divisor rejection as the
        // grouped conv above — the mixin reshape divides both `condition_size`
        // (input) and `conv_out` (output) by the group count.
        if !self.condition_size.is_multiple_of(mg as usize) || !conv_out.is_multiple_of(mg as usize)
        {
            log::warn!(
                "A2 mixin: groups_input_mixin={mg} does not exactly divide \
                 condition_size={} / conv_out={conv_out} — rejecting weight stream",
                self.condition_size
            );
            return Err(ModelError::new(
                NamErrorCode::InvalidModelTopology,
                format!(
                    "A2 mixin: groups_input_mixin ({mg}) must exactly divide \
                     condition_size ({}) and conv_out ({conv_out})",
                    self.condition_size
                ),
            ));
        }
        let mixin_in_pg = self.condition_size / mg as usize;
        let mixin_out_per_g = conv_out / mg as usize;
        let mixin_count = conv_out * mixin_in_pg;
        let mixin_w_f32 = super::super::set_weights::read_slice(
            weights,
            pos,
            mixin_count,
            total,
            &format!("layer[{i}].mixin_w"),
        )?;
        let mut mixin_w_row = AlignedVec::new(mixin_count, 0.0f32).map_err(|e| {
            ModelError::new(
                NamErrorCode::OutOfMemory,
                format!("A2 weight buffer allocation failed: {e}"),
            )
        })?;
        // Reorder from group-major to per-output-channel-major:
        // Stream: for each group g, then oc, then ic.
        // Storage: mixin_w_row[oc * in_per_group + ic_local].
        {
            let mut src_idx = 0usize;
            for g in 0..mg as usize {
                let out_start = g * mixin_out_per_g;
                for oc in out_start..out_start + mixin_out_per_g {
                    let dst_base = oc * mixin_in_pg;
                    for ic in 0..mixin_in_pg {
                        mixin_w_row[dst_base + ic] = mixin_w_f32[src_idx];
                        src_idx += 1;
                    }
                }
            }
        }
        // Transpose from row-major [out_per_g][in_pg] to col-major
        // [in_pg][out_per_g] within each group block, so the hot path can
        // use contiguous 8-wide SIMD loads across output channels with
        // Broadcast condition.
        let mut mixin_w = AlignedVec::new(mixin_count, 0.0f32).map_err(|e| {
            ModelError::new(
                NamErrorCode::OutOfMemory,
                format!("A2 weight buffer allocation failed: {e}"),
            )
        })?;
        for g in 0..mg as usize {
            let group_base = g * mixin_out_per_g * mixin_in_pg;
            let out_start = g * mixin_out_per_g;
            for ic in 0..mixin_in_pg {
                for oc in 0..mixin_out_per_g {
                    mixin_w[group_base + ic * mixin_out_per_g + oc] =
                        mixin_w_row[(out_start + oc) * mixin_in_pg + ic];
                }
            }
        }

        // 2d. L1x1 (group-aware).
        // Groups=1: dense col-major `[bottleneck][channels]` (backward compat).
        // Groups>1: compact `[channels × in_per_group]` row-major per output channel.
        let lg: u32 = self.l1x1_groups.max(1);
        // Defense in depth (F-RES2-06): layer1x1 divides `bottleneck` (input)
        // and `channels` (output) by the group count — both must be exact.
        if !bottleneck.is_multiple_of(lg as usize) || !channels.is_multiple_of(lg as usize) {
            log::warn!(
                "A2 layer1x1: groups={lg} does not exactly divide \
                 bottleneck={bottleneck} / channels={channels} — rejecting weight stream"
            );
            return Err(ModelError::new(
                NamErrorCode::InvalidModelTopology,
                format!(
                    "A2 layer1x1: groups ({lg}) must exactly divide \
                     bottleneck ({bottleneck}) and channels ({channels})"
                ),
            ));
        }
        let l1x1_in_pg = bottleneck / lg as usize;
        let l1x1_out_per_g = channels / lg as usize;
        let l1x1_w_count = if lg > 1 {
            channels * l1x1_in_pg
        } else {
            bottleneck * channels
        };
        let l1x1_w_f32 = super::super::set_weights::read_slice(
            weights,
            pos,
            l1x1_w_count,
            total,
            &format!("layer[{i}].l1x1_w"),
        )?;
        let l1x1_w = if lg > 1 {
            let mut w = AlignedVec::new(l1x1_w_count, 0.0f32).map_err(|e| {
                ModelError::new(
                    NamErrorCode::OutOfMemory,
                    format!("A2 weight buffer allocation failed: {e}"),
                )
            })?;
            let mut src_idx = 0usize;
            for g in 0..lg as usize {
                let out_start = g * l1x1_out_per_g;
                for oc in out_start..out_start + l1x1_out_per_g {
                    let dst_base = oc * l1x1_in_pg;
                    for ic in 0..l1x1_in_pg {
                        w[dst_base + ic] = l1x1_w_f32[src_idx];
                        src_idx += 1;
                    }
                }
            }
            w
        } else {
            let mut w = AlignedVec::new(l1x1_w_count, 0.0f32).map_err(|e| {
                ModelError::new(
                    NamErrorCode::OutOfMemory,
                    format!("A2 weight buffer allocation failed: {e}"),
                )
            })?;
            transpose_dense_f32(l1x1_w_f32, &mut w, bottleneck, channels);
            w
        };

        let l1x1_b_f32 = super::super::set_weights::read_slice(
            weights,
            pos,
            channels,
            total,
            &format!("layer[{i}].l1x1_b"),
        )?;
        let l1x1_b = AlignedVec::from_vec(l1x1_b_f32.to_vec()).map_err(|e| {
            ModelError::new(
                NamErrorCode::OutOfMemory,
                format!("A2 weight buffer allocation failed: {e}"),
            )
        })?;

        let mut layer = A2Layer::new_dyn(
            conv,
            mixin_w,
            l1x1_w,
            l1x1_b,
            channels,
            bottleneck,
            self.condition_size,
        );
        layer.mixin_groups = mg;
        layer.l1x1_groups = lg;
        debug_assert_eq!(
            layer.l1x1_w.len(),
            if lg > 1 {
                channels * (bottleneck / lg as usize)
            } else {
                bottleneck * channels
            },
            "l1x1_w dimension mismatch: len={}, channels={}, bottleneck={}, groups={}",
            layer.l1x1_w.len(),
            channels,
            bottleneck,
            lg
        );
        debug_assert_eq!(
            layer.mixin_w.len(),
            conv_out * (self.condition_size / mg.max(1) as usize),
            "mixin_w dimension mismatch: len={}, expected conv_out={} * (condition_size={} / groups={}) = {}",
            layer.mixin_w.len(),
            conv_out,
            self.condition_size,
            mg.max(1),
            conv_out * (self.condition_size / mg.max(1) as usize)
        );

        // Load per-layer head1x1 projection weights (C++ `Layer::set_weights_`
        // loads `_head1x1` immediately after `_layer1x1` before FiLM).
        self.load_head1x1_for_layer(&mut layer, weights, pos, total, i, bottleneck)?;

        // FiLM layers (if active in layer_raw JSON) — read weights after l1x1 bias.
        if let Some(ref raw) = self.layer_raw {
            let configs = super::super::set_weights::parse_film_configs(raw)?;
            super::super::set_weights::load_film_for_layer_dynamic(
                &mut layer,
                &configs,
                channels,
                bottleneck,
                conv_out,
                self.condition_size,
                self.head_accum_size.max(1),
                weights,
                pos,
                total,
                i,
            )?;
        }

        Ok(layer)
    }

    /// Loads per-layer head1x1 projection weights and bias into the layer.
    ///
    /// C++ `Layer::set_weights_` loads `_head1x1` immediately after `_layer1x1`
    /// before FiLM. Supports both dense (groups=1) and grouped (>1) layouts.
    fn load_head1x1_for_layer(
        &self,
        layer: &mut A2Layer,
        weights: &[f32],
        pos: &mut usize,
        total: usize,
        i: usize,
        bottleneck: usize,
    ) -> Result<(), ModelError> {
        if !self.head1x1_active {
            return Ok(());
        }
        let h1_in = self.head1x1_h1_in;
        let h1_out = self.head_accum_size;
        // F-RES2-06: the group count is the exact quotient `bottleneck / h1_in`
        // — the loader guarantees `head1x1.groups` divides `bottleneck` and
        // `head_accum_size` at the parsing point, so a zero `h1_in` or a
        // non-exact division here means the weight stream was built outside
        // the loader; fail closed instead of silently falling back to the
        // dense layout or leaving group-block outputs unwritten.
        let h1_groups = if h1_in == 0
            || !bottleneck.is_multiple_of(h1_in)
            || !h1_out.is_multiple_of(bottleneck / h1_in)
        {
            log::warn!(
                "A2 head1x1: h1_in={h1_in} does not exactly divide \
                 bottleneck={bottleneck} / head_accum_size={h1_out} — rejecting weight stream"
            );
            return Err(ModelError::new(
                NamErrorCode::InvalidModelTopology,
                format!(
                    "A2 head1x1: h1_in ({h1_in}) must exactly divide \
                     bottleneck ({bottleneck}) and head_accum_size ({h1_out})"
                ),
            ));
        } else {
            bottleneck / h1_in
        };
        let h1_is_grouped = h1_groups > 1;
        let h1_w_count = h1_out * h1_in;
        let h1_w_f32 = super::super::set_weights::read_slice(
            weights,
            pos,
            h1_w_count,
            total,
            &format!("layer[{i}].head1x1_w"),
        )?;
        let h1_w = if h1_is_grouped {
            // Grouped head1x1 keeps contiguous per-group `[out_per_g][in_per_g]` rows.
            let mut w = AlignedVec::new(h1_w_count, 0.0f32).map_err(|e| {
                ModelError::new(
                    NamErrorCode::OutOfMemory,
                    format!("A2 weight buffer allocation failed: {e}"),
                )
            })?;
            let out_per_g = h1_out / h1_groups;
            let in_per_g = h1_in;
            let mut src_idx = 0usize;
            for g in 0..h1_groups {
                let out_start = g * out_per_g;
                for oc in out_start..out_start + out_per_g {
                    let dst_base = oc * in_per_g;
                    for ic in 0..in_per_g {
                        w[dst_base + ic] = h1_w_f32[src_idx];
                        src_idx += 1;
                    }
                }
            }
            w
        } else {
            // Un-grouped dense head1x1 keeps row-major `[out][in]` layout to match
            // `head1x1_row` (`process_frame.rs`) and NAMCore `Conv1x1`.
            let mut w = AlignedVec::new(h1_w_count, 0.0f32).map_err(|e| {
                ModelError::new(
                    NamErrorCode::OutOfMemory,
                    format!("A2 weight buffer allocation failed: {e}"),
                )
            })?;
            w.copy_from_slice(h1_w_f32);
            w
        };
        let h1_b_f32 = super::super::set_weights::read_slice(
            weights,
            pos,
            h1_out,
            total,
            &format!("layer[{i}].head1x1_b"),
        )?;
        let mut h1_b = AlignedVec::new(h1_out, 0.0f32).map_err(|e| {
            ModelError::new(
                NamErrorCode::OutOfMemory,
                format!("A2 weight buffer allocation failed: {e}"),
            )
        })?;
        h1_b.copy_from_slice(h1_b_f32);
        debug_assert_eq!(
            h1_w.len(),
            h1_out * h1_in,
            "head1x1_w dimension mismatch: len={}, head_accum_size={}, h1_in={}, groups={}",
            h1_w.len(),
            h1_out,
            h1_in,
            h1_groups
        );
        layer.head1x1_active = true;
        layer.head1x1_w = h1_w;
        layer.head1x1_b = h1_b;
        Ok(())
    }

    /// Loads head conv weights (K=16), bias, and head scale from the stream.
    ///
    /// For head_size == 1, builds a mono `A2HeadConv`.
    /// For head_size > 1 (multi-array cascade arrays with
    /// multi-channel output), loads a full Conv1D per output channel:
    /// `head_size × K × head_accum_size` weights + `head_size` bias + `head_size` scale.
    fn load_head_conv_and_scale(
        &self,
        weights: &[f32],
        pos: &mut usize,
        total: usize,
    ) -> Result<StagedHead, ModelError> {
        let channels = self.head_accum_size;
        let head_k = self.head_kernel_size;
        let head_size = self.head_size;

        if head_size == 1 {
            let head_w_f32 = super::super::set_weights::read_slice(
                weights,
                pos,
                head_k * channels,
                total,
                "head_w",
            )?;
            let mut head_w = AlignedVec::new(head_k * channels, 0.0f32).map_err(|e| {
                ModelError::new(
                    NamErrorCode::OutOfMemory,
                    format!("A2 weight buffer allocation failed: {e}"),
                )
            })?;
            transpose_head_w(head_w_f32, &mut head_w, channels, head_k);

            let head_b = {
                let s = super::super::set_weights::read_slice(weights, pos, 1, total, "head_b")?;
                if !s[0].is_finite() {
                    return Err(ModelError::new(
                        NamErrorCode::NamJsonWeightNotFinite,
                        format!("set_weights: head_b is not finite (value: {:e})", s[0]),
                    ));
                }
                s[0]
            };

            let head_scale = {
                let s =
                    super::super::set_weights::read_slice(weights, pos, 1, total, "head_scale")?;
                if !s[0].is_finite() {
                    return Err(ModelError::new(
                        NamErrorCode::NamJsonWeightNotFinite,
                        format!("set_weights: head_scale is not finite (value: {:e})", s[0]),
                    ));
                }
                s[0]
            };

            Ok(StagedHead::Mono(A2HeadConv::new_with_kernel(
                head_w, head_b, head_scale, channels, head_k,
            )))
        } else {
            // Multi-channel head: full Conv1D per output channel.
            let per_oc_w_count = head_k * channels;
            let total_w_count = head_size * per_oc_w_count;
            let head_w_f32 = super::super::set_weights::read_slice(
                weights,
                pos,
                total_w_count,
                total,
                "head_rechannel_w",
            )?;
            let mut head_w = AlignedVec::new(total_w_count, 0.0f32).map_err(|e| {
                ModelError::new(
                    NamErrorCode::OutOfMemory,
                    format!("A2 weight buffer allocation failed: {e}"),
                )
            })?;
            for oc in 0..head_size {
                let src = &head_w_f32[oc * per_oc_w_count..(oc + 1) * per_oc_w_count];
                let dst = &mut head_w[oc * per_oc_w_count..(oc + 1) * per_oc_w_count];
                transpose_head_w(src, dst, channels, head_k);
            }

            let mut head_b = AlignedVec::new(head_size, 0.0f32).map_err(|e| {
                ModelError::new(
                    NamErrorCode::OutOfMemory,
                    format!("A2 weight buffer allocation failed: {e}"),
                )
            })?;
            if self.head_bias {
                let head_b_f32 = super::super::set_weights::read_slice(
                    weights,
                    pos,
                    head_size,
                    total,
                    "head_rechannel_b",
                )?;
                for &b in head_b_f32 {
                    if !b.is_finite() {
                        return Err(ModelError::new(
                            NamErrorCode::NamJsonWeightNotFinite,
                            format!(
                                "set_weights: head_rechannel_b contains non-finite value (value: {:e})",
                                b
                            ),
                        ));
                    }
                }
                head_b.copy_from_slice(head_b_f32);
            }

            // Head scale is a model-level scalar in C++ NAMCore WaveNet::_head_scale,
            // NOT a per-channel array consumed during head rechannel. Allocate 1.0f32
            // without consuming floats from weights.
            let head_scale = AlignedVec::new(head_size, 1.0f32).map_err(|e| {
                ModelError::new(
                    NamErrorCode::OutOfMemory,
                    format!("A2 weight buffer allocation failed: {e}"),
                )
            })?;

            Ok(StagedHead::Multi {
                w: head_w,
                b: head_b,
                scale: head_scale,
            })
        }
    }
}
