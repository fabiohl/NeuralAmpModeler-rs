// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Shared preflight and in-place coefficient packing for A2 runtime updates.

use crate::math::common::AlignedVec;
use crate::models::a2::conv1d::A2Conv1d;
use crate::models::a2::conv1d_ch::A2Conv1dCh;
use crate::models::a2::film::FiLMLayer;
use crate::models::a2::layer::{A2ConvCh, A2Layer};
use crate::models::a2::weights_layout::{
    film_bias_count, film_bias_count_generic, film_weight_count, film_weight_count_generic,
    transpose_conv1d_interleaved_4wide, transpose_dense_f32,
};

/// Nonallocating errors from A2 runtime weight updates on
/// [`super::WaveNetA2`], [`super::dynamic::WaveNetA2Dyn`] and
/// [`super::cascade::WaveNetA2Cascade`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum A2WeightUpdateError {
    /// A successful weight load must finish before runtime updates.
    #[error("A2 weights have not been loaded")]
    NotLoaded,
    /// The loaded topology is not supported by the update API.
    #[error("Unsupported A2 runtime weight-update topology")]
    UnsupportedTopology,
    /// The stream must have exactly the prepared serialized weight count.
    #[error("A2 runtime update needs {expected} weights, got {actual}")]
    WeightCountMismatch {
        /// Required number of serialized f32 coefficients.
        expected: usize,
        /// Supplied number of serialized f32 coefficients.
        actual: usize,
    },
    /// The separately supplied cascade-level scale must be finite.
    #[error("A2 cascade head scale is not finite")]
    NonFiniteHeadScale,
    /// Every coefficient, including head scale, must be finite.
    #[error("A2 runtime update contains a non-finite weight at index {index}")]
    NonFiniteWeight {
        /// Position in the NAM serialized weight stream.
        index: usize,
    },
    /// The caller-supplied crossfade scratch does not match the model or block.
    #[error("A2 runtime weight-crossfade scratch does not match the model or block size")]
    ScratchMismatch,
}

/// Pre-allocated scratch storage for opt-in single-block linear crossfading on
/// [`super::dynamic::WaveNetA2Dyn::update_weights_crossfaded`].
///
/// Construct off the audio thread via
/// [`super::dynamic::WaveNetA2Dyn::prepare_weight_crossfade_scratch`]. No heap
/// allocation occurs while crossfading on the audio thread.
pub struct A2WeightCrossfadeScratch {
    pub(super) alt_output: AlignedVec<f32>,
    pub(super) layer_history: AlignedVec<f32>,
    pub(super) layer_history_spans: Vec<(usize, usize)>,
    pub(super) layer_buffer_starts: Vec<usize>,
    pub(super) head_accum: AlignedVec<f32>,
    pub(super) head_write_pos: usize,
    pub(super) max_block: usize,
    pub(super) expected_weights: usize,
    pub(super) num_layers: usize,
}

impl A2WeightCrossfadeScratch {
    /// Maximum block size supported by this scratch buffer.
    #[inline]
    pub fn max_block(&self) -> usize {
        self.max_block
    }

    /// Serialized weight count this scratch was prepared for.
    #[inline]
    pub fn expected_weights(&self) -> usize {
        self.expected_weights
    }

    /// Returns the heap bytes owned by this crossfade scratch buffer.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.alt_output.memory_bytes()
            + self.layer_history.memory_bytes()
            + self.layer_history_spans.len() * std::mem::size_of::<(usize, usize)>()
            + self.layer_buffer_starts.len() * std::mem::size_of::<usize>()
            + self.head_accum.memory_bytes()
    }
}

#[derive(Clone, Copy)]
pub(super) struct LayerShape {
    pub channels: usize,
    pub bottleneck: usize,
    pub conv_out: usize,
    pub condition: usize,
    pub head_accum_size: usize,
    pub kernel: usize,
    pub dilation: usize,
    pub groups_input: u32,
    pub mixin_groups: u32,
    pub l1x1_groups: u32,
    pub head1x1_active: bool,
    pub head1x1_h1_in: usize,
}

/// Returns the channel width modulated by FiLM slot `idx`.
#[inline]
fn film_slot_channels(idx: usize, shape: LayerShape) -> usize {
    match idx {
        0 => shape.channels,
        1 => shape.conv_out,
        2 => shape.condition,
        3 => shape.conv_out,
        4 => shape.conv_out,
        5 => shape.bottleneck,
        6 => shape.channels,
        7 => shape.head_accum_size.max(1),
        _ => shape.channels,
    }
}

/// Validates a FiLM slot and returns `(weight_count, bias_count)` in stream order.
fn film_slot_counts(film: &FiLMLayer, idx: usize, shape: LayerShape) -> Option<(usize, usize)> {
    if !film.config.active || film.config.groups == 0 {
        return None;
    }
    let film_ch = film_slot_channels(idx, shape);
    if film.cond_size != shape.condition || film.channels != film_ch {
        return None;
    }
    let g = film.config.groups;
    let w_count = if shape.condition > 1 {
        film_weight_count_generic(g, shape.condition, film_ch, film.config.shift)
    } else {
        film_weight_count(g, shape.condition, film_ch, film.config.shift)
    };
    let b_count = if shape.condition > 1 {
        film_bias_count_generic(film_ch, film.config.shift)
    } else {
        film_bias_count(film_ch, film.config.shift)
    };
    let expected_bias = film_bias_count(film_ch, film.config.shift);
    if film.weights.len() != w_count || film.bias.len() != expected_bias || b_count > expected_bias
    {
        return None;
    }
    Some((w_count, b_count))
}

#[inline]
fn layer_film_slots(layer: &A2Layer) -> [Option<&FiLMLayer>; 8] {
    [
        layer.conv_pre_film.as_ref(),
        layer.conv_post_film.as_ref(),
        layer.input_mixin_pre_film.as_ref(),
        layer.input_mixin_post_film.as_ref(),
        layer.activation_pre_film.as_ref(),
        layer.activation_post_film.as_ref(),
        layer.layer1x1_post_film.as_ref(),
        layer.head1x1_post_film.as_ref(),
    ]
}

#[inline]
fn layer_film_slots_mut(layer: &mut A2Layer) -> [Option<&mut FiLMLayer>; 8] {
    [
        layer.conv_pre_film.as_mut(),
        layer.conv_post_film.as_mut(),
        layer.input_mixin_pre_film.as_mut(),
        layer.input_mixin_post_film.as_mut(),
        layer.activation_pre_film.as_mut(),
        layer.activation_post_film.as_mut(),
        layer.layer1x1_post_film.as_mut(),
        layer.head1x1_post_film.as_mut(),
    ]
}

/// Validates every destination and computes the serialized count with checked
/// arithmetic. A None result must be handled before any coefficient is changed.
pub(super) fn layer_weight_count(layer: &A2Layer, shape: LayerShape) -> Option<usize> {
    let LayerShape {
        channels,
        bottleneck,
        conv_out,
        condition,
        head_accum_size,
        kernel,
        dilation,
        groups_input,
        mixin_groups,
        l1x1_groups,
        head1x1_active,
        head1x1_h1_in,
    } = shape;
    if channels == 0 || bottleneck == 0 || conv_out == 0 || condition == 0 || kernel == 0 {
        return None;
    }

    let groups_in = groups_input.max(1) as usize;
    if !channels.is_multiple_of(groups_in) || !conv_out.is_multiple_of(groups_in) {
        return None;
    }
    let raw_conv = (conv_out / groups_in)
        .checked_mul(channels)?
        .checked_mul(kernel)?;

    let conv_valid = match &layer.conv {
        A2Conv1d::Standard(conv) if groups_in == 1 => {
            let padded = conv_out
                .div_ceil(4)
                .checked_mul(4)?
                .checked_mul(channels)?
                .checked_mul(kernel)?;
            conv.in_ch == channels
                && conv.out_ch == conv_out
                && conv.kernel == kernel
                && conv.dilation == dilation
                && conv.do_bias
                && conv.interleave_width == 4
                && conv.num_blocks == conv_out.div_ceil(4)
                && conv.weights.len() == padded
                && conv.bias.len() == conv_out
        }
        A2Conv1d::Grouped(conv) if groups_in > 1 => {
            conv.is_update_valid(channels, conv_out, kernel, dilation, groups_in)
        }
        _ => false,
    };
    // Verify specialized CH=3/CH=8 fast-path buffers match the requested shape.
    let specialized = match &layer.conv_ch {
        None => true,
        Some(A2ConvCh::Ch3(c)) if groups_in == 1 && channels == 3 && conv_out == 3 => {
            ch_valid(c, kernel, dilation)
        }
        Some(A2ConvCh::Ch8(c)) if groups_in == 1 && channels == 8 && conv_out == 8 => {
            ch_valid(c, kernel, dilation)
        }
        _ => false,
    };

    let mg = mixin_groups.max(1);
    if !condition.is_multiple_of(mg as usize) || !conv_out.is_multiple_of(mg as usize) {
        return None;
    }
    let mixin = conv_out.checked_mul(condition / mg as usize)?;

    let lg = l1x1_groups.max(1);
    if !bottleneck.is_multiple_of(lg as usize) || !channels.is_multiple_of(lg as usize) {
        return None;
    }
    let residual = channels.checked_mul(bottleneck / lg as usize)?;

    let head1x1_count = if head1x1_active {
        if head1x1_h1_in == 0 || head_accum_size == 0 || !bottleneck.is_multiple_of(head1x1_h1_in) {
            return None;
        }
        let h1_groups = bottleneck / head1x1_h1_in;
        if !head_accum_size.is_multiple_of(h1_groups) {
            return None;
        }
        let h1_w = head_accum_size.checked_mul(head1x1_h1_in)?;
        if !layer.head1x1_active
            || layer.head1x1_w.len() != h1_w
            || layer.head1x1_b.len() != head_accum_size
        {
            return None;
        }
        h1_w.checked_add(head_accum_size)?
    } else {
        if layer.head1x1_active || !layer.head1x1_w.is_empty() || !layer.head1x1_b.is_empty() {
            return None;
        }
        0
    };

    let valid = conv_valid
        && specialized
        && layer.mixin_groups == mg
        && layer.mixin_w.len() == mixin
        && layer.l1x1_groups == lg
        && layer.l1x1_w.len() == residual
        && layer.l1x1_b.len() == channels;
    if !valid {
        return None;
    }

    let mut total = raw_conv
        .checked_add(conv_out)?
        .checked_add(mixin)?
        .checked_add(residual)?
        .checked_add(channels)?
        .checked_add(head1x1_count)?;

    for (idx, slot) in layer_film_slots(layer).into_iter().enumerate() {
        if let Some(film) = slot {
            let (w_count, b_count) = film_slot_counts(film, idx, shape)?;
            total = total.checked_add(w_count)?.checked_add(b_count)?;
        }
    }
    Some(total)
}

/// Only called after all layers, stream length and finiteness passed preflight.
pub(super) fn write_layer(
    layer: &mut A2Layer,
    shape: LayerShape,
    weights: &[f32],
    pos: &mut usize,
) {
    let groups_in = shape.groups_input.max(1) as usize;
    let raw_conv_len = (shape.conv_out / groups_in) * shape.channels * shape.kernel;
    let raw = take(weights, pos, raw_conv_len);
    let bias = take(weights, pos, shape.conv_out);
    match &mut layer.conv {
        A2Conv1d::Standard(conv) => {
            conv.weights.fill(0.0);
            transpose_conv1d_interleaved_4wide(
                raw,
                &mut conv.weights,
                shape.channels,
                shape.conv_out,
                shape.kernel,
            );
            conv.bias.copy_from_slice(bias);
        }
        A2Conv1d::Grouped(conv) => {
            conv.update_weights(raw, bias);
        }
    }
    match &mut layer.conv_ch {
        Some(A2ConvCh::Ch3(conv)) => update_ch(conv, raw, bias),
        Some(A2ConvCh::Ch8(conv)) => update_ch(conv, raw, bias),
        None => {}
    }

    let mg = shape.mixin_groups.max(1) as usize;
    let mixin_in_pg = shape.condition / mg;
    let mixin_out_pg = shape.conv_out / mg;
    let mixin_raw = take(weights, pos, shape.conv_out * mixin_in_pg);
    if mg == 1 {
        transpose_dense_f32(
            mixin_raw,
            &mut layer.mixin_w,
            shape.condition,
            shape.conv_out,
        );
    } else {
        // Direct group-major [g][oc][ic] -> per-group col-major [g][ic][oc]
        // matching dynamic::build::load_per_layer_weights without allocation.
        for g in 0..mg {
            let group_base = g * mixin_out_pg * mixin_in_pg;
            for oc in 0..mixin_out_pg {
                let src_base = group_base + oc * mixin_in_pg;
                for ic in 0..mixin_in_pg {
                    layer.mixin_w[group_base + ic * mixin_out_pg + oc] = mixin_raw[src_base + ic];
                }
            }
        }
    }

    let lg = shape.l1x1_groups.max(1) as usize;
    let l1x1_in_pg = shape.bottleneck / lg;
    let l1x1_raw = take(weights, pos, shape.channels * l1x1_in_pg);
    if lg == 1 {
        transpose_dense_f32(
            l1x1_raw,
            &mut layer.l1x1_w,
            shape.bottleneck,
            shape.channels,
        );
    } else {
        // Grouped layer1x1 stores contiguous per-output-channel [oc][ic] rows.
        layer.l1x1_w.copy_from_slice(l1x1_raw);
    }
    layer
        .l1x1_b
        .copy_from_slice(take(weights, pos, shape.channels));

    if shape.head1x1_active {
        let h1_in = shape.head1x1_h1_in;
        let h1_out = shape.head_accum_size;
        let h1_groups = shape.bottleneck / h1_in;
        let h1_raw = take(weights, pos, h1_out * h1_in);
        if h1_groups == 1 {
            // Dense head1x1 keeps row-major `[out][in]` layout to match `head1x1_row`.
            layer.head1x1_w.copy_from_slice(h1_raw);
        } else {
            // Grouped head1x1 stores contiguous per-output-channel [oc][ic] rows.
            layer.head1x1_w.copy_from_slice(h1_raw);
        }
        layer.head1x1_b.copy_from_slice(take(weights, pos, h1_out));
    }

    for (idx, slot) in layer_film_slots_mut(layer).into_iter().enumerate() {
        if let Some(film) = slot {
            let film_ch = film_slot_channels(idx, shape);
            let g = film.config.groups;
            let w_count = if shape.condition > 1 {
                film_weight_count_generic(g, shape.condition, film_ch, film.config.shift)
            } else {
                film_weight_count(g, shape.condition, film_ch, film.config.shift)
            };
            let b_count = if shape.condition > 1 {
                film_bias_count_generic(film_ch, film.config.shift)
            } else {
                film_bias_count(film_ch, film.config.shift)
            };
            film.weights.copy_from_slice(take(weights, pos, w_count));
            let b_src = take(weights, pos, b_count);
            film.bias[..b_count].copy_from_slice(b_src);
            if b_count < film.bias.len() {
                film.bias[b_count..].fill(0.0);
            }
        }
    }
}

pub(super) fn validate_stream(weights: &[f32], expected: usize) -> Result<(), A2WeightUpdateError> {
    if weights.len() != expected {
        return Err(A2WeightUpdateError::WeightCountMismatch {
            expected,
            actual: weights.len(),
        });
    }
    if let Some(index) = weights.iter().position(|v| !v.is_finite()) {
        return Err(A2WeightUpdateError::NonFiniteWeight { index });
    }
    Ok(())
}

fn ch_valid<const CH: usize>(conv: &A2Conv1dCh<CH>, kernel: usize, dilation: usize) -> bool {
    let pad = CH.div_ceil(4) * 4;
    conv.kernel == kernel
        && conv.dilation == dilation
        && conv.weights.len() == kernel * pad * pad
        && conv.bias.len() == pad
}

fn update_ch<const CH: usize>(conv: &mut A2Conv1dCh<CH>, raw: &[f32], bias: &[f32]) {
    let pad = CH.div_ceil(4) * 4;
    conv.weights.fill(0.0);
    for out in 0..CH {
        for input in 0..CH {
            for tap in 0..conv.kernel {
                conv.weights[tap * pad * pad + input * pad + out] =
                    raw[(out * CH + input) * conv.kernel + tap];
            }
        }
    }
    conv.bias.fill(0.0);
    conv.bias[..CH].copy_from_slice(bias);
}

pub(super) fn take<'a>(weights: &'a [f32], pos: &mut usize, count: usize) -> &'a [f32] {
    let start = *pos;
    *pos += count;
    &weights[start..*pos]
}
