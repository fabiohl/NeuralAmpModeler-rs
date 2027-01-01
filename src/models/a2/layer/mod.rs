// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! A2 Layer — per-layer forward pass for the A2 WaveNet fast-path.
//!
//! Implements the sequence from `a2_fast.cpp:514`:
//! 1. Dilated causal Conv1D → 2. Input mixin (condition × mixin_w, no bias) →
//! 3. LeakyReLU(0.01) → 4. Head accumulator (assign layer 0, accumulate layers 1-22) →
//! 5. Layer1x1 residual `layer_in += l1x1_b + l1x1_w * z` (skipped on last layer).
//!
//! ## Source of truth
//! - `a2_fast.cpp:417-690` (`_layer_forward_k`)
//! - `NAM/wavenet/detail.h` (`Layer`)

mod conv_ch;
mod error;
mod single_frame;

pub use conv_ch::A2ConvCh;
pub use error::A2LayerError;
pub use single_frame::a2_layer_single_frame_scalar_ref;

use super::conv1d::A2Conv1d;
use super::conv1d_ch::A2Conv1dCh;
use super::film::FiLMLayer;
use crate::math::common::AlignedVec;

/// Single A2 WaveNet layer.
///
/// Holds the weights for: dilated conv (via `A2Conv1d`), input mixin (`Conv1x1 condition→CH`, no bias),
/// and layer1x1 (`Conv1x1 CH→CH`, with bias, col-major).
///
/// When `conv_ch` is `Some`, it holds f32 col-major-per-tap weights for the CH=3 or CH=8
/// optimized path. When `None`, the standard `A2Conv1d` (f32 interleaved) is used (fallback).
///
/// FiLM layers (8 insertion points) are `Some` only when the JSON config marks them `active: true`.
pub struct A2Layer {
    /// Dilated causal Conv1D (kernel ∈ {6, 15}). Standard (groups=1) or Grouped (groups>1).
    pub(crate) conv: A2Conv1d,
    /// CH-optimized conv (col-major-per-tap f32). `Some` when CH ∈ {3, 8}.
    pub(crate) conv_ch: Option<A2ConvCh>,
    /// Input mixin weights (cond_size=1: `CH` elements; cond_size>1: `CH × cond_size` row-major).
    /// For grouped mixin (groups>1): compact `[out_ch × in_per_group]` row-major; group
    /// membership is determined by output channel index.
    pub(crate) mixin_w: AlignedVec<f32>,
    /// Number of groups for the input mixin projection (C++ `groups_input_mixin`).
    /// Default: 1 (dense).
    pub(crate) mixin_groups: u32,
    /// Layer1x1 weights (groups=1: `bottleneck × channels` col-major `[bottleneck][out]`);
    /// groups>1: compact `[channels × in_per_group]` row-major per output channel.
    pub(crate) l1x1_w: AlignedVec<f32>,
    /// Layer1x1 bias (`CH` elements, f32). Bias is always dense (no grouping).
    pub(crate) l1x1_b: AlignedVec<f32>,
    /// Number of groups for the layer1x1 projection (C++ `layer1x1.groups`).
    /// Default: 1 (dense).
    pub(crate) l1x1_groups: u32,
    /// FiLM before dilated convolution — modulates `layer_in` new frames in history buffer.
    pub(crate) conv_pre_film: Option<FiLMLayer>,
    /// FiLM after dilated convolution — modulates `z_buf` before mixin.
    pub(crate) conv_post_film: Option<FiLMLayer>,
    /// FiLM before input mixin (same insertion point as `conv_post_film`).
    pub(crate) input_mixin_pre_film: Option<FiLMLayer>,
    /// FiLM after input mixin — modulates `z_buf` after mixin, before activation.
    pub(crate) input_mixin_post_film: Option<FiLMLayer>,
    /// FiLM before activation (same insertion point as `input_mixin_post_film`).
    pub(crate) activation_pre_film: Option<FiLMLayer>,
    /// FiLM after activation — modulates `z_buf` after LeakyReLU.
    pub(crate) activation_post_film: Option<FiLMLayer>,
    /// FiLM after layer 1x1 residual — modulates `layer_in` after l1x1 accumulation.
    pub(crate) layer1x1_post_film: Option<FiLMLayer>,
    /// FiLM after head 1x1 (reserved for future general A2 engine).
    pub(crate) head1x1_post_film: Option<FiLMLayer>,
    /// Whether the per-layer head1x1 projection (`bottleneck → channels`) is active.
    /// Mirrors C++ `Layer::_head1x1` (model.cpp:273-297).
    pub(crate) head1x1_active: bool,
    /// Head1x1 projection weights — `[head_accum_size][bottleneck]` row-major
    /// after transposition. Empty when `head1x1_active` is false.
    pub(crate) head1x1_w: AlignedVec<f32>,
    /// Head1x1 projection bias — `head_accum_size` elements.
    /// Empty when `head1x1_active` is false.
    pub(crate) head1x1_b: AlignedVec<f32>,
}

impl A2Layer {
    /// Returns the number of heap bytes owned by this A2 layer.
    ///
    /// Covers the dilated convolution (standard or grouped), the optional
    /// CH-specialized fast path, the input mixin, the 1×1 residual
    /// projection, the optional head 1×1 projection and every active FiLM
    /// modulation sub-layer.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        let films: usize = [
            self.conv_pre_film.as_ref(),
            self.conv_post_film.as_ref(),
            self.input_mixin_pre_film.as_ref(),
            self.input_mixin_post_film.as_ref(),
            self.activation_pre_film.as_ref(),
            self.activation_post_film.as_ref(),
            self.layer1x1_post_film.as_ref(),
            self.head1x1_post_film.as_ref(),
        ]
        .into_iter()
        .flatten()
        .map(|f| f.memory_bytes())
        .sum();
        self.conv.memory_bytes()
            + self.conv_ch.as_ref().map_or(0, |c| c.memory_bytes())
            + self.mixin_w.memory_bytes()
            + self.l1x1_w.memory_bytes()
            + self.l1x1_b.memory_bytes()
            + self.head1x1_w.memory_bytes()
            + self.head1x1_b.memory_bytes()
            + films
    }

    fn new_base(
        conv: A2Conv1d,
        conv_ch: Option<A2ConvCh>,
        mixin_w: AlignedVec<f32>,
        mixin_groups: u32,
        l1x1_w: AlignedVec<f32>,
        l1x1_b: AlignedVec<f32>,
        l1x1_groups: u32,
    ) -> Self {
        Self {
            conv,
            conv_ch,
            mixin_w,
            mixin_groups,
            l1x1_w,
            l1x1_b,
            l1x1_groups,
            conv_pre_film: None,
            conv_post_film: None,
            input_mixin_pre_film: None,
            input_mixin_post_film: None,
            activation_pre_film: None,
            activation_post_film: None,
            layer1x1_post_film: None,
            head1x1_post_film: None,
            head1x1_active: false,
            // Pre-allocated empty buffers for the optional 1x1 head projection.
            // Using `empty()` is infallible (zero heap allocation, zero capacity, dangling pointer)
            // and avoids panicking `.expect()` in model construction paths, adhering to the
            // resilience standard of MirroredBuffer. Head weights are populated when configured.
            head1x1_w: AlignedVec::empty(),
            head1x1_b: AlignedVec::empty(),
        }
    }

    /// The mixin has no bias in the A2 fast-path (cond_size=1, `Conv1x1 condition→CH`).
    pub fn new(
        conv: A2Conv1d,
        mixin_w: AlignedVec<f32>,
        l1x1_w: AlignedVec<f32>,
        l1x1_b: AlignedVec<f32>,
    ) -> Self {
        let ch = conv.out_ch();
        debug_assert_eq!(mixin_w.len(), ch);
        debug_assert_eq!(l1x1_w.len(), ch * ch);
        debug_assert_eq!(l1x1_b.len(), ch);
        Self::new_base(conv, None, mixin_w, 1, l1x1_w, l1x1_b, 1)
    }

    /// Creates a CH=3 layer with f32-native col-major-per-tap weights.
    pub fn new_with_ch3(
        conv: A2Conv1d,
        ch3_conv: A2Conv1dCh<3>,
        mixin_w: AlignedVec<f32>,
        l1x1_w: AlignedVec<f32>,
        l1x1_b: AlignedVec<f32>,
    ) -> Self {
        debug_assert_eq!(conv.out_ch(), 3);
        debug_assert_eq!(mixin_w.len(), 3);
        debug_assert_eq!(l1x1_w.len(), 9);
        debug_assert_eq!(l1x1_b.len(), 3);
        Self::new_base(
            conv,
            Some(A2ConvCh::Ch3(ch3_conv)),
            mixin_w,
            1,
            l1x1_w,
            l1x1_b,
            1,
        )
    }

    /// Creates a layer with CH=8 optimized weights.
    pub fn new_with_ch8(
        conv: A2Conv1d,
        ch8_conv: A2Conv1dCh<8>,
        mixin_w: AlignedVec<f32>,
        l1x1_w: AlignedVec<f32>,
        l1x1_b: AlignedVec<f32>,
    ) -> Self {
        debug_assert_eq!(conv.out_ch(), 8);
        debug_assert_eq!(mixin_w.len(), 8);
        debug_assert_eq!(l1x1_w.len(), 64);
        debug_assert_eq!(l1x1_b.len(), 8);
        Self::new_base(
            conv,
            Some(A2ConvCh::Ch8(ch8_conv)),
            mixin_w,
            1,
            l1x1_w,
            l1x1_b,
            1,
        )
    }

    /// Creates a layer with arbitrary l1x1 dimensions (bottleneck → channels).
    ///
    /// Used by the dynamic A2 engine where `l1x1_out_ch` (channels) may differ
    /// from `conv.out_ch()` (bottleneck). When gating/blending is active,
    /// `conv.out_ch()` is `2*bottleneck` but l1x1 operates on the post-gating
    /// bottleneck-wide output.
    ///
    /// `_condition_size` controls the mixin weight layout:
    /// `mixin_w` has `conv.out_ch() * (condition_size / mixin_groups)` elements
    /// for grouped mixin, or `conv.out_ch() * condition_size` when ungrouped,
    /// laid out as row-major `[output_channel][condition_index]`.
    pub fn new_dyn(
        conv: A2Conv1d,
        mixin_w: AlignedVec<f32>,
        l1x1_w: AlignedVec<f32>,
        l1x1_b: AlignedVec<f32>,
        l1x1_out_ch: usize,
        bottleneck: usize,
        condition_size: usize,
    ) -> Self {
        debug_assert_eq!(l1x1_b.len(), l1x1_out_ch);
        let conv_ch = if l1x1_out_ch == bottleneck && condition_size == 1 {
            A2ConvCh::try_from_conv(&conv)
        } else {
            None
        };
        Self::new_base(conv, conv_ch, mixin_w, 1, l1x1_w, l1x1_b, 1)
    }

    /// Channel count (bottleneck == channels in A2 fast-path).
    #[inline(always)]
    pub fn channels(&self) -> usize {
        self.conv.out_ch()
    }

    /// Number of groups for the dilated conv (1 = standard, >1 = grouped/depthwise).
    #[inline(always)]
    pub fn groups(&self) -> usize {
        self.conv.groups()
    }

    /// Returns true if the dilated conv is depthwise (groups == channels).
    #[inline(always)]
    pub fn is_depthwise(&self) -> bool {
        self.conv.is_depthwise()
    }

    /// Kernel size of this layer's dilated conv.
    #[inline(always)]
    pub fn kernel_size(&self) -> usize {
        self.conv.kernel_size()
    }

    /// Dilation factor of this layer.
    #[inline(always)]
    pub fn dilation(&self) -> usize {
        self.conv.dilation()
    }

    /// Returns the dilated causal Conv1D of this layer.
    #[inline(always)]
    pub fn conv(&self) -> &A2Conv1d {
        &self.conv
    }

    /// Returns the optional CH-optimized convolution wrapper (`CH ∈ {3, 8}`).
    #[inline(always)]
    pub fn conv_ch(&self) -> Option<&A2ConvCh> {
        self.conv_ch.as_ref()
    }

    /// Returns the input mixin weight slice.
    #[inline(always)]
    pub fn mixin_w(&self) -> &[f32] {
        &self.mixin_w
    }

    /// Returns the number of groups for the input mixin projection.
    #[inline(always)]
    pub fn mixin_groups(&self) -> u32 {
        self.mixin_groups
    }

    /// Returns the layer1x1 weight slice.
    #[inline(always)]
    pub fn l1x1_w(&self) -> &[f32] {
        &self.l1x1_w
    }

    /// Returns the layer1x1 bias slice.
    #[inline(always)]
    pub fn l1x1_b(&self) -> &[f32] {
        &self.l1x1_b
    }

    /// Returns the number of groups for the layer1x1 projection.
    #[inline(always)]
    pub fn l1x1_groups(&self) -> u32 {
        self.l1x1_groups
    }

    /// Returns the optional FiLM layer applied before dilated convolution.
    #[inline(always)]
    pub fn conv_pre_film(&self) -> Option<&FiLMLayer> {
        self.conv_pre_film.as_ref()
    }

    /// Returns the optional FiLM layer applied after dilated convolution.
    #[inline(always)]
    pub fn conv_post_film(&self) -> Option<&FiLMLayer> {
        self.conv_post_film.as_ref()
    }

    /// Returns the optional FiLM layer applied before input mixin.
    #[inline(always)]
    pub fn input_mixin_pre_film(&self) -> Option<&FiLMLayer> {
        self.input_mixin_pre_film.as_ref()
    }

    /// Returns the optional FiLM layer applied after input mixin.
    #[inline(always)]
    pub fn input_mixin_post_film(&self) -> Option<&FiLMLayer> {
        self.input_mixin_post_film.as_ref()
    }

    /// Returns the optional FiLM layer applied before activation.
    #[inline(always)]
    pub fn activation_pre_film(&self) -> Option<&FiLMLayer> {
        self.activation_pre_film.as_ref()
    }

    /// Returns the optional FiLM layer applied after activation.
    #[inline(always)]
    pub fn activation_post_film(&self) -> Option<&FiLMLayer> {
        self.activation_post_film.as_ref()
    }

    /// Returns the optional FiLM layer applied after layer1x1 residual.
    #[inline(always)]
    pub fn layer1x1_post_film(&self) -> Option<&FiLMLayer> {
        self.layer1x1_post_film.as_ref()
    }

    /// Returns the optional FiLM layer applied after head1x1 projection.
    #[inline(always)]
    pub fn head1x1_post_film(&self) -> Option<&FiLMLayer> {
        self.head1x1_post_film.as_ref()
    }

    /// Returns whether per-layer head1x1 projection is active.
    #[inline(always)]
    pub fn head1x1_active(&self) -> bool {
        self.head1x1_active
    }

    /// Returns the per-layer head1x1 weight slice.
    #[inline(always)]
    pub fn head1x1_w(&self) -> &[f32] {
        &self.head1x1_w
    }

    /// Returns the per-layer head1x1 bias slice.
    #[inline(always)]
    pub fn head1x1_b(&self) -> &[f32] {
        &self.head1x1_b
    }
}

#[cfg(test)]
#[path = "../layer_test.rs"]
mod tests;
