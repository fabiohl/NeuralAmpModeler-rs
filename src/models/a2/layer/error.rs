// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Typed rejection errors for single-frame A2 layer execution.

use crate::math::common::InstructionSet;

/// Rejection reasons for [`A2Layer::try_process_single_frame`](super::A2Layer::try_process_single_frame).
///
/// Every variant names one precondition that must hold before the layer is
/// allowed to touch `z_buf`, `head_accum`, `layer_in_out` or the `unsafe`
/// convolution kernel. The error carries no owned data, so building it never
/// allocates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum A2LayerError {
    /// `in_ch` or `out_ch` is zero.
    #[error("A2 layer channels must be positive (in_ch={in_ch}, out_ch={out_ch})")]
    EmptyChannels {
        /// Number of input channels.
        in_ch: usize,
        /// Number of output channels.
        out_ch: usize,
    },
    /// The kernel size is zero or above the tap-pointer ceiling.
    #[error("A2 layer kernel size {kernel} is unsupported (must be in 1..={max})")]
    UnsupportedKernel {
        /// Requested kernel size.
        kernel: usize,
        /// Largest kernel the SIMD tap-pointer array supports.
        max: usize,
    },
    /// `frame_idx` is smaller than the causal receptive field of the layer.
    #[error(
        "A2 layer frame index {frame_idx} is below the dilated lookback {lookback} \
         ((kernel-1)*dilation)"
    )]
    FrameBeforeReceptiveField {
        /// Absolute frame index handed to the dilated conv.
        frame_idx: usize,
        /// Required causal lookback.
        lookback: usize,
    },
    /// `layer_history` cannot cover the taps and the current frame.
    #[error(
        "A2 layer history length {len} is too short for frame {frame_idx} (needs {required} f32s)"
    )]
    HistoryTooShort {
        /// Actual history length.
        len: usize,
        /// Required length: `(frame_idx+1) * in_ch`.
        required: usize,
        /// Absolute frame index handed to the dilated conv.
        frame_idx: usize,
    },
    /// `z_buf` is narrower than the layer output.
    #[error("A2 layer output scratch length {len} is smaller than out_ch {out_ch}")]
    OutputScratchTooSmall {
        /// Actual scratch length.
        len: usize,
        /// Required length.
        out_ch: usize,
    },
    /// `layer_in_out` is narrower than the layer output.
    #[error("A2 layer residual buffer length {len} is smaller than out_ch {out_ch}")]
    ResidualBufferTooSmall {
        /// Actual residual buffer length.
        len: usize,
        /// Required length.
        out_ch: usize,
    },
    /// `head_accum` does not cover the requested head column.
    #[error(
        "A2 layer head accumulator length {len} is too short for column {head_col} \
         (needs {required} f32s)"
    )]
    HeadAccumTooShort {
        /// Actual head accumulator length.
        len: usize,
        /// Head column index.
        head_col: usize,
        /// Required length: `(head_col+1) * out_ch`.
        required: usize,
    },
    /// The input mixin weights do not cover every output channel.
    #[error("A2 layer mixin weights length {len} is smaller than out_ch {out_ch}")]
    MixinWeightsTooShort {
        /// Actual mixin weight length.
        len: usize,
        /// Required length.
        out_ch: usize,
    },
    /// The input mixin width differs from `out_ch`, which means the layer was
    /// built for a condition width the scalar-`input_cond` helper cannot supply.
    #[error(
        "A2 layer mixin width {len} does not match out_ch {out_ch} \
         (condition width > 1 is unsupported by the single-frame helper)"
    )]
    MixinWidthMismatch {
        /// Actual mixin weight length.
        len: usize,
        /// Convolution output width.
        out_ch: usize,
    },
    /// The standard conv weights are inconsistent with the declared geometry.
    #[error("A2 conv weights length {len} is smaller than the SIMD-padded geometry {required}")]
    ConvWeightsTooShort {
        /// Actual weight length.
        len: usize,
        /// Required SIMD-padded length.
        required: usize,
    },
    /// The standard conv weight layout uses an interleave width other than 4/8/16.
    #[error("A2 conv interleave width {width} is unsupported (must be 4, 8 or 16)")]
    UnsupportedInterleaveWidth {
        /// Declared interleave width.
        width: usize,
    },
    /// The standard conv failed the canonical `Conv1dDyn::is_sound` gate.
    #[error("A2 conv failed the canonical Conv1dDyn soundness check")]
    ConvUnsound,
    /// The grouped conv failed its canonical soundness gate, including the
    /// cross-check of its stored derived layout fields.
    #[error("A2 grouped conv failed its canonical soundness check")]
    GroupedUnsound,
    /// The conv bias is narrower than the layer output.
    #[error("A2 conv bias length {len} is smaller than out_ch {out_ch}")]
    ConvBiasTooShort {
        /// Actual bias length.
        len: usize,
        /// Required length.
        out_ch: usize,
    },
    /// The grouped conv geometry is not a valid group partition.
    #[error(
        "A2 grouped conv topology is invalid (groups={groups}, in_ch={in_ch}, out_ch={out_ch})"
    )]
    InvalidGroupedTopology {
        /// Declared group count.
        groups: usize,
        /// Number of input channels.
        in_ch: usize,
        /// Number of output channels.
        out_ch: usize,
    },
    /// The grouped conv weights do not cover the declared grouped layout (and
    /// depthwise SoA tail, when applicable).
    #[error(
        "A2 grouped conv weights length {len} is smaller than the grouped-padded geometry {required}"
    )]
    GroupedWeightsTooShort {
        /// Actual weight length.
        len: usize,
        /// Required grouped-padded length.
        required: usize,
    },
    /// The layer has an active FiLM modulation slot, which the dense single-frame helper does not execute.
    #[error("A2 layer single-frame helper does not support active FiLM modulation")]
    FilmActive,
    /// A checked size or index computation overflowed `usize`.
    #[error("A2 layer size or index arithmetic overflowed usize")]
    SizeOverflow,
    /// The residual (layer1x1) weights do not cover the dense `out_ch × out_ch` layout.
    #[error("A2 layer1x1 weights length {len} is smaller than out_ch² {required}")]
    ResidualWeightsTooShort {
        /// Actual residual weight length.
        len: usize,
        /// Required length.
        required: usize,
    },
    /// The residual (layer1x1) bias width differs from the layer output width.
    #[error("A2 layer1x1 bias width {residual} does not match out_ch {out_ch}")]
    ResidualWidthMismatch {
        /// Declared residual width (`l1x1_out_ch`).
        residual: usize,
        /// Convolution output width.
        out_ch: usize,
    },
    /// The per-layer head1x1 projection is active; the helper does not implement
    /// projected head widths (D-05 option A).
    #[error("A2 layer has an active head1x1 projection, unsupported by the single-frame helper")]
    HeadProjectionActive,
    /// The input mixin is grouped; the helper only implements the dense layout.
    #[error("A2 layer input mixin groups {groups} are unsupported (only 1 is implemented)")]
    UnsupportedMixinGroups {
        /// Declared mixin group count.
        groups: u32,
    },
    /// The layer1x1 residual is grouped; the helper only implements the dense layout.
    #[error("A2 layer1x1 groups {groups} are unsupported (only 1 is implemented)")]
    UnsupportedResidualGroups {
        /// Declared layer1x1 group count.
        groups: u32,
    },
    /// The requested SIMD backend is not available on the host.
    #[error(
        "A2 layer cannot run on {requested:?}: host exposes {available:?} \
         (ISA must be proven before the kernel)"
    )]
    UnsupportedInstructionSet {
        /// Backend selected by the generic `M` parameter.
        requested: InstructionSet,
        /// Backend guaranteed by the crate's dispatch layer for this host.
        available: InstructionSet,
    },
}
