// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Versioned SPSC payload envelopes transferred from the control thread to the RT thread.

use crate::common::spsc::{GcItem, GcSink};
use crate::dsp::adaptive::SlimOverride;
use crate::dsp::cabsim::adapter::CabSimPair;
use crate::dsp::resampler::NamResampler;
use crate::dsp::resampling::StreamingResampleBuffer;
use crate::models::StaticModel;

/// Versioned envelope for a pre-built `NamResampler` transported over the
/// dedicated Main→RT SPSC channel (F-RB-004).
///
/// `generation` is the `requested_rate_generation` captured by the main thread
/// at build time. The RT drain installs the payload only when its generation
/// still matches the current request; stale envelopes are sent to the GC
/// cascade without unmuting the callback, so a rate renegotiation published
/// during a rebuild can never be silently lost.
#[non_exhaustive]
pub struct ResamplerSwapPayload {
    /// Request generation this resampler was built for.
    pub generation: u64,
    /// The freshly built resampler (owned; transferred to the RT side).
    pub resampler: Box<NamResampler>,
    /// Pre-allocated streaming adapter (strict cardinality) built for the target rate.
    pub stream: Box<StreamingResampleBuffer>,
}

impl ResamplerSwapPayload {
    /// Wraps a resampler and its streaming adapter, both built for `generation`.
    pub fn new(
        generation: u64,
        resampler: Box<NamResampler>,
        stream: Box<StreamingResampleBuffer>,
    ) -> Self {
        Self {
            generation,
            resampler,
            stream,
        }
    }
}

/// Versioned envelope for a pre-built `CabSimPair` (or bypass `None`) transported over the
/// dedicated Main→RT SPSC channel (F-RB-004).
#[non_exhaustive]
pub struct CabSimSwapPayload {
    /// Request generation this cabsim pair was built for (from `RtStatusFlags::requested_cabsim_generation`).
    pub generation: u64,
    /// Cabsim pair (Left and Right adapters) or `None` to bypass/clear cabsim.
    pub pair: Option<Box<CabSimPair>>,
}

impl CabSimSwapPayload {
    /// Wraps a built cab-sim pair (or `None` to bypass) for `generation`.
    pub fn new(generation: u64, pair: Option<Box<CabSimPair>>) -> Self {
        Self { generation, pair }
    }
}

/// Atomic stereo/mono bundle of slimmable WaveNet channel models transported
/// over the dedicated Main→RT SPSC channel (F-RB-005).
///
/// L and R are sliced, prewarmed, and pushed **together** in a single envelope
/// so the RT drain can perform an all-or-nothing swap: `active_model_l` and
/// `active_model_r` always belong to the same generation and channel count.
/// `r` is `None` for mono configurations. If the channel is full, neither
/// channel is delivered and the rebuild flag stays armed for a full retry.
#[non_exhaustive]
pub struct SlimModelPair {
    /// Slim rebuild generation this pair was built for (from
    /// `RtStatusFlags::requested_slimmable_generation`).
    pub generation: u64,
    /// Channel count the L/R models were sliced to.
    pub channels: usize,
    /// Left-channel model (`None` when retired/drained to GC).
    pub l: Option<Box<StaticModel>>,
    /// Right-channel model (`None` for mono configurations or when retired/drained to GC).
    pub r: Option<Box<StaticModel>>,
}

impl SlimModelPair {
    /// Bundles sliced L/R models for `generation`; pass `r = None` for mono configurations.
    pub fn new(
        generation: u64,
        channels: usize,
        l: Option<Box<StaticModel>>,
        r: Option<Box<StaticModel>>,
    ) -> Self {
        Self {
            generation,
            channels,
            l,
            r,
        }
    }
}

/// SPSC payload sent from the Host (CLI/UI) to the DSP Thread.
/// Aligned to 128 bytes to mitigate False Sharing.
///
/// `#[non_exhaustive]`: hosts must match unknown variants with a wildcard arm that
/// calls [`ParamPayload::discard_off_rt`], which routes any heap-owned content to the
/// GC cascade instead of dropping it on the audio thread.
#[repr(align(128))]
#[non_exhaustive]
pub enum ParamPayload {
    /// Injects the input gain as a linear multiplier.
    InputGain(f32),
    /// Injects the output gain as a linear multiplier.
    OutputGain(f32),
    /// Loads the decoded mathematical topology, also informing the thresholds
    /// expected by the model creator (resolved from input_level_dbu and loudness tags).
    /// The pointer ensures zero-allocation (no-heap) and deterministic initialization.
    LoadModel {
        /// The encapsulated model for neural inference (Left Channel)
        model_l: Option<Box<crate::models::StaticModel>>,
        /// The encapsulated model for neural inference (Right Channel)
        model_r: Option<Box<crate::models::StaticModel>>,
        /// Expected input gain adjustment as a linear multiplier.
        input_mult_adj: f32,
        /// Expected output gain adjustment as a linear multiplier.
        output_mult_adj: f32,
        /// Sample rate required by the model (usually 48000).
        sample_rate: u32,
    },
    /// Injects the Silence/Mono Gate settings.
    GateConfig(crate::dsp::gate::GateParams),
    /// Sets the manual slim override quality level.
    SlimOverride(SlimOverride),
    /// Sets the oversampling factor for the neural stage.
    SetOversample(crate::dsp::oversample::OversampleFactor),
}

impl ParamPayload {
    /// Retires the payload's heap-owned content through the off-RT GC cascade.
    ///
    /// Use this for variants a host does not recognize (`_ => payload.discard_off_rt(gc)`).
    /// Nothing is dropped on the calling thread: models are handed to `gc.retire`,
    /// and variants without heap content are plain scalars.
    pub fn discard_off_rt(self, gc: &mut GcSink<'_>) {
        match self {
            Self::LoadModel {
                model_l, model_r, ..
            } => {
                if let Some(model) = model_l {
                    gc.retire(GcItem::Model(model));
                }
                if let Some(model) = model_r {
                    gc.retire(GcItem::Model(model));
                }
            }
            Self::InputGain(_)
            | Self::OutputGain(_)
            | Self::GateConfig(_)
            | Self::SlimOverride(_)
            | Self::SetOversample(_) => {}
        }
    }
}

impl std::fmt::Debug for ResamplerSwapPayload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResamplerSwapPayload")
            .field("generation", &self.generation)
            .field("resampler", &self.resampler)
            .field("stream", &self.stream)
            .finish()
    }
}

impl std::fmt::Debug for CabSimSwapPayload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CabSimSwapPayload")
            .field("generation", &self.generation)
            .field("pair", &self.pair)
            .finish()
    }
}

impl std::fmt::Debug for SlimModelPair {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlimModelPair")
            .field("generation", &self.generation)
            .field("channels", &self.channels)
            .field("l", &self.l)
            .field("r", &self.r)
            .finish()
    }
}

impl std::fmt::Debug for ParamPayload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InputGain(v) => f.debug_tuple("InputGain").field(v).finish(),
            Self::OutputGain(v) => f.debug_tuple("OutputGain").field(v).finish(),
            Self::LoadModel {
                model_l,
                model_r,
                input_mult_adj,
                output_mult_adj,
                sample_rate,
            } => f
                .debug_struct("LoadModel")
                .field("model_l", &model_l.as_deref())
                .field("model_r", &model_r.as_deref())
                .field("input_mult_adj", input_mult_adj)
                .field("output_mult_adj", output_mult_adj)
                .field("sample_rate", sample_rate)
                .finish(),
            Self::GateConfig(cfg) => f.debug_tuple("GateConfig").field(cfg).finish(),
            Self::SlimOverride(ov) => f.debug_tuple("SlimOverride").field(ov).finish(),
            Self::SetOversample(factor) => f.debug_tuple("SetOversample").field(factor).finish(),
        }
    }
}
