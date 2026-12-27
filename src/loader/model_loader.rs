// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Fluent model loader: one entry point for paths and in-memory bytes.
//!
//! [`ModelLoader`] replaces the positional `dual_mono: bool` / `prewarm: Option<bool>`
//! arguments of the `load_and_build_model*` family with typed policies
//! ([`ChannelMode`], [`PrewarmPolicy`]) and an explicit maximum buffer size.

use std::path::{Path, PathBuf};

use crate::common::diagnostics::SystemSnapshot;
use crate::dsp::oversample::OversampleFactor;
use crate::loader::{LoadError, LoadFailure, LoadOptions, LoadedModelPair, build};

/// Number of samples the loader pre-sizes scratch buffers for when no explicit
/// maximum is requested (the engine's maximum resampler block).
pub(crate) const DEFAULT_MAX_BUFFER_SIZE: usize = crate::dsp::pipeline::MAX_RESAMP_BUF;

/// Channel topology requested from the loader.
///
/// `Mono` instantiates only the left-channel model. `DualMono` additionally
/// instantiates an independent right-channel replica with disjoint internal
/// state. A coupled stereo model (`num_output_channels() > 1`) already produces
/// both outputs, so the loader never builds a redundant right replica for it,
/// regardless of the requested mode.
#[non_exhaustive]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
pub enum ChannelMode {
    /// Left channel only (`model_r` is `None`).
    #[default]
    Mono,
    /// Independent left and right replicas (`model_r` is `Some` for mono models).
    DualMono,
}

impl ChannelMode {
    /// Maps the legacy `dual_mono: bool` argument onto a [`ChannelMode`].
    pub(crate) const fn from_dual_mono(dual_mono: bool) -> Self {
        if dual_mono {
            Self::DualMono
        } else {
            Self::Mono
        }
    }
}

/// Initial prewarm policy applied while building each channel model.
///
/// Prewarm flushes receptive fields and recurrent state to steady state before
/// the first audio block. The model's persistent `prewarm_on_reset` flag is
/// restored afterwards in every variant, so host resets still stabilize.
#[non_exhaustive]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
pub enum PrewarmPolicy {
    /// Run the initial prewarm pass.
    #[default]
    Default,
    /// Skip the initial prewarm pass (fast preview / preset browsing).
    SkipInitial,
    /// Run the initial prewarm pass, pinned explicitly so that a future change to
    /// [`PrewarmPolicy::Default`] cannot alter callers that request it.
    Force,
}

impl BuildPlan {
    /// Builds a plan from the positional `dual_mono` and [`LoadOptions`] arguments.
    pub(crate) fn from_legacy(dual_mono: bool, options: LoadOptions) -> Self {
        Self {
            channel_mode: ChannelMode::from_dual_mono(dual_mono),
            prewarm: options.prewarm,
            max_buffer_size: DEFAULT_MAX_BUFFER_SIZE,
        }
    }
}

/// Source bytes or path consumed by [`ModelLoader::load`].
#[derive(Debug, Clone, PartialEq, Eq)]
enum Source<'a> {
    Path(PathBuf),
    Bytes { bytes: &'a [u8], label: &'a str },
}

/// Off-RT build configuration resolved from a [`ModelLoader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BuildPlan {
    pub(crate) channel_mode: ChannelMode,
    pub(crate) prewarm: PrewarmPolicy,
    pub(crate) max_buffer_size: usize,
}

/// Fluent builder that loads a `.nam`, `.namb` or `.wav` model into a [`LoadedModelPair`].
///
/// Construct with [`ModelLoader::from_path`], [`ModelLoader::from_bytes`] or
/// [`ModelLoader::from_bytes_named`], chain the policies, then call
/// [`ModelLoader::load`] (or [`ModelLoader::load_with_system_capture`]).
///
/// # Examples
///
/// ```
/// use neural_amp_modeler_rs::prelude::*;
///
/// let sys = SystemSnapshot::capture();
/// let json = br#"{"version":"0.7.0","architecture":"Linear",
///     "config":{"receptive_field":1,"bias":false},"weights":[1.0]}"#;
///
/// let pair = ModelLoader::from_bytes_named(json, "unit.nam")
///     .channel_mode(ChannelMode::Mono)
///     .prewarm(PrewarmPolicy::SkipInitial)
///     .max_buffer_size(512)
///     .load(&sys)?;
///
/// assert!(pair.mono().is_some());
/// assert!(pair.model_r.is_none());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
#[must_use = "a ModelLoader does nothing until `load` is called"]
pub struct ModelLoader<'a> {
    source: Source<'a>,
    channel_mode: ChannelMode,
    prewarm: PrewarmPolicy,
    max_buffer_size: usize,
}

impl<'a> ModelLoader<'a> {
    /// Creates a loader for a model file on disk; the format is chosen by extension.
    pub fn from_path(path: impl AsRef<Path>) -> Self {
        Self::with_source(Source::Path(path.as_ref().to_path_buf()))
    }

    /// Creates a loader for in-memory bytes labelled `"<memory>"`.
    ///
    /// The format is detected from the content (`RIFF`/`WAVE`, `BMAN`/`NAMB`, otherwise JSON).
    pub fn from_bytes(bytes: &'a [u8]) -> Self {
        Self::with_source(Source::Bytes {
            bytes,
            label: "<memory>",
        })
    }

    /// Creates a loader for in-memory bytes with a descriptive source label.
    ///
    /// The label drives format detection (`.wav`, `.namb`) and appears in diagnostics.
    pub fn from_bytes_named(bytes: &'a [u8], label: &'a str) -> Self {
        Self::with_source(Source::Bytes { bytes, label })
    }

    fn with_source(source: Source<'a>) -> Self {
        Self {
            source,
            channel_mode: ChannelMode::default(),
            prewarm: PrewarmPolicy::default(),
            max_buffer_size: DEFAULT_MAX_BUFFER_SIZE,
        }
    }

    /// Selects the channel topology (default: [`ChannelMode::Mono`]).
    pub fn channel_mode(mut self, mode: ChannelMode) -> Self {
        self.channel_mode = mode;
        self
    }

    /// Selects the initial prewarm policy (default: [`PrewarmPolicy::Default`]).
    pub fn prewarm(mut self, policy: PrewarmPolicy) -> Self {
        self.prewarm = policy;
        self
    }

    /// Sets the native-rate sample capacity pre-allocated for each channel model.
    ///
    /// Values below `1` are clamped to `1`. Defaults to the engine's maximum
    /// resampler block.
    pub fn max_buffer_size(mut self, samples: usize) -> Self {
        self.max_buffer_size = samples.max(1);
        self
    }

    /// Sets the capacity from a host block size and an oversampling factor.
    ///
    /// The model runs at `factor` times the host block rate, so its capacity is
    /// `host_block * factor.multiplier()`. Use this instead of
    /// [`ModelLoader::max_buffer_size`] when the pipeline oversamples.
    pub fn max_buffer_size_for(self, factor: OversampleFactor, host_block: usize) -> Self {
        self.max_buffer_size(host_block.max(1).saturating_mul(factor.multiplier()))
    }

    /// Loads and builds the model pair, reading diagnostics context from `sys`.
    pub fn load(self, sys: &SystemSnapshot) -> Result<LoadedModelPair, LoadError> {
        self.load_detailed(sys).map_err(LoadError::from)
    }

    /// Loads and builds the model pair, keeping the typed cause of a failure.
    ///
    /// Same inputs, same work, same logs and same legacy classification as
    /// [`ModelLoader::load`]: the only difference is that the returned
    /// [`LoadFailure`] also exposes the [`JsonError`](crate::loader::JsonError) or
    /// [`ModelError`](crate::models::ModelError) that the legacy [`LoadError`]
    /// variant does not carry.
    pub fn load_detailed(self, sys: &SystemSnapshot) -> Result<LoadedModelPair, LoadFailure> {
        let plan = BuildPlan {
            channel_mode: self.channel_mode,
            prewarm: self.prewarm,
            max_buffer_size: self.max_buffer_size,
        };
        match self.source {
            Source::Path(path) => build::load_model_path(&path, sys, plan),
            Source::Bytes { bytes, label } => build::load_model_bytes(bytes, label, sys, plan),
        }
    }

    /// Captures the host snapshot and loads the model pair.
    pub fn load_with_system_capture(self) -> Result<LoadedModelPair, LoadError> {
        self.load(&SystemSnapshot::capture())
    }

    /// Captures the host snapshot and loads the model pair, keeping the typed cause of a failure.
    pub fn load_detailed_with_system_capture(self) -> Result<LoadedModelPair, LoadFailure> {
        self.load_detailed(&SystemSnapshot::capture())
    }
}
