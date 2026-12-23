// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Loading module for the NAM ecosystem.
//!
//! Contains parsers for .nam (JSON) and .namb (binary) formats.
//! The entire loading process occurs **outside** the RT thread to
//! avoid any unwanted allocation during audio processing.

/// Model construction: assembles `StaticModel` instances from parsed weight data.
pub mod build;
/// Architecture-specific model dispatcher: routes parsed weights to concrete model builders.
pub mod dispatcher;
/// Strongly-typed error definitions for model loading.
pub mod error;
/// Struct, constants, and Debug impl for `LoadedModelPair`.
pub mod loaded_model_pair;
/// Fluent [`ModelLoader`] builder with typed [`ChannelMode`] and [`PrewarmPolicy`].
pub mod model_loader;
/// `.nam` (JSON) format parser: schema validation, topology parsing, activation detection.
pub mod nam_json;
/// `.namb` (binary) format: header parsing, layout decoding, buffer-to-model construction.
pub mod namb;
/// `.namb` encoder: serializes `NamModelData` into the binary compact profile format.
pub mod namb_encoder;
/// Host-neutral metadata peek for `.nam`/`.namb` without materializing weights.
pub mod peek;
/// Sample-rate provenance resolution across nested model graphs.
pub(crate) mod sample_rate;
/// Weight matrix transposition utilities for interleaved memory layouts.
#[doc(hidden)]
pub mod transpose;
/// WAV impulse response parser and Linear model converter.
pub mod wav;

pub use build::{
    load_and_build_model, load_and_build_model_from_bytes, load_and_build_model_from_bytes_named,
    load_and_build_wav_ir, load_and_build_wav_ir_from_bytes,
    load_and_build_wav_ir_from_bytes_named,
};
pub use error::{LoadError, LoadFailure};
pub use loaded_model_pair::*;
pub use model_loader::{ChannelMode, ModelLoader, PrewarmPolicy};
pub use nam_json::JsonError;
pub use namb::NAMB_HEADER_LEN;
pub use namb::NambError;
pub use peek::{DEFAULT_METADATA_PEEK_BYTES, peek_metadata, peek_metadata_from_reader};
pub use wav::{WavError, WavIrData, parse_wav_ir, wav_ir_to_model_data};

#[cfg(test)]
#[path = "loader_malformed_test.rs"]
mod loader_malformed_test;

#[cfg(test)]
#[path = "loader_log_test.rs"]
mod loader_log_test;

#[cfg(test)]
#[path = "model_loader_test.rs"]
mod model_loader_test;

/// Controls loading behaviour and model initialization.
///
/// Produced by the main/UI thread and consumed by the loader before passing
/// the ready-to-render model pair to the RT thread. Prefer [`ModelLoader`] for
/// new code; `LoadOptions` configures the `load_and_build_model*` wrappers.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LoadOptions {
    /// Initial prewarm policy. [`PrewarmPolicy::SkipInitial`] skips the *initial*
    /// prewarm pass (fast preview / preset browsing). The model's persistent
    /// `prewarm_on_reset` flag is restored afterwards, so later `reset()` calls
    /// still stabilize normally (mirrors the C++ `ScopedPrewarmOnResetDefault`,
    /// `get_dsp.cpp:286-296`).
    pub prewarm: PrewarmPolicy,
}

impl LoadOptions {
    /// Creates a default `LoadOptions` configuration.
    pub const fn new() -> Self {
        Self {
            prewarm: PrewarmPolicy::Default,
        }
    }

    /// Configures explicit prewarm behavior.
    pub const fn with_prewarm(mut self, prewarm: PrewarmPolicy) -> Self {
        self.prewarm = prewarm;
        self
    }
}
