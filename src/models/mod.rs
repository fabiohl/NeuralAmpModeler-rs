// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Neural Inference Architectures (Brain Engines) module for NeuralAmpModeler-rs.
//!
//! This module contains the acoustic brains of the program: neural networks that have learned how,
//! for example, a real amplifier or pedal distorts and colors a guitar sound.

/// A2 architecture (v0.6+): FiLM, gating, head1x1, bottleneck, multi-array cascades.
pub mod a2;
/// Slimmable model container: multi-size bundles with quality-threshold based dispatch.
pub mod container;
/// ConvNet feed-forward architecture.
pub mod convnet;
/// Linear FIR model: dot product of input history with learned weights + bias.
pub mod linear;
/// Linear FFT model: frequency-domain overlap-save FIR convolution kernel.
pub mod linear_fft;
/// LSTM recurrent architecture: configurable layers × hidden units, gate-level SIMD acceleration.
pub mod lstm;
/// Sequential chain composition: serial pipeline of independent DSP stages
/// with validated channel links, resolved expected sample rate (DEC-01), and
/// single-pass chain-wide stabilization.
pub mod sequential;
/// Slimmable channel-slicing dispatcher for WaveNet quality-tier transitions.
pub mod slimmable;
/// WaveNet dilated convolution architecture: Standard, Lite, Feather, Nano, Dynamic variants.
pub mod wavenet;

/// Typed errors for model construction, weight ingestion, and state (re)allocation.
mod error;
/// Sealed [`NamModel`] trait contract and shared prewarm/cost helpers.
mod model_trait;
/// NamModel trait implementation for StaticModel (dispatch methods).
mod nam_model;
/// Planar <-> interleaved boundary adapter (zero-allocation staging).
pub(crate) mod plane_adapter;
mod static_model;

pub use error::{ModelError, ModelGeometryError};
pub use model_trait::NamModel;
pub(crate) use model_trait::{drain_prewarm_until_complete, sealed};
pub use static_model::StaticModel;
pub(crate) use static_model::clone_condition_dsp;

#[cfg(test)]
#[path = "nam_model_measure_test.rs"]
mod nam_model_measure_test;

#[cfg(test)]
#[path = "multichannel_geometry_test.rs"]
mod multichannel_geometry_test;
