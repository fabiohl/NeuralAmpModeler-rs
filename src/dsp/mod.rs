// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Digital Signal Processing (DSP) module for generic operations
//! before and after the neural engine in NeuralAmpModeler-rs.
//!
//! ## Choosing a noise gate
//!
//! Three gate modules coexist. They differ in purpose, not only in algorithm:
//!
//! | Module | Main type | Role | Attenuates audio | Stereo handling | Pick it when |
//! |:------ |:--------- |:---- |:---------------- |:--------------- |:------------ |
//! | [`crate::dsp::gate`] | [`crate::dsp::gate::GateParams`] | Silence/mono detector (Schmitt trigger FSM) that selects processing modes | No | Per-stream state | You need the engine's mode-switch thresholds (`GateConfig` payload) |
//! | [`crate::dsp::musical_gate`] | [`crate::dsp::musical_gate::MusicalNoiseGate`] | Reference quadratic downward expander, bit-compatible with the NAM reference | Yes | Independent L/R | You must reproduce the reference NAM plugin behaviour |
//! | [`crate::dsp::noise_gate`] | [`crate::dsp::noise_gate::UnifiedNoiseGate`] | Configurable expander with three [`crate::dsp::noise_gate::NoiseGateMode`] personalities | Yes | Linked stereo (`ModernMusical`) | You want a modern gate with hysteresis, sidechain filtering or CPU-saving silence skipping |
//!
//! New integrations should start with [`crate::dsp::noise_gate::UnifiedNoiseGate`]; the other two
//! remain for compatibility and for the detector role.
//!

/// Adaptive compute mode: quality-tier hysteresis FSM for dynamic power scaling.
pub mod adaptive;
/// Cabinet simulator: impulse response convolution engine (mono/stereo, variable-length).
pub mod cabsim;
/// Input calibration and output level mode math for neural amp models.
pub mod calibration;
/// First-order `f64` DC blocker (transposed direct form II).
pub mod dc_blocker;
/// Noise gate: envelope-based gate with configurable hysteresis and fade curve.
pub mod gate;
/// Gate runtime state flags: per-sample clipping, gain applied, gate open/closed signaling.
pub mod gate_flags;
/// Output safety limiter: clamp, residual ADAA soft clip and true-peak look-ahead.
pub mod limiter;
/// Mirror buffer: zero-copy virtual-memory ring buffer with automatic GPU/DMA mirroring.
pub mod mirror_buf;
/// Reference-compatible musical noise gate (quadratic downward expander).
pub mod musical_gate;
/// Unified noise gate: modern log-domain expander, eco silence gate and legacy parity.
pub mod noise_gate;
/// Oversampling engine: 2× UPSAMPLE → PROCESS → 2× DOWNSAMPLE via half-band FIR stages.
pub mod oversample;
/// DSP processing pipeline: staged audio graph with input, inference, output, and telemetry.
pub mod pipeline;
/// Synchronous sample-rate converter with linear or sinc-based interpolation.
pub mod resampler;
/// Host-agnostic bounded streaming resample adapter with strict cardinality (F-PERF-002).
pub mod resampling;
/// Windowed-sinc kernel tables for high-quality FIR filter generation.
pub mod sinc_kernel;
/// Exponential parameter smoother: 1-pole IIR envelope for click-free parameter changes.
pub mod smoother;
/// Half-band FIR upsampling/downsampling stage with SIMD acceleration.
pub mod stage;
pub use stage::X2Stage;
/// RT-safe telemetry accumulator: peak/RMS/counter aggregates for the DSP monitoring loop.
pub mod telemetry;
/// Generic RT-safe DSP utilities: variable delay line and shared building blocks.
pub mod utils;
