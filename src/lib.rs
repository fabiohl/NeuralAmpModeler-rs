// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
#![cfg_attr(docsrs, feature(doc_cfg))]
#![warn(missing_docs)]
// Every `unsafe` block must carry a `// SAFETY:` justification (enforced by clippy::undocumented_unsafe_blocks).
#![warn(clippy::undocumented_unsafe_blocks)]
// Every `pub unsafe fn` must document its caller safety contract (`# Safety`).
#![warn(clippy::missing_safety_doc)]
// Rustdoc resolves intra-doc links in a module's inner docs against the parent
// module scope on the stable toolchain, but against the module's own scope on
// nightly (docs.rs). A short label that references an imported item therefore
// needs an explicit target to resolve on stable, while the same target is
// flagged as redundant on nightly. Keep a single source that is warning-free on
// both toolchains by allowing the nightly-only redundancy lint; explicit
// targets remain so stable documentation keeps resolving these links.
#![allow(rustdoc::redundant_explicit_links)]
//! # NeuralAmpModeler-rs
//!
//! `NeuralAmpModeler-rs` is a pure-Rust, zero-allocation real-time neural
//! inference DSP engine that runs **2.45× faster (geometric mean) than pinned
//! C++ `NAMCore v0.6.2` across 23/23 matched topologies** (up to **4.62×**,
//! with C++ faster on none) while preserving **110–150 dB dual-oracle
//! numerical parity** and **0 ULP cross-platform bitwise identity**. It loads,
//! builds, and executes [Neural Amp Modeler (NAM)](https://www.neuralampmodeler.com/)
//! models — WaveNet (A1/A2), LSTM, ConvNet, Linear, and Sequential — together
//! with speaker-cabinet impulse-response convolution, multi-rate sinc
//! resampling, and half-band / SRI polyphase anti-aliasing oversampling.
//!
//! The engine is host-agnostic: its public API is decoupled from any plugin
//! wrapper or audio server. Its real-time audio processing paths guarantee
//! zero heap allocation, zero RT-thread `drop_glue`, zero mutex locks, and
//! zero blocking system calls, while model loading, construction, swap
//! preparation, and disposal run off the real-time thread.
//!
//! ## Feature highlights
//!
//! * **Strict zero-allocation real-time safety** — deterministic audio
//!   callbacks with zero heap drops, locks, or blocking syscalls, audited via
//!   a counting allocator, Loom, and strict-provenance Miri checks (`147 µs`
//!   p99.9 latency under contention vs. `1,330 µs` deadline). Parameter and
//!   model hot-swaps travel through lock-free SPSC channels backed by a
//!   three-tier garbage-collection cascade.
//! * **2.45× faster than C++ NAMCore (23/23 targets won)** — mandatory
//!   AVX2/FMA/BMI2 vectorization on `x86_64` (`x86-64-v3`) and native NEON on
//!   `aarch64`, with hand-written SIMD kernels, stage-major FiLM block
//!   batching, pre-transposed tap-major/gate-major layouts, virtual-memory
//!   `MirroredBuffer` delay lines, and zero-vtable compile-time dispatch.
//! * **Dual-oracle numerical parity** — validated against canonical C++ NAMCore
//!   and a double-precision `f64` oracle (`110.0–150.3 dB` SNR, `23/35` also
//!   `f64`-anchored, `0 ULP` cross-platform bitwise identity); per-model
//!   baselines are pinned in
//!   [`docs/quality-contract_x86_zen3_laptop.json`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/quality-contract_x86_zen3_laptop.json).
//! * **Complete native DSP stack & beyond-standard control** — 64-tap
//!   polyphase FIR sinc resampler (**2–4× faster** than upstream C++ Lanczos),
//!   uncapped UPOLS FFT cabinet convolution, half-band & SRI polyphase
//!   oversampling, allocation-free runtime A2 weight updates, host-precomputed
//!   FiLM modulation, and `< 1 ms` `.namb` v2 binary loading, with no external
//!   audio crates.
//!
//! ## API tiers
//!
//! The public surface is split in two tiers so that application code can stay
//! small while real-time plumbing remains available for advanced hosts:
//!
//! * **Tier 1 — application API (`prelude`)**: model loading
//!   ([`ModelLoader`], [`ChannelMode`], [`PrewarmPolicy`], [`loader::LoadedModelPair`]),
//!   diagnostics ([`SystemSnapshot`], [`DiagnosticBundle`], [`NamErrorCode`]),
//!   cabinet simulation ([`CabSimPair`], [`CabSimLoadedIr`]), oversampling and
//!   gates. Import it with `use neural_amp_modeler_rs::prelude::*;`. These items
//!   follow SemVer for the whole major series.
//! * **Tier 2 — advanced RT/host plumbing**: lock-free SPSC payloads and GC
//!   ([`common::spsc`]), RT status flags, DSP pipeline contexts
//!   ([`dsp::pipeline`]), and the individual DSP stages. Reach them through their
//!   qualified module paths. They are intended for hosts that own the audio thread
//!   and must follow the real-time contract documented in each module.
//!
//! ## Quick start
//!
//! > **Which version?** Check the published crate on crates.io; this repository
//! > may carry a version that is not published yet. If so, depend on the
//! > repository by path or git revision instead of crates.io.
//!
//! Add the crate to `Cargo.toml`. The published package is
//! `NeuralAmpModeler-rs`, but the imported library name is
//! `neural_amp_modeler_rs`:
//!
//! ```toml
//! [dependencies]
//! NeuralAmpModeler-rs = "5.0"
//! ```
//!
//! On `x86_64`, the crate requires the `x86-64-v3` feature set at compile time.
//! Cargo does not propagate target flags to dependencies, so add this to your
//! `.cargo/config.toml` (aarch64/NEON needs no flags):
//!
//! ```toml
//! [target.'cfg(target_arch = "x86_64")']
//! rustflags = ["-Ctarget-cpu=x86-64-v3"]
//! ```
//!
//! For test harnesses, audio generators, and perceptual fidelity tooling:
//!
//! ```toml
//! [dependencies]
//! NeuralAmpModeler-rs = { version = "5.0", features = ["testing"] }
//! ```
//!
//! ```no_run
//! use neural_amp_modeler_rs::prelude::*;
//!
//! fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     // 1. Load a `.nam` (JSON) or `.namb` (binary) model in mono.
//!     let mut model_pair = ModelLoader::from_path("path/to/model.nam")
//!         .channel_mode(ChannelMode::Mono)
//!         .load_with_system_capture()?;
//!
//!     // 2. Process an audio block on the real-time thread (zero allocations, zero locks).
//!     let input_buffer = [0.0_f32; 64];
//!     let mut output_buffer = [0.0_f32; 64];
//!     if let Some(model) = model_pair.left_mut() {
//!         model.process(&input_buffer, &mut output_buffer);
//!     }
//!
//!     Ok(())
//! }
//! ```
//!
//! Model files are distributed by the community (see the official
//! Neural Amp Modeler site and TONE3000). To run the engine without any file
//! on disk, the crate ships a fully in-memory
//! [`synthetic_model`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/examples/synthetic_model.rs)
//! example (`cargo run --example synthetic_model`) that builds a deterministic
//! LSTM model through the public API.
//!
//! ## Feature flags
//!
//! | Feature              | Default     | Description                                                                                                                                               |
//! |:-------------------- |:----------- |:--------------------------------------------------------------------------------------------------------------------------------------------------------- |
//! | `heap-audit`         | Disabled    | Real-time allocation tracking via a counting allocator to enforce zero-heap invariants.                                                                   |
//! | `testing`            | Disabled    | Off-RT test utilities, signal generators, synthetic fixtures, and perceptual fidelity oracles.                                                            |
//! | `fft-radix4-planner` | Disabled    | Radix-4 DIT FFT execution planning routines and benchmarks.                                                                                               |
//! | `rt-hardening`       | Disabled    | Opt-in real-time host hardening (Linux: THP, `mlockall`, `SCHED_FIFO`, affinity; macOS: QoS, time constraint, `mlock_region`, Audio Workgroups; DAZ/FTZ; compile-time no-op on Windows). |
//! | `avx512`             | Disabled    | **Experimental, opt-in, x86_64-only.** AVX-512 kernels and dispatch for research and cross-ISA validation; never part of the default build. On non-x86_64 targets (e.g. aarch64) the feature compiles to a no-op and `build.rs` never emits the `nam_avx512` cfg.                                                        |
//!
//! ## Module map
//!
//! | Module         | Purpose                                                                                |
//! |:-------------- |:-------------------------------------------------------------------------------------- |
//! | [`loader`]     | `.nam` (JSON) and `.namb` (binary) model parsing and construction.                     |
//! | [`math`]       | SIMD math primitives, activation approximations, GEMV/FFT kernels.                     |
//! | [`models`]     | Neural network architectures and [`StaticModel`](crate::models::StaticModel) dispatch. |
//! | [`dsp`]        | Resampler, noise gate, oversampling, and cabinet simulation.                           |
//! | [`common`]     | Telemetry, diagnostics, panic hooks, and lock-free SPSC channels.                      |
//! | [`prelude`]    | Convenience re-exports for the common inference and DSP pipeline.                      |
//! | `testing`      | Off-RT test utilities and perceptual metrics (feature `testing`).                      |
//! | `rt_hardening` | Real-time host hardening (feature `rt-hardening`, Linux and macOS).                    |
//!
//! ## Platform support
//!
//! Ubuntu Linux `x86_64` (`x86-64-v3`) is the primary reference platform, with
//! production support on `x86_64-unknown-linux-gnu`, `aarch64-apple-darwin`,
//! and `aarch64-unknown-linux-gnu`. Windows 11 (`x86_64-pc-windows-msvc` with
//! `x86-64-v3` and `aarch64-pc-windows-msvc` with native `NEON` and ARMv8.1
//! LSE atomics) has **Experimental Verifiable** support (`rt-hardening` is a
//! Linux/macOS-only feature and compiles as a no-op on Windows). Unsupported
//! architectures are rejected at compile time via `compile_error!`. When
//! building documentation locally (with `.cargo/config.toml` configured for
//! `x86-64-v3`), run
//! `cargo doc --lib --no-deps --features testing,heap-audit,fft-radix4-planner,rt-hardening,avx512`
//! (prefix with `DOCS_RS=1` if building on `x86_64` without `-Ctarget-cpu=x86-64-v3`).
//!
//! ## Further documentation
//!
//! * [Architecture and SIMD kernels](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/architecture.md)
//! * [Audio fidelity map and quality modes](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/audio_fidelity_map.md)
//! * [Benchmarks and regression envelopes](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/benchmarks.md)
//! * [Testing and verification policies](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/testing.md)

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
compile_error!("NeuralAmpModeler-rs requires the x86_64 or aarch64 architecture");

#[cfg(all(target_arch = "aarch64", not(any(doc, target_feature = "neon"))))]
compile_error!("NeuralAmpModeler-rs requires NEON on aarch64");

#[cfg(all(
    target_arch = "x86_64",
    not(any(
        doc,
        all(
            target_feature = "avx",
            target_feature = "avx2",
            target_feature = "bmi1",
            target_feature = "bmi2",
            target_feature = "f16c",
            target_feature = "fma",
            target_feature = "lzcnt",
            target_feature = "movbe"
        )
    ))
))]
compile_error!(
    "NeuralAmpModeler-rs requires full x86-64-v3 target support \
     (avx, avx2, bmi1, bmi2, f16c, fma, lzcnt, movbe). \
     Compile with RUSTFLAGS=\"-Ctarget-cpu=x86-64-v3\""
);

/// Architecture-neutral SIMD intrinsic surface (x86_64 native, aarch64 NEON).
/// Public (hidden) under `testing` so integration tests and benches can build
/// `__m256` values for the crate's SIMD functions on either architecture.
#[cfg(feature = "testing")]
#[doc(hidden)]
pub mod arch;
#[cfg(not(feature = "testing"))]
mod arch;

/// Host-agnostic infrastructure: diagnostics, SPSC protocol, alloc audit, panic hooks.
pub mod common;

// API Surface Policy:
// Only deliberately chosen types are re-exported at the crate root. Internal
// infrastructure (SPSC protocol, RT status flags, alloc-audit) is
// accessible via its qualified path (neural_amp_modeler_rs::common::spsc::*).
// Do NOT add glob re-exports (pub use common::*) to this file.

/// Diagnostic and system support reporting for host applications.
pub use common::diagnostics::{DiagnosticBundle, SystemSnapshot};
/// Zero-allocation panic dump hook facility for crash reporting.
pub use common::panic_hook::install_panic_hook;
/// Global processing parameters and configuration mode enums.
pub use common::params::{
    ActivationPrecision, AdaptiveComputeMode, ProcessingParams, RtProcessingParams, SlimOverride,
};

/// Digital Signal Processing engine: oversampling, gate, resampler, cab-sim, pipelines.
pub mod dsp;
/// Model loader: parser and builder for `.nam` (JSON) and `.namb` (binary) formats.
pub mod loader;
/// Diagnostic code catalogue shared by every fallible API (Tier 1).
pub use common::diagnostics::NamErrorCode;
/// Stereo cab-sim pair and its IR loader (Tier 1).
pub use dsp::cabsim::adapter::{CabSimPair, CabSimPairError};
pub use dsp::cabsim::loader::CabSimLoadedIr;
/// Fluent model loader and its typed channel and prewarm policies (Tier 1).
pub use loader::{ChannelMode, ModelLoader, PrewarmPolicy};
/// Strongly-typed errors returned by model loading operations.
pub use loader::{LoadError, LoadFailure};
/// Typed model construction and geometry errors (Tier 1).
pub use models::{ModelError, ModelGeometryError};
/// Mathematical primitives: SIMD kernels, activations, GEMM, FFT, DSP utilities.
pub mod math;
/// Neural network architectures (WaveNet A1/A2, LSTM, ConvNet, Linear) and runtime dispatch.
pub mod models;
/// Opt-in real-time host hardening (Linux and macOS, never default).
#[cfg(all(
    feature = "rt-hardening",
    any(target_os = "linux", target_os = "macos")
))]
#[cfg_attr(
    docsrs,
    doc(cfg(all(
        feature = "rt-hardening",
        any(target_os = "linux", target_os = "macos")
    )))
)]
pub mod rt_hardening;

/// Convenience re-exports for the common inference and DSP pipeline (Tier 1).
///
/// Host applications can `use neural_amp_modeler_rs::prelude::*;` to bring the
/// core inference and signal processing types into scope without deep paths:
///
/// - **Diagnostics & Telemetry**: [`crate::SystemSnapshot`], [`crate::DiagnosticBundle`], [`crate::install_panic_hook`], [`crate::common::diagnostics::NamErrorCode`], [`crate::common::diagnostics::NamDiagnostic`], [`crate::common::diagnostics::ModelInfo`]
/// - **Processing Parameters**: [`crate::ActivationPrecision`], [`crate::ProcessingParams`], [`crate::RtProcessingParams`], [`crate::AdaptiveComputeMode`], [`crate::SlimOverride`], [`crate::dsp::adaptive::AdaptiveCompute`]
/// - **Model Loading & Errors**: [`crate::loader::ModelLoader`], [`crate::loader::ChannelMode`], [`crate::loader::PrewarmPolicy`], [`crate::loader::LoadOptions`], [`crate::loader::LoadError`], [`crate::loader::LoadFailure`], [`crate::loader::NambError`], [`crate::loader::JsonError`], [`crate::loader::LoadedModelPair`], [`crate::loader::load_and_build_model`], [`crate::loader::load_and_build_model_from_bytes`], [`crate::loader::load_and_build_model_from_bytes_named`]
/// - **Neural Models**: [`crate::models::NamModel`], [`crate::models::StaticModel`], [`crate::models::ModelError`], [`crate::models::ModelGeometryError`]
/// - **Noise Gate**: [`crate::dsp::gate::GateParams`], [`crate::dsp::gate::GateParamsBuilder`], [`crate::dsp::noise_gate::UnifiedNoiseGate`], [`crate::dsp::noise_gate::NoiseGateMode`], [`crate::dsp::musical_gate::MusicalNoiseGate`]
/// - **Cabinet Simulation**: [`crate::dsp::cabsim::adapter::CabSimAdapter`], [`crate::dsp::cabsim::adapter::CabSimPair`], [`crate::dsp::cabsim::adapter::CabSimPairError`], [`crate::dsp::cabsim::conv::ConvEngine`], [`crate::dsp::cabsim::level_policy::IrLevelPolicy`], [`crate::dsp::cabsim::loader::CabSimLoadedIr`], [`crate::dsp::cabsim::resample_ir_aligned`]
/// - **Calibration**: [`crate::dsp::calibration::CalibrationConfig`], [`crate::dsp::calibration::CalibrationGains`], [`crate::dsp::calibration::CalibrationResolved`], [`crate::dsp::calibration::ModelCalibrationMeta`], [`crate::dsp::calibration::OutputMode`], [`crate::dsp::calibration::compute_calibration_gains`], [`crate::dsp::calibration::resolve_calibration`], [`crate::dsp::calibration::sanitize_calibration_level_dbu`]
/// - **Oversampling Engine**: [`crate::dsp::oversample::OversampleEngine`], [`crate::dsp::oversample::OversampleFactor`], [`crate::dsp::oversample::SriModelBank`]
/// - **Sample-Rate Resampling**: [`crate::dsp::resampler::NamResampler`], [`crate::dsp::resampling::StreamingResampleBuffer`]
/// - **Output Conditioning & Protection**: [`crate::dsp::dc_blocker::DcBlocker`], [`crate::dsp::limiter::OutputLimitPolicy`], [`crate::dsp::limiter::OutputLimiter`]
/// - **Generic DSP Utilities**: [`crate::dsp::utils::DelayLine`], [`crate::dsp::smoother::ParamSmoother`]
///
/// The deep module paths remain available and unchanged; this module is purely additive.
/// Tier 2 plumbing (SPSC payloads, RT status flags, pipeline contexts) is intentionally
/// not re-exported here.
///
/// # Examples
///
/// ```
/// use neural_amp_modeler_rs::prelude::*;
///
/// // Full pipeline components available directly from prelude:
/// let _: Option<ConvEngine> = None;
/// let _: Option<CabSimAdapter> = None;
/// let _: Option<CabSimLoadedIr> = None;
/// let _: Option<GateParams> = None;
/// let _: Option<GateParamsBuilder> = None;
/// let _: Option<SystemSnapshot> = None;
/// let _: Option<NamErrorCode> = None;
/// let _: Option<ActivationPrecision> = None;
/// let _: Option<AdaptiveComputeMode> = None;
/// let _: Option<SlimOverride> = None;
/// let _: Option<ProcessingParams> = None;
/// let _: Option<RtProcessingParams> = None;
/// let _: Option<LoadError> = None;
/// let _: Option<NambError> = None;
/// let _: Option<JsonError> = None;
/// let _: Option<LoadedModelPair> = None;
/// let _: Option<LoadOptions> = None;
/// let _: Option<OversampleEngine> = None;
/// let _: Option<OversampleFactor> = None;
/// let _: Option<NamResampler> = None;
/// let _: Option<DelayLine<f32>> = None;
/// let _: Option<Box<dyn NamModel>> = None;
/// let _: Option<StaticModel> = None;
/// let _ = load_and_build_model;
/// let _ = load_and_build_model_from_bytes;
/// let _ = load_and_build_model_from_bytes_named;
/// ```
///
/// # Error propagation
///
/// [`LoadError`] and [`NamErrorCode`](crate::common::diagnostics::NamErrorCode)
/// both implement [`std::error::Error`], so
/// they propagate through `?` into a boxed error without manual mapping (the
/// same holds for `ModelError`):
///
/// ```
/// use neural_amp_modeler_rs::prelude::*;
///
/// fn load(bytes: &[u8]) -> Result<LoadedModelPair, Box<dyn std::error::Error>> {
///     // `LoadError` is converted into the boxed trait object by `?`.
///     let pair = ModelLoader::from_bytes_named(bytes, "inline.nam")
///         .channel_mode(ChannelMode::Mono)
///         .load_with_system_capture()?;
///     Ok(pair)
/// }
///
/// assert!(load(br#"{"version":"0.7.0","architecture":"Linear",
///     "config":{"receptive_field":1,"bias":false},"weights":[1.0]}"#).is_ok());
/// assert!(load(b"not a model").is_err());
/// ```
pub mod prelude {
    pub use crate::common::diagnostics::{
        DiagnosticBundle, ModelInfo, NamDiagnostic, NamErrorCode, SystemSnapshot,
    };
    pub use crate::common::panic_hook::install_panic_hook;
    pub use crate::common::params::{
        ActivationPrecision, AdaptiveComputeMode, ProcessingParams, RtProcessingParams,
        SlimOverride,
    };
    pub use crate::dsp::adaptive::AdaptiveCompute;
    pub use crate::dsp::cabsim::adapter::{CabSimAdapter, CabSimPair, CabSimPairError};
    pub use crate::dsp::cabsim::conv::ConvEngine;
    pub use crate::dsp::cabsim::level_policy::IrLevelPolicy;
    pub use crate::dsp::cabsim::loader::CabSimLoadedIr;
    pub use crate::dsp::cabsim::resample_ir_aligned;
    pub use crate::dsp::calibration::{
        CalibrationConfig, CalibrationGains, CalibrationResolved, ModelCalibrationMeta, OutputMode,
        compute_calibration_gains, resolve_calibration, sanitize_calibration_level_dbu,
    };
    pub use crate::dsp::dc_blocker::DcBlocker;
    pub use crate::dsp::gate::{GateParams, GateParamsBuilder};
    pub use crate::dsp::limiter::{OutputLimitPolicy, OutputLimiter};
    pub use crate::dsp::musical_gate::MusicalNoiseGate;
    pub use crate::dsp::noise_gate::{NoiseGateMode, UnifiedNoiseGate};
    pub use crate::dsp::oversample::{OversampleEngine, OversampleFactor, SriModelBank};
    pub use crate::dsp::resampler::NamResampler;
    pub use crate::dsp::resampling::StreamingResampleBuffer;
    pub use crate::dsp::smoother::ParamSmoother;
    pub use crate::dsp::utils::DelayLine;
    pub use crate::loader::{
        ChannelMode, JsonError, LoadError, LoadFailure, LoadOptions, LoadedModelPair, ModelLoader,
        NambError, PrewarmPolicy, load_and_build_model, load_and_build_model_from_bytes,
        load_and_build_model_from_bytes_named,
    };
    pub use crate::models::{ModelError, ModelGeometryError, NamModel, StaticModel};
}

#[cfg(any(test, feature = "testing"))]
#[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
/// Off-RT test utilities, perceptual metrics, and signal generators. Requires `testing` feature.
pub mod testing;

// Backward compatibility with older GLIBC versions (e.g. for enterprise or containerized Linux environments).
// Redirects math symbols to the stable GLIBC_2.2.5 version.
// Since external dependencies use these symbols, we declare global wrappers
// that intercept calls and jump (jmp) via PLT to the compatible versions.
// x86_64 only: the trampolines are x86 `jmp`s to the x86_64 base symbol version.
#[cfg(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"))]
core::arch::global_asm!(
    ".global log10f",
    ".hidden log10f",
    ".type log10f, @function",
    "log10f:",
    "    jmp log10f_compat@PLT",
    ".symver log10f_compat, log10f@GLIBC_2.2.5",
    ".global atan2f",
    ".hidden atan2f",
    ".type atan2f, @function",
    "atan2f:",
    "    jmp atan2f_compat@PLT",
    ".symver atan2f_compat, atan2f@GLIBC_2.2.5",
    ".global acosf",
    ".hidden acosf",
    ".type acosf, @function",
    "acosf:",
    "    jmp acosf_compat@PLT",
    ".symver acosf_compat, acosf@GLIBC_2.2.5",
    // --- Group 2: Hidden-only symbols ---
    // cbrt, cbrtf, fma, fmod do not have problematic GLIBC version tags
    // (they resolve to GLIBC_2.2.5 without a versioned symbol conflict).
    // `.hidden` is sufficient to prevent the linker from emitting a versioned
    // dependency; no jmp trampoline or .symver redirect is needed.
    // If a future GLIBC version introduces a versioned variant of these
    // symbols, promote them to Group 1 (full jmp + .symver redirect).
    ".global cbrt",
    ".hidden cbrt",
    ".global cbrtf",
    ".hidden cbrtf",
    ".global fma",
    ".hidden fma",
    ".global fmod",
    ".hidden fmod"
);

#[cfg(test)]
#[path = "lib_test.rs"]
mod lib_test;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme_doctests {}
