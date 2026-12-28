// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Testing utilities for NeuralAmpModeler-rs cross-validation and signal generation.
//!
//! This module provides:
//! - Deterministic stress signal generators (v1 for fast CI, v2 for comprehensive validation)
//! - Audio primitives ported from t3k-mushra (MIT-licensed)
//! - Perceptual metrics (ESR, LUFS) calibrated against published baselines
//! - ASR (Aliasing-to-Signal Ratio) metric per Sato & Smith DAFx 2025
//! - Host/RT environment probes (`/proc`, PMU, affinity) and generic numeric metrics
//! - Centralized fixture-path resolution for models, goldens, and stress signals
//! - WAV I/O helpers for test fixtures

pub mod aliasing;
pub mod catalog;
pub mod diagnostics;
pub mod f64_resampler;
#[doc(hidden)]
pub mod fixtures;
#[doc(hidden)]
pub mod freshness;
#[doc(hidden)]
#[cfg(target_os = "linux")]
#[cfg_attr(docsrs, doc(cfg(target_os = "linux")))]
pub mod host;
pub mod isa_guard;
pub mod metrics;
pub mod mushra;
pub mod perceptual;
#[doc(hidden)]
pub mod pipeline_test_util;
#[doc(hidden)]
#[cfg(feature = "testing")]
#[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
pub mod qa;
#[doc(hidden)]
pub mod receipt;
pub mod reference_oracle;
#[doc(hidden)]
pub mod skip;
pub mod spectral;
pub mod stress;
#[cfg(all(test, feature = "testing"))]
mod typed_errors_test;
pub mod vector_protocol;
pub mod wav;

#[doc(hidden)]
pub use skip::{report_skip, require_or_skip_cpp_oracle};
pub use vector_protocol::{
    DspMode, InitialState, ParityVector, ParityVectorHeader, VectorChannelMode,
    VectorComparisonReport, VectorIncompatibilityReason, VectorProtocolError, check_compatibility,
    compare_vectors,
};

#[cfg(nam_avx512)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "avx512", target_arch = "x86_64"))))]
pub use isa_guard::ForceAvx512Guard;
pub use isa_guard::{ForceAvx2Guard, IsaGuard};

pub use catalog::{
    ArchitectureFamily, ArchitectureFixtureSpec, ParseArchitectureFamilyError,
    reference_architecture_for, reference_architectures,
};
