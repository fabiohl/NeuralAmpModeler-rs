// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! f64 reference oracles for regression testing of all NAM architectures.
//!
//! Each sub-module provides a pure-f64, non-SIMD implementation of a neural
//! model's forward pass. These oracles serve as the ground-truth reference
//! against which the optimized f32 SIMD kernels are validated.
//!
//! # Architecture & Parity Maps
//! Detailed mathematical formulations and C++ NAMCore parity maps are documented in
//! `docs/cpp_parity_map.md` (see §4.4 for oracle accumulation modes and gate thresholds).
//!
//! # Sub-modules
//! - [`wavenet`] — WaveNet (Standard, Lite, Feather, Nano, A2, Dynamic).
//! - [`lstm`] — LSTM (1-layer and 2-layer).
//! - [`convnet`] — ConvNet (FlatCpp and layered formats).
//! - [`a2`] — WaveNet A2 with FiLM conditioning and gating.
//!
//! # Precision configuration
//! [`PrecisionConfig`] controls the weight precision (f32/f64/bf16),
//! activation approximation mode, and accumulation strategy used by
//! the oracles, enabling targeted decomposition comparisons.
//!
//! # Documentation scope
//! This subtree is intentionally undocumented item-by-item (see the
//! `#![allow(missing_docs)]` below): the oracles mirror the production
//! forward passes formula-by-formula, and the authoritative spec is
//! `docs/cpp_parity_map.md` rather than per-function prose.

// Reference oracles mirror production formulas without individual item documentation.
#![allow(missing_docs)]

use crate::loader::nam_json::model::NamModelData;
use crate::models::a2::weights_layout::FILM_KEYS;

pub(crate) use a2::{oracle_a2_all_channels, oracle_a2_forward};
pub(crate) use convnet::oracle_convnet_forward;
pub use linear::{oracle_linear_forward, oracle_linear_multichannel};
pub(crate) use lstm::{oracle_lstm_channels, validate_lstm_domain};
pub(crate) use wavenet::{
    oracle_wavenet_all_channels, oracle_wavenet_forward, validate_oracle_post_head,
};
pub mod a2;
pub mod convnet;
pub mod linear;
pub mod lstm;
pub mod wavenet;

#[cfg(test)]
#[path = "reference_oracle_test.rs"]
mod reference_oracle_test;

// =============================================================================
// Oracle domain
// =============================================================================

/// A topology that the f64 reference oracle cannot represent faithfully.
///
/// The oracle is deliberately fail-closed: an unsupported model is reported as
/// an error instead of being scored against a zero vector, which would be
/// indistinguishable from legitimate silence.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum OracleError {
    /// The architecture is not implemented by the f64 oracle.
    #[error("f64 oracle does not support architecture '{architecture}'")]
    UnsupportedArchitecture {
        /// Architecture string read from the model JSON.
        architecture: String,
    },
    /// The architecture is known but this specific topology is outside the
    /// oracle's documented domain.
    #[error("f64 oracle does not support {architecture} topology: {reason}")]
    UnsupportedTopology {
        /// Architecture family that rejected the topology.
        architecture: &'static str,
        /// Human-readable reason for the rejection.
        reason: &'static str,
    },
}

/// Returns whether [`oracle_forward`] can represent `model_data` faithfully.
///
/// # Supported domain
///
/// - `Linear`, `ConvNet` and `LSTM`: the forward passes implemented in their
///   respective oracle modules. The LSTM oracle supports multi-channel
///   `in_channels`/`out_channels` (interleaved I/O); `oracle_forward` and
///   `oracle_condition_dsp_channels` both return interleaved output for
///   multi-channel LSTM models (mono models are unaffected).
/// - `WaveNet`: exactly two layer arrays for the A1 path, or any A2 topology
///   recognized by the internal `is_a2_model` detector. A post-stack
///   `config.head` (canonical NAMCore `kernel_sizes` or the Rust-only singular
///   `kernel_size`) is evaluated by an independent f64 implementation.
/// - `SlimmableContainer`: delegates to the active submodel (defaulting to the
///   highest `max_value` slot, matching `ContainerModel::new`) and validates
///   that submodel recursively up to depth 4.
/// - `condition_dsp` sub-models: `WaveNet`, `LSTM` and `ConvNet` only.
///
/// ## Explicitly unsupported
///
/// - Unknown architectures (no f64 reference).
/// - Slimmable WaveNet layers (the oracle does not perform channel slicing).
/// - Per-array head convolutions (`head_kernel_size`/`head_dilation` other
///   than 1) on the A1 path.
/// - A1 WaveNet with fewer or more than two arrays, because the A1 oracle
///   evaluates exactly two arrays.
/// - `Linear` as a `condition_dsp` sub-model.
/// - `Linear` with channel counts other than 1→1 in the generic mono path;
///   use [`oracle_linear_multichannel`] for those geometries.
///
/// [`oracle_linear_multichannel`]: linear::oracle_linear_multichannel
pub fn oracle_domain(model_data: &NamModelData) -> Result<(), OracleError> {
    validate_domain(model_data)
}

fn validate_domain(model_data: &NamModelData) -> Result<(), OracleError> {
    match model_data.architecture.as_str() {
        "WaveNet" => validate_wavenet_domain(model_data),
        "LSTM" => validate_lstm_domain(model_data),
        "ConvNet" => Ok(()),
        "Linear" => {
            let in_channels = model_data.config.in_channels.unwrap_or(1);
            let out_channels = model_data.config.out_channels.unwrap_or(1);
            if in_channels == 1 && out_channels == 1 {
                Ok(())
            } else {
                Err(OracleError::UnsupportedTopology {
                    architecture: "Linear",
                    reason: "multichannel Linear is outside the mono generic path; use oracle_linear_multichannel",
                })
            }
        }
        "SlimmableContainer" => {
            let inner = resolve_container_submodel(model_data, None, 0)?;
            validate_domain(&inner)
        }
        other => Err(OracleError::UnsupportedArchitecture {
            architecture: other.to_string(),
        }),
    }
}

/// Maximum nesting depth for `SlimmableContainer` resolution in the f64 oracle.
const MAX_CONTAINER_ORACLE_DEPTH: usize = 4;

/// Resolves the active submodel of a `SlimmableContainer` in `f64` oracle form.
///
/// Submodels are sorted by ascending `max_value`. When `slim_value` is `None`,
/// the last (highest `max_value`) submodel is selected, matching
/// `ContainerModel::new`. When `slim_value` is `Some(v)`, the first submodel
/// with `v < max_value` is selected (clamping to the last entry for `v >= last`).
fn resolve_container_submodel(
    model_data: &NamModelData,
    slim_value: Option<f64>,
    depth: usize,
) -> Result<NamModelData, OracleError> {
    if depth > MAX_CONTAINER_ORACLE_DEPTH {
        return Err(OracleError::UnsupportedTopology {
            architecture: "SlimmableContainer",
            reason: "nested SlimmableContainer exceeds maximum oracle depth (4)",
        });
    }
    let submodels_json =
        model_data
            .config
            .submodels
            .as_ref()
            .ok_or(OracleError::UnsupportedTopology {
                architecture: "SlimmableContainer",
                reason: "missing config.submodels array",
            })?;
    if submodels_json.is_empty() {
        return Err(OracleError::UnsupportedTopology {
            architecture: "SlimmableContainer",
            reason: "config.submodels must be non-empty",
        });
    }
    let mut parsed: Vec<(f64, &serde_json::Value)> = Vec::with_capacity(submodels_json.len());
    for entry in submodels_json {
        let max_value = entry
            .get("max_value")
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .ok_or(OracleError::UnsupportedTopology {
                architecture: "SlimmableContainer",
                reason: "submodel missing valid non-negative finite max_value",
            })?;
        let model_json = entry.get("model").ok_or(OracleError::UnsupportedTopology {
            architecture: "SlimmableContainer",
            reason: "submodel missing 'model' object",
        })?;
        parsed.push((max_value, model_json));
    }
    parsed.sort_by(|a, b| a.0.total_cmp(&b.0));
    if parsed.last().is_none_or(|(mv, _)| *mv < 1.0) {
        return Err(OracleError::UnsupportedTopology {
            architecture: "SlimmableContainer",
            reason: "last submodel max_value must be >= 1.0",
        });
    }
    let selected_idx = match slim_value {
        None => parsed.len() - 1,
        Some(v) => parsed
            .iter()
            .position(|(mv, _)| v < *mv)
            .unwrap_or(parsed.len() - 1),
    };
    let inner: NamModelData =
        serde::Deserialize::deserialize(parsed[selected_idx].1).map_err(|_| {
            OracleError::UnsupportedTopology {
                architecture: "SlimmableContainer",
                reason: "selected submodel is not a valid NamModelData JSON object",
            }
        })?;
    if inner.architecture == "SlimmableContainer" {
        resolve_container_submodel(&inner, slim_value, depth + 1)
    } else {
        Ok(inner)
    }
}

/// Evaluates a `SlimmableContainer` in `f64` by delegating to the selected
/// submodel's native `f64` oracle evaluator.
pub fn oracle_slimmable_container_forward(
    model_data: &NamModelData,
    input: &[f64],
    config: &PrecisionConfig,
    slim_value: Option<f64>,
) -> Result<Vec<f64>, OracleError> {
    if model_data.architecture != "SlimmableContainer" {
        return Err(OracleError::UnsupportedArchitecture {
            architecture: model_data.architecture.clone(),
        });
    }
    let inner = resolve_container_submodel(model_data, slim_value, 0)?;
    try_oracle_forward(&inner, input, config)
}

/// Deserializes an embedded `condition_dsp` model, reporting malformed JSON as
/// an explicit unsupported topology instead of panicking.
pub(crate) fn parse_condition_dsp(json: &serde_json::Value) -> Result<NamModelData, OracleError> {
    serde_json::from_value(json.clone()).map_err(|_| OracleError::UnsupportedTopology {
        architecture: "WaveNet",
        reason: "condition_dsp is not a valid embedded model",
    })
}

fn validate_wavenet_domain(model_data: &NamModelData) -> Result<(), OracleError> {
    let layers = &model_data.config.layers;
    if layers.is_empty() {
        return Err(OracleError::UnsupportedTopology {
            architecture: "WaveNet",
            reason: "model declares no layer arrays",
        });
    }
    if layers.iter().any(|l| l.slimmable.is_some()) {
        return Err(OracleError::UnsupportedTopology {
            architecture: "WaveNet",
            reason: "slimmable channel slicing is not implemented by the oracle",
        });
    }
    if let Some(ref head) = model_data.config.head
        && !head.is_null()
    {
        validate_oracle_post_head(head)?;
    }
    if let Some(json) = model_data.config.condition_dsp.as_ref() {
        let cond_model = parse_condition_dsp(json)?;
        if cond_model.architecture == "Linear" {
            return Err(OracleError::UnsupportedTopology {
                architecture: "WaveNet",
                reason: "condition_dsp does not support the Linear architecture",
            });
        }
        validate_domain(&cond_model)?;
    }

    if is_a2_model(model_data) {
        return Ok(());
    }
    if layers
        .iter()
        .any(|l| l.head_kernel_size.unwrap_or(1) != 1 || l.head_dilation.unwrap_or(1) != 1)
    {
        return Err(OracleError::UnsupportedTopology {
            architecture: "WaveNet",
            reason: "per-array head convolution is not implemented by the A1 oracle",
        });
    }
    if layers.len() != 2 {
        return Err(OracleError::UnsupportedTopology {
            architecture: "WaveNet",
            reason: "A1 oracle supports exactly two layer arrays",
        });
    }
    Ok(())
}

// =============================================================================
// Condition DSP multi-channel forward
// =============================================================================

/// Compute the full multi-channel output of a `condition_dsp` sub-model.
///
/// Unlike `oracle_forward` (which returns 1 sample per frame for mono models),
/// this function returns all head output channels in **interleaved** order
/// (`[ch0_f0, ch1_f0, ..., chN_f0, ch0_f1, ...]`), matching the layout used
/// by the Rust production engine (`condition_dsp_output`) and C++ NAMcore
/// (`_condition_dsp_output_buffers`).
///
/// For LSTM sub-models the output matches the sub-model's `out_channels`
/// (mono LSTM returns `num_frames` samples; a multi-channel LSTM returns
/// interleaved `num_frames * out_channels` samples). The caller's broadcast
/// logic handles the dimensional mismatch identically to production code.
pub(crate) fn oracle_condition_dsp_channels(
    sub_model: &NamModelData,
    input: &[f64],
    config: &PrecisionConfig,
) -> Result<Vec<f64>, OracleError> {
    validate_domain(sub_model)?;
    match sub_model.architecture.as_str() {
        "WaveNet" => {
            if is_a2_model(sub_model) {
                oracle_a2_all_channels(sub_model, input, config)
            } else {
                oracle_wavenet_all_channels(sub_model, input, config)
            }
        }
        "LSTM" => oracle_lstm_channels(sub_model, input, config),
        "ConvNet" => Ok(oracle_convnet_forward(sub_model, input, config)),
        "Linear" => Err(OracleError::UnsupportedTopology {
            architecture: "Linear",
            reason: "condition_dsp does not support the Linear architecture",
        }),
        other => Err(OracleError::UnsupportedArchitecture {
            architecture: other.to_string(),
        }),
    }
}

// =============================================================================
// Precision Configuration
// =============================================================================

/// Weight precision simulation mode for oracle error decomposition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightPrecision {
    /// Full f64 precision (weights converted from f32).
    F64Exact,
    /// Weights quantized to f16c (binary16) then converted to f64.
    F16C,
    /// Weights quantized to bf16 then converted to f64.
    BF16,
    /// Weights kept in f32 precision (cast to f64 at compute time).
    F32,
}

/// Activation function precision mode for source decomposition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActivationMode {
    /// Exact: `f64::tanh`, `f64` exp-based sigmoid.
    Exact,
    /// Approximate: Padé \[5,4\] tanh, minimax degree-17 sigmoid.
    PadeMinimax,
}

/// Accumulation mode for dot products and residual sums.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccumulationMode {
    /// Plain f64 accumulation (no compensation).
    F64Plain,
    /// Kahan compensated summation.
    Kahan,
    /// Neumaier compensated summation.
    Neumaier,
    /// Accumulation in f32 to simulate f32 error.
    F32Plain,
}

/// Precision configuration for one oracle run.
#[derive(Clone, Copy, Debug)]
pub struct PrecisionConfig {
    /// Weight representation precision.
    pub weight_precision: WeightPrecision,
    /// Activation function approximation mode.
    pub activation: ActivationMode,
    /// Accumulation algorithm.
    pub accumulation: AccumulationMode,
}

impl Default for PrecisionConfig {
    fn default() -> Self {
        Self {
            weight_precision: WeightPrecision::F64Exact,
            activation: ActivationMode::Exact,
            accumulation: AccumulationMode::Neumaier,
        }
    }
}

// =============================================================================
// f64 Activation Functions
// =============================================================================

/// Padé \[5,4\] rational approximant for tanh in f64.
#[inline]
pub fn pade_tanh_f64(x: f64) -> f64 {
    let x = x.clamp(-4.0, 4.0);
    let x2 = x * x;
    let num = x * (x2 + 105.0).mul_add(x2, 945.0);
    let den = (15.0f64.mul_add(x2, 420.0)).mul_add(x2, 945.0);
    (num / den).clamp(-1.0, 1.0)
}

/// Exact IEEE-754 `f64` hyperbolic tangent.
#[inline]
pub fn exact_tanh_f64(x: f64) -> f64 {
    x.tanh()
}

/// Evaluates `tanh` in `f64` according to the selected oracle activation mode.
#[inline]
pub fn oracle_tanh(x: f64, mode: ActivationMode) -> f64 {
    match mode {
        ActivationMode::Exact => exact_tanh_f64(x),
        ActivationMode::PadeMinimax => pade_tanh_f64(x),
    }
}

/// Exact IEEE-754 `f64` logistic sigmoid `1 / (1 + exp(-x))`.
#[inline]
pub fn exact_sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Degree-17 Lawson minimax odd-polynomial sigmoid approximation evaluated in `f64`.
#[inline]
pub fn minimax_sigmoid_f64(x: f64) -> f64 {
    let c0 = 2.4885319190e-01_f64;
    let c1 = -1.9318685012e-02_f64;
    let c2 = 1.4623214305e-03_f64;
    let c3 = -7.9953400187e-05_f64;
    let c4 = 2.9140652422e-06_f64;
    let c5 = -6.8000246432e-08_f64;
    let c6 = 9.6897239158e-10_f64;
    let c7 = -7.6498626314e-12_f64;
    let c8 = 2.5585471676e-14_f64;
    let xc = x.clamp(-8.0, 8.0);
    let x2 = xc * xc;
    let p = c8.mul_add(x2, c7);
    let p = p.mul_add(x2, c6);
    let p = p.mul_add(x2, c5);
    let p = p.mul_add(x2, c4);
    let p = p.mul_add(x2, c3);
    let p = p.mul_add(x2, c2);
    let p = p.mul_add(x2, c1);
    let p = p.mul_add(x2, c0);
    (xc.mul_add(p, 0.5)).clamp(0.0, 1.0)
}

/// Evaluates `sigmoid` in `f64` according to the selected oracle activation mode.
#[inline]
pub fn oracle_sigmoid(x: f64, mode: ActivationMode) -> f64 {
    match mode {
        ActivationMode::Exact => exact_sigmoid_f64(x),
        ActivationMode::PadeMinimax => minimax_sigmoid_f64(x),
    }
}

// =============================================================================
// Weight Conversion
// =============================================================================

#[inline]
fn weight_f32_to_f64(w: f32, mode: WeightPrecision) -> f64 {
    match mode {
        WeightPrecision::F64Exact | WeightPrecision::F32 => w as f64,
        WeightPrecision::F16C => {
            let bits = crate::math::common::half::f32_to_f16_bits(w);
            crate::math::common::half::f16_bits_to_f32(bits) as f64
        }
        WeightPrecision::BF16 => {
            let bits = w.to_bits();
            let bf16_bits = (bits >> 16) as u16;
            f32::from_bits((bf16_bits as u32) << 16) as f64
        }
    }
}

/// Simple weight stream cursor with optional weight-precision quantization.
pub(crate) struct Cursor<'a> {
    data: &'a [f32],
    pos: usize,
    weight_mode: WeightPrecision,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [f32], weight_mode: WeightPrecision) -> Self {
        Self {
            data,
            pos: 0,
            weight_mode,
        }
    }

    fn read_f64(&mut self, count: usize) -> Vec<f64> {
        let end = self.pos + count;
        let out: Vec<f64> = self.data[self.pos..end]
            .iter()
            .map(|&x| weight_f32_to_f64(x, self.weight_mode))
            .collect();
        self.pos = end;
        out
    }

    fn read_one_f64(&mut self) -> f64 {
        let v = weight_f32_to_f64(self.data[self.pos], self.weight_mode);
        self.pos += 1;
        v
    }

    pub(crate) fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }
}

/// Helper for accumulation mode: optionally casts through f32 to simulate f32 error.
#[inline]
fn accum_f64(a: f64, b: f64, mode: AccumulationMode) -> f64 {
    match mode {
        AccumulationMode::F64Plain | AccumulationMode::Kahan | AccumulationMode::Neumaier => a + b,
        AccumulationMode::F32Plain => {
            let s = (a as f32) + (b as f32);
            s as f64
        }
    }
}

/// Multiply-add with optional f32 accumulation.
#[inline]
fn mul_add_f64(a: f64, b: f64, c: f64, mode: AccumulationMode) -> f64 {
    match mode {
        AccumulationMode::F64Plain | AccumulationMode::Kahan | AccumulationMode::Neumaier => {
            a.mul_add(b, c)
        }
        AccumulationMode::F32Plain => {
            let p = (a as f32) * (b as f32);
            let s = p + (c as f32);
            s as f64
        }
    }
}

// =============================================================================
// ESR
// =============================================================================

/// Error returned when an ESR comparison is not well-formed.
///
/// Fail-closed companion to [`compute_esr_f64`]: rejects length mismatches,
/// empty inputs and non-finite samples instead of scoring the common prefix.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum EsrError {
    /// `reference` and `test` have different lengths.
    #[error("ESR length mismatch: reference has {reference} samples, test has {test}")]
    LengthMismatch {
        /// Length of the reference signal.
        reference: usize,
        /// Length of the test signal.
        test: usize,
    },
    /// At least one of the inputs is empty.
    #[error("ESR requires at least one sample; got an empty input")]
    Empty,
    /// A `NaN` or infinite sample was found at `index`.
    #[error("ESR input contains a non-finite value at index {index}")]
    NonFinite {
        /// Index of the first non-finite sample.
        index: usize,
    },
}

/// Computes Error-to-Signal Ratio (`sum((ref - test)^2) / sum(ref^2)`) in `f64`.
///
/// This is the lossy compatibility entry point: it compares only the common
/// prefix of the two slices and returns `0.0` for empty inputs, which can make
/// a truncated or empty output look like a perfect match. Callers feeding
/// threshold comparisons should use [`try_compute_esr_f64`] instead.
///
/// A zero reference yields `0.0` when the test signal is also exactly zero,
/// otherwise `+inf`. Energies whose squares would underflow or overflow `f64`
/// are evaluated on a rescaled copy, so tiny or huge references never collapse
/// to a false `0.0` or `NaN`.
pub fn compute_esr_f64(reference: &[f64], test: &[f64]) -> f64 {
    let len = reference.len().min(test.len());
    if len == 0 {
        return 0.0;
    }
    esr_ratio(&reference[..len], &test[..len])
}

/// Energies at or above this bound are summed directly; smaller non-zero
/// energies may have lost terms to `f64` underflow and are rescaled first.
const ESR_DIRECT_ENERGY_MIN: f64 = 1e-280;

fn esr_ratio(reference: &[f64], test: &[f64]) -> f64 {
    if reference.iter().all(|&r| r == 0.0) {
        return if test.iter().all(|&t| t == 0.0) {
            0.0
        } else {
            f64::INFINITY
        };
    }
    let mut noise = 0.0f64;
    let mut signal = 0.0f64;
    for (&r, &t) in reference.iter().zip(test.iter()) {
        let diff = r - t;
        noise += diff * diff;
        signal += r * r;
    }
    if noise.is_finite() && signal.is_finite() && signal >= ESR_DIRECT_ENERGY_MIN {
        return noise / signal;
    }
    esr_ratio_rescaled(reference, test)
}

fn esr_ratio_rescaled(reference: &[f64], test: &[f64]) -> f64 {
    let scale = reference
        .iter()
        .chain(test.iter())
        .fold(0.0f64, |m, &x| m.max(x.abs()));
    let mut noise = 0.0f64;
    let mut signal = 0.0f64;
    for (&r, &t) in reference.iter().zip(test.iter()) {
        let rs = r / scale;
        let diff = rs - t / scale;
        noise += diff * diff;
        signal += rs * rs;
    }
    if signal == 0.0 {
        f64::INFINITY
    } else {
        noise / signal
    }
}

/// Fail-closed form of [`compute_esr_f64`].
///
/// Rejects the inputs that would silently pass as a perfect match under
/// [`compute_esr_f64`]:
///
/// - length mismatch → [`EsrError::LengthMismatch`];
/// - either input empty → [`EsrError::Empty`];
/// - any `NaN` or infinite sample in either input → [`EsrError::NonFinite`]
///   with the index of the first non-finite sample (reference scanned first).
///
/// As in [`compute_esr_f64`], a zero reference yields `Ok(0.0)` when the test
/// signal is also exactly zero and `Ok(f64::INFINITY)` otherwise; callers that
/// gate on thresholds must treat `+inf` as a failure. Extreme magnitudes are
/// evaluated on a rescaled copy: the result is finite and matches the exact
/// ratio, or it is `+inf` when the reference energy is below `f64` resolution
/// relative to the test signal. It is never `NaN` for finite inputs.
pub fn try_compute_esr_f64(reference: &[f64], test: &[f64]) -> Result<f64, EsrError> {
    if reference.len() != test.len() {
        return Err(EsrError::LengthMismatch {
            reference: reference.len(),
            test: test.len(),
        });
    }
    if reference.is_empty() {
        return Err(EsrError::Empty);
    }
    for (index, (&r, &t)) in reference.iter().zip(test.iter()).enumerate() {
        if !r.is_finite() {
            return Err(EsrError::NonFinite { index });
        }
        if !t.is_finite() {
            return Err(EsrError::NonFinite { index });
        }
    }
    Ok(esr_ratio(reference, test))
}

/// Converts a linear ESR value to decibels (`10 * log10(esr)`), returning `-inf` for `<= 0`.
pub fn esr_to_db_f64(esr: f64) -> f64 {
    if esr <= 0.0 {
        f64::NEG_INFINITY
    } else {
        10.0 * esr.log10()
    }
}

// =============================================================================
// Top-level Oracle Dispatcher
// =============================================================================

/// Computes the f64 reference output for `model_data`.
///
/// # Panics
///
/// Panics when the model is outside [`oracle_domain`]. The oracle is
/// fail-closed: refusing loudly is preferable to returning a zero vector that
/// a caller could mistake for a valid silent reference. Prefer
/// [`try_oracle_forward`] when the topology is not statically known.
pub fn oracle_forward(
    model_data: &NamModelData,
    input: &[f64],
    config: &PrecisionConfig,
) -> Vec<f64> {
    try_oracle_forward(model_data, input, config)
        .unwrap_or_else(|err| panic!("f64 reference oracle: {err}"))
}

/// Fallible form of [`oracle_forward`].
///
/// Returns [`OracleError`] for every topology outside [`oracle_domain`] instead
/// of producing a zero vector as if it were a valid reference.
pub fn try_oracle_forward(
    model_data: &NamModelData,
    input: &[f64],
    config: &PrecisionConfig,
) -> Result<Vec<f64>, OracleError> {
    validate_domain(model_data)?;
    match model_data.architecture.as_str() {
        "WaveNet" => {
            if is_a2_model(model_data) {
                oracle_a2_forward(model_data, input, config)
            } else {
                oracle_wavenet_forward(model_data, input, config)
            }
        }
        "LSTM" => oracle_lstm_channels(model_data, input, config),
        "ConvNet" => Ok(oracle_convnet_forward(model_data, input, config)),
        "Linear" => Ok(oracle_linear_forward(model_data, input, config)),
        "SlimmableContainer" => oracle_slimmable_container_forward(model_data, input, config, None),
        other => Err(OracleError::UnsupportedArchitecture {
            architecture: other.to_string(),
        }),
    }
}

fn is_a2_model(model_data: &NamModelData) -> bool {
    let layers = &model_data.config.layers;
    if layers.is_empty() {
        return false;
    }
    // Slimmable WaveNet models go through the A1 free-geometry path; the A2
    // fast/dynamic engines do not perform channel slicing.
    if layers.iter().any(|l| l.slimmable.is_some()) {
        return false;
    }
    // A2 models never use a scalar Tanh activation. A layer with Tanh is an A1
    // model, regardless of whether it also has condition_dsp.
    if layers
        .iter()
        .any(|l| l.activation.as_deref() == Some("Tanh"))
    {
        return false;
    }
    // A2 detection requires:
    // 1. At least one layer array with dilations+channels.
    // 2. head_scale is present (standard WaveNets don't have it).
    // 3. No post-stack head.
    // 4. For multi-array (> 1) models: at least one A2-specific feature.
    let l0 = &layers[0];
    if l0.dilations.is_none() || l0.channels.is_none() {
        return false;
    }
    if model_data.config.head_scale.is_none() {
        return false;
    }
    if let Some(ref head) = model_data.config.head
        && !head.is_null()
    {
        return false;
    }
    // Condition_dsp models with an A1-style scalar activation route through the
    // A1 WaveNet oracle path, matching the production builder's is_a2_shape
    // routing. The A2 path would try to read A2-specific weights (FiLM, head1x1)
    // that don't exist in A1-style models. The A1 oracle supports condition_dsp
    // and multi-channel conditioning via oracle_wavenet_forward.
    if model_data.config.condition_dsp.is_some() {
        return true;
    }
    // Multi-array: require A2-specific features to avoid misclassifying
    // standard WaveNet models (which also have head_scale + dilations).
    if layers.len() > 1 {
        for l in layers.iter() {
            if let Some(ref raw) = l.layer_raw {
                let has_head1x1 = raw
                    .get("head1x1")
                    .and_then(|h| h.get("active"))
                    .and_then(|a| a.as_bool())
                    .unwrap_or(false);
                if has_head1x1 {
                    return true;
                }
                for key in FILM_KEYS.iter().map(|(k, _)| *k) {
                    if let Some(v) = raw.get(key)
                        && v.is_object()
                        && v.get("active").and_then(|a| a.as_bool()).unwrap_or(true)
                    {
                        return true;
                    }
                }
                if let Some(act) = raw.get("activation")
                    && (act.is_array() || act.is_object())
                {
                    return true;
                }
            }
        }
        return false;
    }
    true
}

// =============================================================================
// WaveNet Oracle
// =============================================================================

fn oracle_apply_activation(data: &mut [f64], activation: &str, config: &PrecisionConfig) {
    match activation {
        "HardTanh" => {
            for v in data.iter_mut() {
                *v = v.clamp(-1.0, 1.0);
            }
        }
        "ReLU" => {
            for v in data.iter_mut() {
                *v = v.max(0.0);
            }
        }
        "Sigmoid" => {
            for v in data.iter_mut() {
                *v = oracle_sigmoid(*v, config.activation);
            }
        }
        "SiLU" => {
            for v in data.iter_mut() {
                let s = oracle_sigmoid(*v, config.activation);
                *v *= s;
            }
        }
        "HardSwish" => {
            for v in data.iter_mut() {
                let relu6 = (*v + 3.0).clamp(0.0, 6.0);
                *v = *v * relu6 / 6.0;
            }
        }
        "Softsign" => {
            for v in data.iter_mut() {
                *v /= 1.0 + v.abs();
            }
        }
        "Linear" | "Identity" => {}
        _ => {
            for v in data.iter_mut() {
                *v = oracle_tanh(*v, config.activation);
            }
        }
    }
}

// =============================================================================
// Decomposition
// =============================================================================

/// Per-source ESR error decomposition comparing production `f32` against the `f64` oracle.
#[derive(Debug)]
pub struct DecompositionResult {
    /// Human-readable fixture label.
    pub label: String,
    /// Model architecture identifier.
    pub architecture: String,
    /// Total ESR between the production `f32` engine and the exact `f64` oracle.
    pub esr_f32_vs_f64: f64,
    /// Isolated ESR contribution from F16C weight quantization, if applicable.
    pub esr_quant_f16c: Option<f64>,
    /// Isolated ESR contribution from BF16 weight quantization, if applicable.
    pub esr_quant_bf16: Option<f64>,
    /// Isolated ESR contribution from approximate activation kernels, if applicable.
    pub esr_activation: Option<f64>,
    /// Isolated ESR contribution from `f32` accumulation order, if applicable.
    pub esr_accumulation: Option<f64>,
    /// Combined ESR when all simulated error sources are enabled together.
    pub esr_combined: Option<f64>,
}

impl DecompositionResult {
    /// Returns `esr_quant_f16c` for table rendering, defaulting to `0.0` when unmeasured.
    pub fn esr_quant_f16c_display(&self) -> f64 {
        self.esr_quant_f16c.unwrap_or(0.0)
    }
    /// Returns `esr_quant_bf16` for table rendering, defaulting to `0.0` when unmeasured.
    pub fn esr_quant_bf16_display(&self) -> f64 {
        self.esr_quant_bf16.unwrap_or(0.0)
    }
    /// Returns `esr_activation` for table rendering, defaulting to `0.0` when unmeasured.
    pub fn esr_activation_display(&self) -> f64 {
        self.esr_activation.unwrap_or(0.0)
    }
    /// Returns `esr_accumulation` for table rendering, defaulting to `0.0` when unmeasured.
    pub fn esr_accumulation_display(&self) -> f64 {
        self.esr_accumulation.unwrap_or(0.0)
    }
    /// Returns `esr_combined` for table rendering, defaulting to `0.0` when unmeasured.
    pub fn esr_combined_display(&self) -> f64 {
        self.esr_combined.unwrap_or(0.0)
    }
}

/// Runs a full error-source decomposition across weight precision, activation, and accumulation modes.
pub fn run_decomposition(
    label: &str,
    architecture: &str,
    model_data: &NamModelData,
    production_output: &[f64],
    input_signal: &[f64],
) -> DecompositionResult {
    let oracle_cfg = PrecisionConfig::default();

    let oracle_out = oracle_forward(model_data, input_signal, &oracle_cfg);
    // Decomposition values feed release-blocking threshold assertions in tests;
    // a silently truncated prefix comparison would fabricate a pass.
    let esr_f32_vs_f64 = try_compute_esr_f64(&oracle_out, production_output)
        .unwrap_or_else(|err| panic!("f64 reference oracle ESR is ill-formed: {err}"));

    let mut cfg_f16c = oracle_cfg;
    cfg_f16c.weight_precision = WeightPrecision::F16C;
    let out_f16c = oracle_forward(model_data, input_signal, &cfg_f16c);
    let esr_f16c = try_compute_esr_f64(&oracle_out, &out_f16c)
        .unwrap_or_else(|err| panic!("f64 reference oracle ESR is ill-formed: {err}"));

    let mut cfg_bf16 = oracle_cfg;
    cfg_bf16.weight_precision = WeightPrecision::BF16;
    let out_bf16 = oracle_forward(model_data, input_signal, &cfg_bf16);
    let esr_bf16 = try_compute_esr_f64(&oracle_out, &out_bf16)
        .unwrap_or_else(|err| panic!("f64 reference oracle ESR is ill-formed: {err}"));

    let mut cfg_act = oracle_cfg;
    cfg_act.activation = ActivationMode::PadeMinimax;
    let out_act = oracle_forward(model_data, input_signal, &cfg_act);
    let esr_act = try_compute_esr_f64(&oracle_out, &out_act)
        .unwrap_or_else(|err| panic!("f64 reference oracle ESR is ill-formed: {err}"));

    let mut cfg_acc = oracle_cfg;
    cfg_acc.accumulation = AccumulationMode::F32Plain;
    let out_acc = oracle_forward(model_data, input_signal, &cfg_acc);
    let esr_acc = try_compute_esr_f64(&oracle_out, &out_acc)
        .unwrap_or_else(|err| panic!("f64 reference oracle ESR is ill-formed: {err}"));

    let combined_cfg = PrecisionConfig {
        weight_precision: WeightPrecision::F16C,
        activation: ActivationMode::PadeMinimax,
        accumulation: AccumulationMode::F32Plain,
    };
    let out_combined = oracle_forward(model_data, input_signal, &combined_cfg);
    let esr_combined = try_compute_esr_f64(&oracle_out, &out_combined)
        .unwrap_or_else(|err| panic!("f64 reference oracle ESR is ill-formed: {err}"));

    DecompositionResult {
        label: label.to_string(),
        architecture: architecture.to_string(),
        esr_f32_vs_f64,
        esr_quant_f16c: Some(esr_f16c),
        esr_quant_bf16: Some(esr_bf16),
        esr_activation: Some(esr_act),
        esr_accumulation: Some(esr_acc),
        esr_combined: Some(esr_combined),
    }
}
