// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Activation functions module for the NAM A2 architecture.
//!
//! This module provides implementations of various non-linear activation functions
//! used in Neural Amp Modeler models, ensuring parity with the
//! original C++ implementation.
//!
//! ## Current scope (fast-path A2-Full/Lite)
//!
//! Only `LeakyReLU { negative_slope: 0.01 }` is exercised by the fast-path
//! (`a2_fast.cpp`), applied uniformly across all 23 layers.
//!
//! ## Reserved for general A2 engine (future)
//!
//! All other `ActivationType` variants are preserved for future support
//! of the complete A2 engine (per-layer heterogeneous activations, FiLM, gating).

/// Activation types supported by NAM A2.
///
/// Only `LeakyReLU` is exercised by the fast-path A2-Full/Lite.
/// Other variants: reserved for general A2 engine (future).
#[derive(Debug, Clone, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(tag = "type")]
#[non_exhaustive]
pub enum ActivationType {
    /// Hyperbolic Tangent (standard).
    /// Reserves general A2 full engine support (future).
    Tanh,
    /// Hyperbolic Tangent with hard saturation within [-1, 1].
    /// Reserves general A2 full engine support (future).
    #[serde(alias = "Hardtanh")]
    HardTanh,
    /// Fast rational approximation for Tanh.
    /// Reserves general A2 full engine support (future).
    #[serde(alias = "Fasttanh")]
    FastTanh,
    /// Rectified Linear Unit: max(0, x).
    /// Reserves general A2 full engine support (future).
    ReLU,
    /// Leaky ReLU with fixed negative slope (fast-path A2-Full/Lite: slope = 0.01).
    LeakyReLU {
        /// Slope applied when x < 0. Defaults to `0.01` (C++ `activations.cpp:116`).
        #[serde(default = "default_leaky_relu_slope")]
        negative_slope: f32,
    },
    /// Parametric ReLU with per-channel or global negative slope.
    /// Reserves general A2 full engine support (future).
    PReLU {
        /// Vector of slopes for negative values.
        negative_slopes: Vec<f32>,
    },
    /// Logistic Sigmoid function: 1 / (1 + exp(-x)).
    /// Reserves general A2 full engine support (future).
    Sigmoid,
    /// Sigmoid Linear Unit: x * sigmoid(x).
    /// Reserves general A2 full engine support (future).
    SiLU,
    /// Efficient version of the Swish function.
    /// Reserves general A2 full engine support (future).
    #[serde(alias = "Hardswish")]
    HardSwish,
    /// HardTanh with configurable slopes for saturation regions.
    /// Reserves general A2 full engine support (future).
    #[serde(alias = "LeakyHardtanh")]
    LeakyHardTanh {
        /// Minimum value for linear saturation.
        #[serde(default = "default_leaky_hard_tanh_min_val")]
        min_val: f32,
        /// Maximum value for linear saturation.
        #[serde(default = "default_leaky_hard_tanh_max_val")]
        max_val: f32,
        /// Slope applied below `min_val`.
        #[serde(default = "default_leaky_hard_tanh_slope")]
        min_slope: f32,
        /// Slope applied above `max_val`.
        #[serde(default = "default_leaky_hard_tanh_slope")]
        max_slope: f32,
    },
    /// Softsign: x / (1 + |x|).
    /// Reserves general A2 full engine support (future).
    Softsign,
}

use crate::math::common::SimdMath;

/// C++ default `negative_slope` for `LeakyReLU` (`activations.cpp:116`).
fn default_leaky_relu_slope() -> f32 {
    0.01
}
/// C++ default `min_val` for `LeakyHardtanh` (`activations.cpp:120`).
fn default_leaky_hard_tanh_min_val() -> f32 {
    -1.0
}
/// C++ default `max_val` for `LeakyHardtanh` (`activations.cpp:121`).
fn default_leaky_hard_tanh_max_val() -> f32 {
    1.0
}
/// C++ default `min_slope`/`max_slope` for `LeakyHardtanh` (`activations.cpp:122-123`).
fn default_leaky_hard_tanh_slope() -> f32 {
    0.01
}

/// Trait for applying activation functions on audio buffers.
pub trait ActivationFn {
    /// Applies the activation function in-place on the provided buffer.
    fn apply(&self, data: &mut [f32]);
}

impl ActivationType {
    /// Validates that all numeric parameters carried by this activation are finite `f32` values.
    ///
    /// Rejects non-finite (`NaN`, `±inf`) parameters off-RT before they can reach SIMD kernels.
    pub(crate) fn validate_finite(&self) -> Result<(), crate::common::diagnostics::NamErrorCode> {
        let all_finite = match self {
            Self::Tanh
            | Self::HardTanh
            | Self::FastTanh
            | Self::ReLU
            | Self::Sigmoid
            | Self::SiLU
            | Self::HardSwish
            | Self::Softsign => true,
            Self::LeakyReLU { negative_slope } => negative_slope.is_finite(),
            Self::PReLU { negative_slopes } => negative_slopes.iter().all(|s| s.is_finite()),
            Self::LeakyHardTanh {
                min_val,
                max_val,
                min_slope,
                max_slope,
            } => {
                min_val.is_finite()
                    && max_val.is_finite()
                    && min_slope.is_finite()
                    && max_slope.is_finite()
            }
        };
        if all_finite {
            Ok(())
        } else {
            Err(crate::common::diagnostics::NamErrorCode::NamJsonUnknownActivation)
        }
    }

    /// Applies the activation function using the monomorphized SIMD backend `M`.
    ///
    /// Calls `M`'s associated functions directly, bypassing the dynamic
    /// `dispatch_simd!` macro used by the free functions in `crate::math::activations`.
    /// When `M` is known at compile time (e.g., inside a `process_internal<M: SimdMath>`
    /// method), this eliminates runtime redispatch on every activation call.
    ///
    /// # Safety
    /// `data` must be a valid mutable slice. The caller must ensure `M` matches
    /// the CPU ISA capabilities (guaranteed by the top-level `dispatch_simd!`).
    #[inline(always)]
    pub unsafe fn apply_simd<M: SimdMath>(&self, data: &mut [f32]) {
        // Read `activation_precision()` once per call to avoid per-frame TLS reads,
        // mirroring the hoisting pattern in LSTM `layer_kernels.rs:43-55`.
        let is_hf = crate::math::activations::activation_precision()
            == crate::math::activations::ActivationPrecision::Standard;
        // SAFETY: `data` is a valid mutable slice from the caller of this
        // `unsafe fn` and `M` matches the CPU ISA (top-level `dispatch_simd!`).
        unsafe {
            self.apply_simd_with_precision::<M>(data, is_hf);
        }
    }

    /// Applies the activation function with a block-hoisted precision flag.
    ///
    /// Block-level callers ([`WaveNetA2Dyn::process`](super::model::dynamic::WaveNetA2Dyn::process)
    /// cascade/block loops) read [`activation_precision`](crate::math::activations::activation_precision)
    /// once per block and forward `is_hf`, avoiding a TLS read per frame/slice.
    /// Per-frame callers without a block context keep using [`apply_simd`](Self::apply_simd).
    ///
    /// # Safety
    /// Same contract as [`apply_simd`](Self::apply_simd).
    #[inline(always)]
    pub unsafe fn apply_simd_with_precision<M: SimdMath>(&self, data: &mut [f32], is_hf: bool) {
        match self {
            // SAFETY: `data` is a valid mutable slice from the caller of this
            // `unsafe fn` and `M` matches the CPU ISA (top-level `dispatch_simd!`).
            Self::Tanh => unsafe {
                if is_hf {
                    M::tanh_slice_hf(data);
                } else {
                    M::tanh_slice(data);
                }
            },
            // SAFETY: `data` is a valid mutable slice and `M` matches the CPU ISA
            // (top-level `dispatch_simd!`).
            Self::HardTanh => unsafe {
                M::hard_tanh_slice(data);
            },
            // SAFETY: `data` is a valid mutable slice and `M` matches the CPU ISA
            // (top-level `dispatch_simd!`).
            Self::FastTanh => unsafe {
                M::fast_tanh_slice(data);
            },
            // SAFETY: `data` is a valid mutable slice and `M` matches the CPU ISA
            // (top-level `dispatch_simd!`).
            Self::ReLU => unsafe {
                M::relu_slice(data);
            },
            // SAFETY: `data` is a valid mutable slice and `M` matches the CPU ISA
            // (top-level `dispatch_simd!`).
            Self::LeakyReLU { negative_slope } => unsafe {
                let slopes = [*negative_slope];
                M::prelu_slice(data, &slopes);
            },
            Self::PReLU { negative_slopes } => {
                if negative_slopes.is_empty() {
                    return;
                }
                // SAFETY: `data` and `negative_slopes` are valid slices provided by
                // the caller of this `unsafe fn`, and `M` matches the CPU ISA
                // (guaranteed by the top-level `dispatch_simd!`).
                unsafe {
                    M::prelu_slice(data, negative_slopes);
                }
            }
            // SAFETY: `data` is a valid mutable slice and `M` matches the CPU ISA
            // (top-level `dispatch_simd!`).
            Self::Sigmoid => unsafe {
                if is_hf {
                    M::sigmoid_slice_hf(data);
                } else {
                    M::sigmoid_slice(data);
                }
            },
            // SAFETY: `data` is a valid mutable slice and `M` matches the CPU ISA
            // (top-level `dispatch_simd!`).
            Self::SiLU => unsafe {
                if is_hf {
                    M::silu_slice_hf(data);
                } else {
                    M::silu_slice(data);
                }
            },
            // SAFETY: `data` is a valid mutable slice and `M` matches the CPU ISA
            // (top-level `dispatch_simd!`).
            Self::HardSwish => unsafe {
                M::hard_swish_slice(data);
            },
            Self::LeakyHardTanh {
                min_val,
                max_val,
                min_slope,
                max_slope,
                // SAFETY: `data` is a valid mutable slice from the caller and `M`
                // matches the CPU ISA (guaranteed by the top-level `dispatch_simd!`).
            } => unsafe {
                M::leaky_hard_tanh_slice(data, *min_val, *max_val, *min_slope, *max_slope);
            },
            // SAFETY: `data` is a valid mutable slice and `M` matches the CPU ISA
            // (top-level `dispatch_simd!`).
            Self::Softsign => unsafe {
                M::softsign_slice(data);
            },
        }
    }
}

impl ActivationFn for ActivationType {
    fn apply(&self, data: &mut [f32]) {
        match self {
            // Tanh (Hyperbolic Tangent): Smooth S-shaped curve that compresses
            // any input value to the range [-1.0, 1.0].
            Self::Tanh => {
                crate::math::activations::tanh_slice(data);
            }
            // HardTanh (Rigid Hyperbolic Tangent): Abrupt saturation (hard clipping/culling).
            // Limits values strictly to a minimum of -1.0 and a maximum of 1.0.
            Self::HardTanh => {
                crate::math::activations::hard_tanh_slice(data);
            }
            // FastTanh: A fast mathematical approximation of the processor's native Tanh function.
            // Uses a rational polynomial to avoid computing slow exponentials.
            Self::FastTanh => {
                crate::math::activations::fast_tanh_slice(data);
            }
            // ReLU (Rectified Linear Unit): Zeros all negative values, letting
            // positive values pass through without any change.
            Self::ReLU => {
                crate::math::activations::relu_slice(data);
            }
            // LeakyReLU: Similar to ReLU, but instead of completely zeroing negative values,
            // applies a small multiplier (fixed negative slope) retaining a fraction of the signal.
            Self::LeakyReLU { negative_slope } => {
                let slopes = [*negative_slope];
                crate::math::activations::prelu_slice(data, &slopes);
            }
            // PReLU (Parametric ReLU): Allows adjustable negative slopes learned by the model.
            // The multiplicative factors can vary per channel or element.
            Self::PReLU { negative_slopes } => {
                if negative_slopes.is_empty() {
                    return;
                }
                crate::math::activations::prelu_slice(data, negative_slopes);
            }
            // Sigmoid: Logistic function that smoothly maps the input between 0.0 and 1.0,
            // widely used to compute gating factors (gates) for switching signals on/off.
            Self::Sigmoid => {
                crate::math::activations::sigmoid_slice(data);
            }
            // SiLU (Sigmoid Linear Unit): Multiplies the input value by its own sigmoid
            // activation. Also known as Swish.
            Self::SiLU => {
                crate::math::activations::silu_slice(data);
            }
            // HardSwish: A linear approximation of the Swish/SiLU function designed to be
            // computed efficiently without calculating complex exponential functions.
            Self::HardSwish => {
                crate::math::activations::hard_swish_slice(data);
            }
            // LeakyHardTanh: A hybrid version that acts like HardTanh, but in the saturation
            // zones (outside min_val/max_val) the signal continues to grow with attenuated gain.
            Self::LeakyHardTanh {
                min_val,
                max_val,
                min_slope,
                max_slope,
            } => {
                crate::math::activations::leaky_hard_tanh_slice(
                    data, *min_val, *max_val, *min_slope, *max_slope,
                );
            }
            // Softsign: Smooth symmetric curve similar to Tanh, given by the formula x / (1 + |x|),
            // being smoother at the edges and cheaper to compute on the processor.
            Self::Softsign => {
                crate::math::activations::softsign_slice(data);
            }
        }
    }
}

#[cfg(test)]
#[path = "a2_activations_test.rs"]
mod tests;
