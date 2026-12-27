// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! LSTM Module — Recurrent Models for NAM Inference.
//!
//! Contains the static (Const Generics) implementations
//! of LSTM models, their layers, type aliases by performance profile,
//! and integration with the `NamModel` trait for dispatch by the DSP host.
//!
//! ## Architecture
//!
//! ```text
//! lstm/
//! ├── mod.rs        # Re-exports, type aliases, NamModel impls
//! ├── layer.rs      # LstmLayer (const-generic)
//! ├── layer_dyn.rs  # LstmLayerDyn (heap-allocated)
//! ├── model1.rs     # LstmModel1 + define_lstm1_process! macro
//! ├── model2.rs     # LstmModel2 + define_lstm2_process_pipelined! macro
//! ├── prewarm.rs    # LstmLike trait + lstm_prewarm_common
//! └── lstm_test.rs  # Unit and SIMD vs scalar parity tests
//! ```

use super::ModelError;
use super::NamModel;
use super::sealed;

/// Head linear projection helpers for LSTM hidden states.
pub(crate) mod head_projection;
/// Const-generic single LSTM layer (`LstmLayer`).
pub(crate) mod layer;
/// Runtime-dimensioned LSTM layer (`LstmLayerDyn`).
pub(crate) mod layer_dyn;
/// SIMD and scalar inner kernels for dynamic LSTM layers.
pub(crate) mod layer_dyn_kernels;
/// Const-generic SIMD and scalar inner kernels for static LSTM layers.
pub(crate) mod layer_kernels;
/// Single-layer const-generic LSTM model (`LstmModel1`).
pub mod model1;
/// Two-layer pipelined const-generic LSTM model (`LstmModel2`).
pub mod model2;
/// Runtime-dimensioned multi-layer LSTM model (`LstmModelDyn`).
pub mod model_dyn;
/// LSTM zero-input stabilization (`LstmLike` and split prewarm helpers).
pub(crate) mod prewarm;

// =============================================================================
// Re-exports — Public Structs
// =============================================================================

pub use layer::LstmLayer;
pub use layer_dyn::LstmLayerDyn;
pub use model_dyn::LstmModelDyn;
pub use model1::LstmModel1;
pub use model2::LstmModel2;

/// Calculates total serialized weight count for LSTM with arbitrary input and output channel counts,
/// using checked arithmetic to prevent integer overflow.
/// Returns `None` if any intermediate computation overflows `usize`.
pub const fn checked_lstm_weight_count_io(
    num_layers: usize,
    hidden_size: usize,
    input_size: usize,
    out_channels: usize,
) -> Option<usize> {
    let h = hidden_size;

    // layer0 = 4 * h * (input_size + h) + 6 * h
    let ih = match input_size.checked_add(h) {
        Some(val) => val,
        None => return None,
    };
    let w_ih = match (4usize).checked_mul(h) {
        Some(val) => match val.checked_mul(ih) {
            Some(w) => w,
            None => return None,
        },
        None => return None,
    };
    let bias_state0 = match (6usize).checked_mul(h) {
        Some(val) => val,
        None => return None,
    };
    let layer0 = match w_ih.checked_add(bias_state0) {
        Some(val) => val,
        None => return None,
    };

    // subsequent = (num_layers - 1) * (8 * h * h + 6 * h)
    let subsequent = if num_layers > 1 {
        let n_sub = num_layers - 1;
        let h_sq = match h.checked_mul(h) {
            Some(val) => val,
            None => return None,
        };
        let w_sub = match (8usize).checked_mul(h_sq) {
            Some(val) => val,
            None => return None,
        };
        let per_sub = match w_sub.checked_add(bias_state0) {
            Some(val) => val,
            None => return None,
        };
        match n_sub.checked_mul(per_sub) {
            Some(val) => val,
            None => return None,
        }
    } else {
        0
    };

    // head = out_channels * h + out_channels
    let head_w = match out_channels.checked_mul(h) {
        Some(val) => val,
        None => return None,
    };
    let head = match head_w.checked_add(out_channels) {
        Some(val) => val,
        None => return None,
    };

    match layer0.checked_add(subsequent) {
        Some(sum) => sum.checked_add(head),
        None => None,
    }
}

/// Total serialized weight count for LSTM with arbitrary input and output channel counts.
pub const fn lstm_weight_count_io(
    num_layers: usize,
    hidden_size: usize,
    input_size: usize,
    out_channels: usize,
) -> usize {
    match checked_lstm_weight_count_io(num_layers, hidden_size, input_size, out_channels) {
        Some(count) => count,
        None => panic!("LSTM weight count calculation overflowed"),
    }
}

/// Total serialized weight count for LSTM (num_layers, hidden_size) with mono 1→1 I/O.
///
/// This is the single canonical source for mono LSTM weight arithmetic.
/// Derived from the per-layer layout: 4 gates × (input+hidden)×hidden weights,
/// 4×hidden biases, hidden-state preload, cell-state preload.
///
/// 1-layer: 4h² + 11h + 1
/// 2-layer: 12h² + 17h + 1
pub const fn lstm_weight_count(num_layers: usize, hidden_size: usize) -> usize {
    lstm_weight_count_io(num_layers, hidden_size, 1, 1)
}

// =============================================================================
// Type Aliases — Common NAM LSTM Profiles
// =============================================================================

/// LSTM 1 layer × 3 hidden units (Official example model).
pub type Lstm1x3 = LstmModel1<3, 4, 12>;

/// LSTM 1 layer × 8 hidden units (Nano/Feather).
pub type Lstm1x8 = LstmModel1<8, 9, 32>;
/// LSTM 1 layer × 12 hidden units (Lite).
pub type Lstm1x12 = LstmModel1<12, 13, 48>;
/// LSTM 1 layer × 16 hidden units (Standard).
pub type Lstm1x16 = LstmModel1<16, 17, 64>;
/// LSTM 1 layer × 24 hidden units (Heavy Standard).
pub type Lstm1x24 = LstmModel1<24, 25, 96>;
/// LSTM 1 layer × 40 hidden units (Tone Matching).
pub type Lstm1x40 = LstmModel1<40, 41, 160>;

/// LSTM 2 layers × 8 hidden units.
pub type Lstm2x8 = LstmModel2<8, 9, 16, 32>;
/// LSTM 2 layers × 12 hidden units.
pub type Lstm2x12 = LstmModel2<12, 13, 24, 48>;
/// LSTM 2 layers × 16 hidden units.
pub type Lstm2x16 = LstmModel2<16, 17, 32, 64>;
/// LSTM 2 layers × 24 hidden units.
pub type Lstm2x24 = LstmModel2<24, 25, 48, 96>;

// =============================================================================
// sealed::Sealed for LSTM types
// =============================================================================

impl<const H: usize, const H1_IH: usize, const H_H4: usize> sealed::Sealed
    for LstmModel1<H, H1_IH, H_H4>
{
}
impl<const H: usize, const H1_IH: usize, const H2_IH: usize, const H_H4: usize> sealed::Sealed
    for LstmModel2<H, H1_IH, H2_IH, H_H4>
{
}
impl sealed::Sealed for LstmModelDyn {}

// =============================================================================
// NamModel for LSTM — 1 Layer
// =============================================================================

impl<const H: usize, const H1_IH: usize, const H_H4: usize> NamModel
    for LstmModel1<H, H1_IH, H_H4>
{
    /// Executes LSTM audio processing.
    /// Note: `self.process` calls the struct's inherent method, which already has
    /// the optimized SIMD dispatch logic (AVX2/512).
    fn process(&mut self, input: &[f32], output: &mut [f32]) {
        // Safety: Hardware compatibility check is performed at application startup.
        self.process(input, output);
    }

    /// Prewarm is vital for LSTM. Since it's a recurrent model, the internal state (memory)
    /// needs time processing silence to "stabilize" before real audio starts.
    #[cold]
    fn prewarm(&mut self, num_samples: usize) {
        lstm_prewarm_common(self, num_samples);
    }

    /// LSTM reset: zeros internal states and, when `prewarm_on_reset` is set,
    /// executes prewarm to stabilize recurrent state.
    ///
    /// The C++ `DSP::Reset` without prewarm preserves the file-loaded `_xh`/`_c`
    /// (`NAM/lstm.cpp:24-28`); the Rust reset always zeroes them — an intended
    /// divergence recorded as DEC-03 in `docs/architecture.md` §1.7.
    fn reset(&mut self, _sample_rate: u32, _max_buffer_size: usize) -> Result<(), ModelError> {
        self.reset_states();
        if self.prewarm_on_reset() {
            self.prewarm(self.prewarm_samples());
        }
        Ok(())
    }

    /// Deferred split flow for hard-deadline consumers: clears recurrent
    /// state (the integral reset's zero phase) and arms the pending
    /// zeroed-sample stabilization budget without feeding silence.
    fn prewarm_reset(&mut self) {
        lstm_prewarm_split_reset(self);
    }

    /// Advances the armed stabilization by at most `samples` zeroed samples;
    /// returns the work still pending (0 = converged).
    fn prewarm_step(&mut self, samples: usize) -> usize {
        lstm_prewarm_split_step(self, samples)
    }

    /// Deferred pass pending? (`true` when nothing is armed/left.)
    fn prewarm_complete(&self) -> bool {
        self.prewarm_pending == 0
    }

    fn prewarm_samples(&self) -> usize {
        let result = (0.5 * self.expected_sample_rate) as isize;
        if result <= 0 { 1 } else { result as usize }
    }

    fn prewarm_on_reset(&self) -> bool {
        self.prewarm_on_reset
    }

    fn set_prewarm_on_reset(&mut self, val: bool) {
        self.prewarm_on_reset = val;
    }
}

// =============================================================================
// NamModel for LSTM — 2 Layers
// =============================================================================

impl<const H: usize, const H1_IH: usize, const H2_IH: usize, const H_H4: usize> NamModel
    for LstmModel2<H, H1_IH, H2_IH, H_H4>
{
    /// Processing identical to the 1-layer model, but operating over the 2-layer chain.
    fn process(&mut self, input: &[f32], output: &mut [f32]) {
        self.process(input, output);
    }

    /// Prewarm for the stacked model. Both layers are stabilized sequentially.
    #[cold]
    fn prewarm(&mut self, num_samples: usize) {
        lstm_prewarm_common(self, num_samples);
    }

    /// LSTM reset: zeros internal states and, when `prewarm_on_reset` is set,
    /// executes prewarm to stabilize recurrent state.
    ///
    /// The C++ `DSP::Reset` without prewarm preserves the file-loaded `_xh`/`_c`
    /// (`NAM/lstm.cpp:24-28`); the Rust reset always zeroes them — an intended
    /// divergence recorded as DEC-03 in `docs/architecture.md` §1.7.
    fn reset(&mut self, _sample_rate: u32, _max_buffer_size: usize) -> Result<(), ModelError> {
        self.reset_states();
        if self.prewarm_on_reset() {
            self.prewarm(self.prewarm_samples());
        }
        Ok(())
    }

    /// Deferred split flow for hard-deadline consumers: clears recurrent
    /// state (the integral reset's zero phase) and arms the pending
    /// zeroed-sample stabilization budget without feeding silence.
    fn prewarm_reset(&mut self) {
        lstm_prewarm_split_reset(self);
    }

    /// Advances the armed stabilization by at most `samples` zeroed samples;
    /// returns the work still pending (0 = converged).
    fn prewarm_step(&mut self, samples: usize) -> usize {
        lstm_prewarm_split_step(self, samples)
    }

    /// Deferred pass pending? (`true` when nothing is armed/left.)
    fn prewarm_complete(&self) -> bool {
        self.prewarm_pending == 0
    }

    fn prewarm_samples(&self) -> usize {
        let result = (0.5 * self.expected_sample_rate) as isize;
        if result <= 0 { 1 } else { result as usize }
    }

    fn prewarm_on_reset(&self) -> bool {
        self.prewarm_on_reset
    }

    fn set_prewarm_on_reset(&mut self, val: bool) {
        self.prewarm_on_reset = val;
    }
}

// =============================================================================
// NamModel for LSTM — Dynamic (runtime-variable geometry)
// =============================================================================

impl NamModel for LstmModelDyn {
    fn num_input_channels(&self) -> usize {
        self.in_channels
    }

    fn num_output_channels(&self) -> usize {
        self.out_channels
    }

    /// Executes LSTM audio processing through the dynamic layer chain.
    fn process(&mut self, input: &[f32], output: &mut [f32]) {
        self.process(input, output);
    }

    /// Prewarm via zero-input processing to stabilize recurrent state.
    #[cold]
    fn prewarm(&mut self, num_samples: usize) {
        lstm_prewarm_common(self, num_samples);
    }

    /// LSTM reset: zeros all layers' internal states and, when
    /// `prewarm_on_reset` is set, executes prewarm to stabilize recurrent state.
    ///
    /// Divergence from C++ (which preserves the file-loaded `_xh`/`_c` when
    /// prewarm is disabled) is recorded as DEC-03 in `docs/architecture.md` §1.7.
    fn reset(&mut self, _sample_rate: u32, _max_buffer_size: usize) -> Result<(), ModelError> {
        self.reset_states();
        if self.prewarm_on_reset() {
            self.prewarm(self.prewarm_samples());
        }
        Ok(())
    }

    /// Deferred split flow for hard-deadline consumers: clears recurrent
    /// state (the integral reset's zero phase) and arms the pending
    /// zeroed-sample stabilization budget without feeding silence.
    fn prewarm_reset(&mut self) {
        lstm_prewarm_split_reset(self);
    }

    /// Advances the armed stabilization by at most `samples` zeroed samples;
    /// returns the work still pending (0 = converged).
    fn prewarm_step(&mut self, samples: usize) -> usize {
        lstm_prewarm_split_step(self, samples)
    }

    /// Deferred pass pending? (`true` when nothing is armed/left.)
    fn prewarm_complete(&self) -> bool {
        self.prewarm_pending == 0
    }

    fn prewarm_samples(&self) -> usize {
        let result = (0.5 * self.expected_sample_rate) as isize;
        if result <= 0 { 1 } else { result as usize }
    }

    fn prewarm_on_reset(&self) -> bool {
        self.prewarm_on_reset
    }

    fn set_prewarm_on_reset(&mut self, val: bool) {
        self.prewarm_on_reset = val;
    }
}

// =============================================================================
// Prewarm Module Import
// =============================================================================

use self::prewarm::*;

#[cfg(test)]
mod lstm_test;
