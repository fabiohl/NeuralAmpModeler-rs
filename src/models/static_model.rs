// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! [`StaticModel`] enum definition, dispatch helpers, and [`NamModel`] trait forwarding.

use super::slimmable::SlimmableModel;
use super::{
    ModelError, NamModel, a2, container, convnet, linear, lstm, sealed, sequential, wavenet,
};
use crate::common::diagnostics::NamErrorCode;
use std::sync::Arc;

// ── API Return Type Policy ────────────────────────────────────────────────────
// Methods returning collections of model configuration (not audio samples) use:
//   • Box<[T]>  when the set is fixed-size and immutable after model load.
//   • Vec<T>    only when the set is dynamic and caller-growable (justify inline).
// All collection-returning methods are off-RT only; document this in their
// doc-comments with the "# Allocation note" section.

/// Wrapper enum for trained model variants.
/// Enables static dispatch of DSP calls to the concrete variant, avoiding vtable overhead.
///
/// Contains optimized static variants with compile-time fixed geometries (enabling
/// auto-vectorization and loop unrolling), alongside zero-allocation dynamic fallback variants
/// (`WavenetDyn`, `WavenetA2Dyn`, `WavenetA2Cascade`, `LstmDyn`) for arbitrary architectures.
///
/// # Examples
///
/// ```no_run
/// use neural_amp_modeler_rs::prelude::*;
///
/// let mut pair = ModelLoader::from_path("models/amp.nam")
///     .channel_mode(ChannelMode::Mono)
///     .load_with_system_capture()
///     .expect("failed to load model");
///
/// if let Some(model) = pair.left_mut() {
///     let input = [0.0f32; 64];
///     let mut output = [0.0f32; 64];
///     model.process(&input, &mut output);
/// }
/// ```
#[non_exhaustive]
pub enum StaticModel {
    /// WaveNet Standard (16 channels, kernel 3, dilation 8).
    WavenetStandard(Box<wavenet::WaveNetModel<16, 3, 8>>),
    /// WaveNet Lite (12 channels, kernel 3, dilation 6).
    WavenetLite(Box<wavenet::WaveNetModel<12, 3, 6>>),
    /// WaveNet Feather (8 channels, kernel 3, dilation 4).
    WavenetFeather(Box<wavenet::WaveNetModel<8, 3, 4>>),
    /// WaveNet Nano (4 channels, kernel 3, dilation 2).
    WavenetNano(Box<wavenet::WaveNetModel<4, 3, 2>>),
    /// WaveNet A2 Full (8 channels, real inference).
    WavenetA2Full(Box<a2::WaveNetA2<8>>),
    /// WaveNet A2 Lite (3 channels, real inference).
    WavenetA2Lite(Box<a2::WaveNetA2<3>>),
    /// WaveNet A2 Dynamic (runtime-dimensioned, full topology spectrum).
    WavenetA2Dyn(Box<a2::WaveNetA2Dyn>),
    /// WaveNet A2 Cascade (multi-array chain of Dynamic engines).
    WavenetA2Cascade(Box<a2::WaveNetA2Cascade>),
    /// WaveNet Dynamic (runtime-dimensioned, free geometry).
    WavenetDyn(Box<wavenet::WaveNetModelDyn>),
    /// LSTM 1 Layer × 3 hidden units.
    Lstm1x3(Box<lstm::Lstm1x3>),
    /// LSTM 1 Layer × 8 hidden units.
    Lstm1x8(Box<lstm::Lstm1x8>),
    /// LSTM 1 Layer × 12 hidden units.
    Lstm1x12(Box<lstm::Lstm1x12>),
    /// LSTM 1 Layer × 16 hidden units.
    Lstm1x16(Box<lstm::Lstm1x16>),
    /// LSTM 1 Layer × 24 hidden units.
    Lstm1x24(Box<lstm::Lstm1x24>),
    /// LSTM 2 Layers × 8 hidden units.
    Lstm2x8(Box<lstm::Lstm2x8>),
    /// LSTM 2 Layers × 12 hidden units.
    Lstm2x12(Box<lstm::Lstm2x12>),
    /// LSTM 2 Layers × 16 hidden units.
    Lstm2x16(Box<lstm::Lstm2x16>),
    /// LSTM 1 Layer × 40 hidden units.
    Lstm1x40(Box<lstm::Lstm1x40>),
    /// LSTM 2 Layers × 24 hidden units.
    Lstm2x24(Box<lstm::Lstm2x24>),
    /// LSTM Dynamic — runtime-dimensioned, free geometry (F7 fallback).
    LstmDyn(Box<lstm::LstmModelDyn>),
    /// SlimmableContainer — bundle of submodels selected by quality threshold.
    Container(Box<container::ContainerModel>),
    /// Linear — FIR-based model (dot product of input history with weights + bias).
    Linear(Box<linear::LinearModel>),
    /// ConvNet feed-forward model (F4).
    ConvNet(Box<convnet::ConvNetModel>),
    /// Sequential — serial chain of independent DSP stages (validated
    /// channel links, resolved expected sample rate, single-pass chain stabilization).
    Sequential(Box<sequential::SequentialModel>),
}

impl sealed::Sealed for StaticModel {}

impl StaticModel {
    /// Injects `RtStatusFlags` into the model so it can signal its state
    /// to the UI via atomic flags.
    ///
    /// Off-RT only: replaces (and thus may free) a previous `Arc`.
    pub fn inject_rt_status(&mut self, rt_status: Arc<crate::common::spsc::RtStatusFlags>) {
        match self {
            Self::WavenetA2Full(m) => m.inject_rt_status(rt_status),
            Self::WavenetA2Lite(m) => m.inject_rt_status(rt_status),
            Self::WavenetA2Dyn(_) => {}
            Self::WavenetA2Cascade(_) => {}
            _ => {}
        }
    }

    /// RT-safe `RtStatusFlags` injection.
    ///
    /// Only the static A2 variants own a stored `Arc`; the remaining variants
    /// read the status through borrowed handles supplied at process time and
    /// therefore have nothing to inject. See
    /// [`WaveNetA2::inject_rt_status_rt`](crate::models::a2::WaveNetA2::inject_rt_status_rt)
    /// for the `ptr_eq` / no-`drop_slow` contract.
    ///
    /// Zero allocation and zero deallocation.
    #[inline]
    pub fn inject_rt_status_rt(&mut self, rt_status: &Arc<crate::common::spsc::RtStatusFlags>) {
        match self {
            Self::WavenetA2Full(m) => m.inject_rt_status_rt(rt_status),
            Self::WavenetA2Lite(m) => m.inject_rt_status_rt(rt_status),
            _ => {}
        }
    }

    /// Test/tooling hook: whether this model stores exactly `rt_status`.
    ///
    /// Only the static A2 variants store a status; every other variant reports
    /// `false`. See
    /// [`WaveNetA2::rt_status_ptr_eq`](crate::models::a2::WaveNetA2::rt_status_ptr_eq).
    #[cfg(any(test, feature = "testing"))]
    #[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
    pub fn rt_status_ptr_eq(&self, rt_status: &Arc<crate::common::spsc::RtStatusFlags>) -> bool {
        match self {
            Self::WavenetA2Full(m) => m.rt_status_ptr_eq(rt_status),
            Self::WavenetA2Lite(m) => m.rt_status_ptr_eq(rt_status),
            _ => false,
        }
    }

    /// Returns whether the model is capable of dynamic channel slimming (slimmable rebuilds).
    ///
    /// Conventional WaveNet models (fixed topology, no slimmable metadata) return `false`.
    /// `SlimmableContainer` and models explicitly marked as slimmable return `true`.
    pub fn is_slimmable_capable(&self) -> bool {
        match self {
            Self::Container(_) => true,
            Self::WavenetDyn(m) => m.is_slimmable_capable(),
            _ => false,
        }
    }

    /// Scalar processing path for LSTM models (exact tanh/sigmoid via libm).
    ///
    /// Only available under `#[cfg(test)]` or `#[cfg(feature = "testing")]`.
    /// For non-LSTM models, delegates to `process()`.
    #[cfg(any(test, feature = "testing"))]
    #[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
    pub fn process_scalar(&mut self, input: &[f32], output: &mut [f32]) {
        match self {
            Self::Lstm1x3(m) => m.process_scalar(input, output),
            Self::Lstm1x8(m) => m.process_scalar(input, output),
            Self::Lstm1x12(m) => m.process_scalar(input, output),
            Self::Lstm1x16(m) => m.process_scalar(input, output),
            Self::Lstm1x24(m) => m.process_scalar(input, output),
            Self::Lstm2x8(m) => m.process_scalar(input, output),
            Self::Lstm2x12(m) => m.process_scalar(input, output),
            Self::Lstm2x16(m) => m.process_scalar(input, output),
            Self::Lstm1x40(m) => m.process_scalar(input, output),
            Self::Lstm2x24(m) => m.process_scalar(input, output),
            Self::LstmDyn(m) => m.process_scalar(input, output),
            Self::ConvNet(m) => m.process(input, output),
            Self::WavenetA2Cascade(m) => m.process(input, output),
            other => other.process(input, output),
        }
    }

    /// Sets the effective number of layers for soft-degrade.
    /// Only applies to WaveNet variants. LSTM handles reduction at the pipeline level.
    #[inline(always)]
    pub fn set_effective_layers(&mut self, n: usize) {
        match self {
            Self::WavenetStandard(m) => m.set_effective_layers(n),
            Self::WavenetLite(m) => m.set_effective_layers(n),
            Self::WavenetFeather(m) => m.set_effective_layers(n),
            Self::WavenetNano(m) => m.set_effective_layers(n),
            Self::WavenetDyn(m) => m.set_effective_layers(n),
            // LSTM, A2, Container, Linear, and Sequential: no-op — reduction
            // handled at pipeline level (stage-local for Sequential chains)
            Self::WavenetA2Cascade(_)
            | Self::WavenetA2Full(_)
            | Self::WavenetA2Lite(_)
            | Self::WavenetA2Dyn(_)
            | Self::Container(_)
            | Self::Lstm1x3(_)
            | Self::Lstm1x8(_)
            | Self::Lstm1x12(_)
            | Self::Lstm1x16(_)
            | Self::Lstm1x24(_)
            | Self::Lstm2x8(_)
            | Self::Lstm2x12(_)
            | Self::Lstm2x16(_)
            | Self::Lstm1x40(_)
            | Self::Lstm2x24(_)
            | Self::LstmDyn(_) => {}
            Self::Linear(_) => {}
            Self::ConvNet(_) => {}
            Self::Sequential(_) => {}
        }
    }

    /// Returns the number of WaveNet layer states (delay-line ring buffers)
    /// owned by this model.
    ///
    /// Each state carries one `buffer_start` cursor that the adaptive
    /// crossfade must snapshot and restore, so this count sizes the
    /// crossfade scratch buffers. Returns `0` for models that do not
    /// participate in the layer-skip crossfade.
    #[inline(always)]
    pub fn buffer_state_count(&self) -> usize {
        match self {
            Self::WavenetStandard(m) => m.buffer_state_count(),
            Self::WavenetLite(m) => m.buffer_state_count(),
            Self::WavenetFeather(m) => m.buffer_state_count(),
            Self::WavenetNano(m) => m.buffer_state_count(),
            Self::WavenetDyn(m) => m.buffer_state_count(),
            _ => 0,
        }
    }

    /// Backs up WaveNet buffer starts. No-op for non-WaveNet models.
    #[inline(always)]
    pub fn backup_buffer_starts(&self, starts: &mut [usize], offset: &mut usize) {
        match self {
            Self::WavenetStandard(m) => m.backup_buffer_starts(starts, offset),
            Self::WavenetLite(m) => m.backup_buffer_starts(starts, offset),
            Self::WavenetFeather(m) => m.backup_buffer_starts(starts, offset),
            Self::WavenetNano(m) => m.backup_buffer_starts(starts, offset),
            Self::WavenetDyn(m) => m.backup_buffer_starts(starts, offset),
            Self::WavenetA2Cascade(_) => {}
            _ => {}
        }
    }

    /// Restores WaveNet buffer starts. No-op for non-WaveNet models.
    #[inline(always)]
    pub fn restore_buffer_starts(&mut self, starts: &[usize], offset: &mut usize) {
        match self {
            Self::WavenetStandard(m) => m.restore_buffer_starts(starts, offset),
            Self::WavenetLite(m) => m.restore_buffer_starts(starts, offset),
            Self::WavenetFeather(m) => m.restore_buffer_starts(starts, offset),
            Self::WavenetNano(m) => m.restore_buffer_starts(starts, offset),
            Self::WavenetDyn(m) => m.restore_buffer_starts(starts, offset),
            Self::WavenetA2Cascade(_) => {}
            _ => {}
        }
    }

    /// Sets the slimmable quality level for `SlimmableModel` variants.
    ///
    /// Only applies to `Container` and `WavenetDyn`. Other variants are a no-op.
    ///
    /// Note that `ContainerModel::set_slimmable_size` performs a 32 ms linear
    /// crossfade for glitch-free live transitions. For immediate switching
    /// without crossfade (matching C++ `ContainerModel::SetSlimmableSize`),
    /// use [`Self::set_slimmable_size_immediate`].
    ///
    /// `rt_status` — when on the RT hot-path, pass `Some(&rt_status)` so errors
    /// can be signaled atomically. Pass `None` in tests or off-RT contexts.
    #[inline(always)]
    pub fn set_slimmable_size(
        &mut self,
        val: f32,
        rt_status: Option<&crate::common::spsc::RtStatusFlags>,
    ) {
        match self {
            Self::Container(c) => c.set_slimmable_size(val, rt_status),
            Self::WavenetDyn(m) => m.set_slimmable_size(val, rt_status),
            _ => {}
        }
    }

    /// Selects the slimmable tier for `val` immediately (off-RT), without crossfade.
    ///
    /// For `Container`, resets the target submodel and activates it directly
    /// (matching C++ `ContainerModel::SetSlimmableSize`). For `WavenetDyn`,
    /// delegates to `set_slimmable_size(val, None)`. Other variants are a no-op.
    pub fn set_slimmable_size_immediate(&mut self, val: f32) -> Result<(), ModelError> {
        match self {
            Self::Container(c) => c.set_slimmable_size_immediate(val),
            Self::WavenetDyn(m) => {
                m.set_slimmable_size(val, None);
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Returns the slimmable quality breakpoints for this model.
    ///
    /// Delegates to `ContainerModel::slimmable_breakpoints()` when this is a
    /// `Container` variant. Returns an empty vector for all other variants.
    pub fn slimmable_breakpoints(&self) -> Box<[f64]> {
        match self {
            Self::Container(c) => SlimmableModel::slimmable_breakpoints(c.as_ref()),
            Self::WavenetDyn(m) => SlimmableModel::slimmable_breakpoints(m.as_ref()),
            _ => Box::new([]),
        }
    }

    /// Returns per-array target channel counts for a given slimmable ratio,
    /// if this model is a slimmable WaveNet.
    ///
    /// `ratio` is `f64` to preserve C++ `ratio_to_channels` parity at tier
    /// boundaries (see `slimmable_tier_index`).
    pub fn slimmable_targets(&self, ratio: f64) -> Option<Vec<usize>> {
        match self {
            Self::WavenetDyn(m) => m.slimmable_targets(ratio),
            _ => None,
        }
    }

    /// `f32` convenience wrapper for [`slimmable_targets`](Self::slimmable_targets),
    /// preserving the historical signature for callers whose ratio originates as
    /// `f32`. Note the `f32` rounding is applied before the `f64` tier mapping,
    /// so a caller that needs exact C++ `ratio_to_channels` parity at wide tier
    /// boundaries should call the `f64` method directly.
    #[inline]
    pub fn slimmable_targets_f32(&self, ratio: f32) -> Option<Vec<usize>> {
        self.slimmable_targets(ratio as f64)
    }

    /// Returns the total number of layers for the model (0 for non-WaveNet).
    /// Used by the adaptive FSM to compute how many to keep.
    #[inline(always)]
    pub fn layer_count(&self) -> usize {
        match self {
            Self::WavenetStandard(m) => m.array1.layers.len(),
            Self::WavenetLite(m) => m.array1.layers.len(),
            Self::WavenetFeather(m) => m.array1.layers.len(),
            Self::WavenetNano(m) => m.array1.layers.len(),
            Self::WavenetDyn(m) => m.arrays[0].layers.len(),
            Self::WavenetA2Full(_) | Self::WavenetA2Lite(_) | Self::WavenetA2Dyn(_) => {
                crate::models::a2::A2_NUM_LAYERS
            }
            Self::WavenetA2Cascade(m) => m.arrays.iter().map(|a| a.num_layers).sum(),
            Self::Container(c) => c.active().layer_count(),
            Self::Lstm2x8(_) | Self::Lstm2x12(_) | Self::Lstm2x16(_) | Self::Lstm2x24(_) => 2,
            Self::LstmDyn(m) => m.layers.len(),
            Self::Lstm1x3(_)
            | Self::Lstm1x8(_)
            | Self::Lstm1x12(_)
            | Self::Lstm1x16(_)
            | Self::Lstm1x24(_)
            | Self::Lstm1x40(_) => 1,
            Self::Linear(_) => 0,
            Self::ConvNet(m) => m.blocks.len(),
            // Adaptive layer reduction is stage-local; it does not descend
            // into a chain container.
            Self::Sequential(_) => 0,
        }
    }

    /// Returns a human-readable classification label for this model variant.
    ///
    /// Used by `nondist_validation.rs` to cross-check against the manifest's
    /// `expected_class` field and detect dispatcher routing errors.
    #[cold]
    pub fn class_label(&self) -> String {
        match self {
            Self::WavenetStandard(_) => "WaveNet A1 Standard (CH=16)".into(),
            Self::WavenetLite(_) => "WaveNet A1 Lite (CH=12)".into(),
            Self::WavenetFeather(_) => "WaveNet A1 Feather (CH=8)".into(),
            Self::WavenetNano(_) => "WaveNet A1 Nano (CH=4)".into(),
            Self::WavenetA2Full(_) => "WaveNet A2 (CH=8)".into(),
            Self::WavenetA2Lite(_) => "WaveNet A2 Lite (CH=3)".into(),
            Self::WavenetA2Dyn(m) => format!("WaveNet A2 (CH={})", m.channels),
            Self::WavenetA2Cascade(m) => format!("WaveNet A2 Cascade ({} arrays)", m.arrays.len()),
            Self::WavenetDyn(m) => {
                if m.arrays.len() == 2 {
                    "WaveNet A1 (Custom)".into()
                } else {
                    "WaveNet (Custom Layers)".into()
                }
            }
            Self::Container(c) => {
                let active_label = c.active().class_label();
                if active_label.starts_with("WaveNet") {
                    active_label
                } else {
                    "SlimmableContainer".into()
                }
            }
            Self::Lstm1x3(_) => "LSTM 1x3".into(),
            Self::Lstm1x8(_) => "LSTM 1x8".into(),
            Self::Lstm1x12(_) => "LSTM 1x12".into(),
            Self::Lstm1x16(_) => "LSTM 1x16".into(),
            Self::Lstm1x24(_) => "LSTM 1x24".into(),
            Self::Lstm1x40(_) => "LSTM 1x40".into(),
            Self::Lstm2x8(_) => "LSTM 2x8".into(),
            Self::Lstm2x12(_) => "LSTM 2x12".into(),
            Self::Lstm2x16(_) => "LSTM 2x16".into(),
            Self::Lstm2x24(_) => "LSTM 2x24".into(),
            Self::LstmDyn(m) => format!("LSTM {}x{}", m.layers.len(), m.head_weights_f32.len()),
            Self::Linear(_) => "Linear".into(),
            Self::ConvNet(m) => format!("ConvNet (CH={})", m.in_channels()),
            Self::Sequential(m) => format!("Sequential ({} stages)", m.num_stages()),
        }
    }

    /// Returns `true` if this is an LSTM model.
    #[inline(always)]
    pub fn is_lstm(&self) -> bool {
        matches!(
            self,
            Self::Lstm1x3(_)
                | Self::Lstm1x8(_)
                | Self::Lstm1x12(_)
                | Self::Lstm1x16(_)
                | Self::Lstm1x24(_)
                | Self::Lstm2x8(_)
                | Self::Lstm2x12(_)
                | Self::Lstm2x16(_)
                | Self::Lstm1x40(_)
                | Self::Lstm2x24(_)
                | Self::LstmDyn(_)
        )
    }

    /// Returns `true` if this is a WaveNet model.
    #[inline(always)]
    pub fn is_wavenet(&self) -> bool {
        matches!(
            self,
            Self::WavenetStandard(_)
                | Self::WavenetLite(_)
                | Self::WavenetFeather(_)
                | Self::WavenetNano(_)
                | Self::WavenetA2Full(_)
                | Self::WavenetA2Lite(_)
                | Self::WavenetA2Dyn(_)
                | Self::WavenetA2Cascade(_)
                | Self::WavenetDyn(_)
        )
    }

    /// Returns `true` if this model supports layer skipping (WaveNet A1 variants only).
    /// A2 architectures use `MirroredBuffer` + `layer_buffer_starts`/`head_write_pos`
    /// and cannot safely participate in the double-pass crossfade mechanism.
    #[inline(always)]
    pub fn supports_layer_skip(&self) -> bool {
        matches!(
            self,
            Self::WavenetStandard(_)
                | Self::WavenetLite(_)
                | Self::WavenetFeather(_)
                | Self::WavenetNano(_)
                | Self::WavenetDyn(_)
        )
    }

    /// Returns `true` if this is a SlimmableContainer model.
    #[inline(always)]
    pub fn is_container(&self) -> bool {
        matches!(self, Self::Container(_))
    }

    /// Returns the number of channels inside the model.
    pub fn channels(&self) -> usize {
        match self {
            Self::WavenetStandard(_) => 16,
            Self::WavenetLite(_) => 12,
            Self::WavenetFeather(_) => 8,
            Self::WavenetNano(_) => 4,
            Self::WavenetA2Full(_) => 8,
            Self::WavenetA2Lite(_) => 3,
            Self::WavenetA2Dyn(m) => m.channels,
            Self::WavenetA2Cascade(m) => m.channels(),
            Self::WavenetDyn(m) => m.ch,
            Self::Container(c) => c.active().channels(),
            Self::Lstm1x3(_) => 3,
            Self::Lstm1x8(_) | Self::Lstm2x8(_) => 8,
            Self::Lstm1x12(_) | Self::Lstm2x12(_) => 12,
            Self::Lstm1x16(_) | Self::Lstm2x16(_) => 16,
            Self::Lstm1x24(_) | Self::Lstm2x24(_) => 24,
            Self::Lstm1x40(_) => 40,
            Self::LstmDyn(m) => m.head_weights_f32.len(),
            Self::Linear(m) => m.in_channels.max(m.out_channels),
            Self::ConvNet(m) => m.in_channels(),
            // Chain width: widest stage plane (in–out extremes, mirroring
            // the Linear variant's max convention).
            Self::Sequential(m) => m.in_channels().max(m.out_channels()),
        }
    }

    /// Returns the number of input channels consumed by the model's `process()`.
    ///
    /// - WaveNet A1/static LSTM: always 1 (single sample per frame).
    /// - WaveNet A2 single array: `input_channels` (1 for standalone mono
    ///   models; wider only for cascade sub-arrays).
    /// - WaveNet A2 cascade: 1 (mono entry).
    /// - ConvNet: `in_channels` from configuration (defaults to 1).
    /// - Linear: `in_channels` from configuration.
    /// - Container: delegates to active sub-model.
    pub fn in_channels(&self) -> usize {
        match self {
            Self::WavenetStandard(_)
            | Self::WavenetLite(_)
            | Self::WavenetFeather(_)
            | Self::WavenetNano(_) => 1,
            Self::WavenetA2Full(_) => 1,
            Self::WavenetA2Lite(_) => 1,
            // Standalone single-array input width (1 for mono models; wider
            // only for cascade sub-arrays, which never surface as a bare
            // `WavenetA2Dyn` variant). Delegates so the helper stays truthful.
            Self::WavenetA2Dyn(m) => m.input_channels.max(1),
            Self::WavenetA2Cascade(_) => 1,
            Self::WavenetDyn(_) => 1,
            Self::Container(c) => c.active().in_channels(),
            Self::Lstm1x3(_)
            | Self::Lstm1x8(_)
            | Self::Lstm1x12(_)
            | Self::Lstm1x16(_)
            | Self::Lstm1x24(_)
            | Self::Lstm2x8(_)
            | Self::Lstm2x12(_)
            | Self::Lstm2x16(_)
            | Self::Lstm1x40(_)
            | Self::Lstm2x24(_) => 1,
            Self::LstmDyn(m) => m.in_channels,
            Self::Linear(m) => m.in_channels,
            Self::ConvNet(m) => m.in_channels(),
            // Chain input channels = first stage input channels.
            Self::Sequential(m) => m.in_channels(),
        }
    }

    /// Returns the receptive field size of the model (or 0 for LSTM/Container).
    pub fn receptive_field(&self) -> usize {
        match self {
            Self::Container(_) => 0,
            Self::Linear(m) => m.receptive_field,
            _ if self.is_lstm() => 0,
            _ => self.prewarm_samples(),
        }
    }

    /// Returns the number of output channels produced by the model's `process()`.
    ///
    /// Mirrors C++ `DSP::NumOutputChannels()`:
    /// - WaveNet A1 static: mono (1); WaveNet A1 dynamic: post-stack head
    ///   width when present, else last array's `head`
    /// - WaveNet A2 single array: `head_size`; A2 cascade: last array's `head_size`
    /// - LSTM static: mono (1); LSTM dynamic: `out_channels`
    /// - Linear: `out_channels`
    /// - Container: delegates to active sub-model
    pub fn num_output_channels(&self) -> usize {
        match self {
            Self::WavenetStandard(_)
            | Self::WavenetLite(_)
            | Self::WavenetFeather(_)
            | Self::WavenetNano(_)
            | Self::WavenetA2Full(_)
            | Self::WavenetA2Lite(_)
            | Self::Lstm1x3(_)
            | Self::Lstm1x8(_)
            | Self::Lstm2x8(_)
            | Self::Lstm1x12(_)
            | Self::Lstm2x12(_)
            | Self::Lstm1x16(_)
            | Self::Lstm2x16(_)
            | Self::Lstm1x24(_)
            | Self::Lstm2x24(_)
            | Self::Lstm1x40(_) => 1,
            Self::LstmDyn(m) => m.out_channels,
            // A2-Dynamic single array: the head conv emits `head_size`
            // interleaved channels. A1 and LSTM remain mono.
            Self::WavenetA2Dyn(m) => m.head_size.max(1),
            Self::Linear(m) => m.out_channels,
            Self::WavenetA2Cascade(m) => m.arrays.last().map(|a| a.head_size).unwrap_or(1).max(1),
            // WaveNet A1 dynamic: post-stack head width when present (same
            // `out_per_frame` clamp as `process_internal`), else last array's
            // head projection (0 for an empty model → mono fallback 1 via
            // `unwrap_or(0)` + `.max(1)` below is folded inline).
            Self::WavenetDyn(m) => match m.post_stack_head {
                Some(ref h) => h.out_channels().max(1),
                None => m.arrays.last().map(|a| a.head).unwrap_or(0).max(1),
            },
            Self::Container(c) => c.active().num_output_channels(),
            Self::ConvNet(m) => m.out_channels(),
            // Chain output channels = last stage output channels.
            Self::Sequential(m) => m.out_channels(),
        }
    }

    /// Processes a block of multichannel audio samples via raw channel pointers.
    ///
    /// # Safety
    /// See [`NamModel::process_raw`].
    #[inline(always)]
    pub unsafe fn process_raw(
        &mut self,
        input: *const *const f32,
        output: *const *mut f32,
        num_frames: usize,
    ) {
        // SAFETY: Caller guarantees input and output pointer arrays are valid for num_frames elements.
        unsafe { <Self as NamModel>::process_raw(self, input, output, num_frames) }
    }

    /// Safe multichannel processing helper taking slices of channel slices.
    ///
    /// Returns the number of frames processed, or
    /// [`NamErrorCode::HostFormatContractViolation`] (`E2304`) when the plane
    /// counts do not satisfy the model's declared channel geometry.
    #[inline(always)]
    pub fn process_multichannel(
        &mut self,
        input: &[&[f32]],
        output: &mut [&mut [f32]],
    ) -> Result<usize, NamErrorCode> {
        <Self as NamModel>::process_multichannel(self, input, output)
    }

    /// Safe multichannel in-place processing helper.
    ///
    /// Returns the number of frames processed, or
    /// [`NamErrorCode::HostFormatContractViolation`] (`E2304`) when fewer than
    /// `max(in, out)` planes are supplied.
    #[inline(always)]
    pub fn process_multichannel_in_place(
        &mut self,
        buffers: &mut [&mut [f32]],
    ) -> Result<usize, NamErrorCode> {
        <Self as NamModel>::process_multichannel_in_place(self, buffers)
    }

    /// Returns a raw pointer to the underlying model as a trait object `*const dyn NamModel`.
    pub fn as_nam_model_ptr(&self) -> *const dyn NamModel {
        match self {
            Self::WavenetStandard(m) => Box::as_ptr(m) as *const dyn NamModel,
            Self::WavenetLite(m) => Box::as_ptr(m) as *const dyn NamModel,
            Self::WavenetFeather(m) => Box::as_ptr(m) as *const dyn NamModel,
            Self::WavenetNano(m) => Box::as_ptr(m) as *const dyn NamModel,
            Self::WavenetA2Full(m) => Box::as_ptr(m) as *const dyn NamModel,
            Self::WavenetA2Lite(m) => Box::as_ptr(m) as *const dyn NamModel,
            Self::WavenetA2Dyn(m) => Box::as_ptr(m) as *const dyn NamModel,
            Self::WavenetA2Cascade(m) => Box::as_ptr(m) as *const dyn NamModel,
            Self::WavenetDyn(m) => Box::as_ptr(m) as *const dyn NamModel,
            Self::Lstm1x3(m) => Box::as_ptr(m) as *const dyn NamModel,
            Self::Lstm1x8(m) => Box::as_ptr(m) as *const dyn NamModel,
            Self::Lstm1x12(m) => Box::as_ptr(m) as *const dyn NamModel,
            Self::Lstm1x16(m) => Box::as_ptr(m) as *const dyn NamModel,
            Self::Lstm1x24(m) => Box::as_ptr(m) as *const dyn NamModel,
            Self::Lstm2x8(m) => Box::as_ptr(m) as *const dyn NamModel,
            Self::Lstm2x12(m) => Box::as_ptr(m) as *const dyn NamModel,
            Self::Lstm2x16(m) => Box::as_ptr(m) as *const dyn NamModel,
            Self::Lstm1x40(m) => Box::as_ptr(m) as *const dyn NamModel,
            Self::Lstm2x24(m) => Box::as_ptr(m) as *const dyn NamModel,
            Self::LstmDyn(m) => Box::as_ptr(m) as *const dyn NamModel,
            Self::Container(m) => Box::as_ptr(m) as *const dyn NamModel,
            Self::Linear(m) => Box::as_ptr(m) as *const dyn NamModel,
            Self::ConvNet(m) => Box::as_ptr(m) as *const dyn NamModel,
            Self::Sequential(m) => Box::as_ptr(m) as *const dyn NamModel,
        }
    }

    /// Returns the memory footprint (in bytes) of the underlying concrete model instance.
    pub fn memory_footprint(&self) -> usize {
        let ptr = self.as_nam_model_ptr();
        // SAFETY: `ptr` is a valid raw pointer to an existing allocated model trait object.
        unsafe { std::mem::size_of_val_raw(ptr) }
    }

    /// Returns the number of **heap** bytes owned by this model.
    ///
    /// Unlike [`memory_footprint`](Self::memory_footprint) — which reports the
    /// size of the concrete struct in memory — this method walks the model's
    /// heap-backed buffers (weights, biases, ring buffers, scratch planes) and
    /// sums their allocated capacity. It is the figure an OOM rollback budget
    /// needs, because the struct itself lives in a single fixed-size `Box`
    /// while the buffers are the part that scales with the model size.
    ///
    /// The count is a lower bound: allocator alignment padding and the
    /// internal allocations of third-party planners (e.g. the RFFT planner)
    /// are not included.
    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::WavenetStandard(m) => m.memory_bytes(),
            Self::WavenetLite(m) => m.memory_bytes(),
            Self::WavenetFeather(m) => m.memory_bytes(),
            Self::WavenetNano(m) => m.memory_bytes(),
            Self::WavenetA2Full(m) => m.memory_bytes(),
            Self::WavenetA2Lite(m) => m.memory_bytes(),
            Self::WavenetA2Dyn(m) => m.memory_bytes(),
            Self::WavenetA2Cascade(m) => m.memory_bytes(),
            Self::WavenetDyn(m) => m.memory_bytes(),
            Self::Lstm1x3(m) => m.memory_bytes(),
            Self::Lstm1x8(m) => m.memory_bytes(),
            Self::Lstm1x12(m) => m.memory_bytes(),
            Self::Lstm1x16(m) => m.memory_bytes(),
            Self::Lstm1x24(m) => m.memory_bytes(),
            Self::Lstm1x40(m) => m.memory_bytes(),
            Self::Lstm2x8(m) => m.memory_bytes(),
            Self::Lstm2x12(m) => m.memory_bytes(),
            Self::Lstm2x16(m) => m.memory_bytes(),
            Self::Lstm2x24(m) => m.memory_bytes(),
            Self::LstmDyn(m) => m.memory_bytes(),
            Self::Container(m) => m.memory_bytes(),
            Self::Linear(m) => m.memory_bytes(),
            Self::ConvNet(m) => m.memory_bytes(),
            Self::Sequential(m) => m.memory_bytes(),
        }
    }
}

/// Clones a `StaticModel` for use in `condition_dsp` preservation during
/// channel slimming (`slice_wavenet_model`).
///
/// Only `WavenetDyn` is currently supported (the only variant that can appear
/// as a recursive `condition_dsp` sub-model in the current dispatcher).
/// All other variants return `None`.
pub(crate) fn clone_condition_dsp(model: &Option<Box<StaticModel>>) -> Option<Box<StaticModel>> {
    model.as_ref().and_then(|m| match m.as_ref() {
        StaticModel::WavenetDyn(w) => Some(Box::new(StaticModel::WavenetDyn(w.clone()))),
        _ => None,
    })
}

impl std::fmt::Debug for StaticModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let variant = match self {
            Self::WavenetStandard(_) => "WavenetStandard",
            Self::WavenetLite(_) => "WavenetLite",
            Self::WavenetFeather(_) => "WavenetFeather",
            Self::WavenetNano(_) => "WavenetNano",
            Self::WavenetA2Full(_) => "WavenetA2Full",
            Self::WavenetA2Lite(_) => "WavenetA2Lite",
            Self::WavenetA2Dyn(_) => "WavenetA2Dyn",
            Self::WavenetA2Cascade(_) => "WavenetA2Cascade",
            Self::WavenetDyn(_) => "WavenetDyn",
            Self::Lstm1x3(_) => "Lstm1x3",
            Self::Lstm1x8(_) => "Lstm1x8",
            Self::Lstm1x12(_) => "Lstm1x12",
            Self::Lstm1x16(_) => "Lstm1x16",
            Self::Lstm1x24(_) => "Lstm1x24",
            Self::Lstm2x8(_) => "Lstm2x8",
            Self::Lstm2x12(_) => "Lstm2x12",
            Self::Lstm2x16(_) => "Lstm2x16",
            Self::Lstm1x40(_) => "Lstm1x40",
            Self::Lstm2x24(_) => "Lstm2x24",
            Self::LstmDyn(_) => "LstmDyn",
            Self::Container(_) => "Container",
            Self::Linear(_) => "Linear",
            Self::ConvNet(_) => "ConvNet",
            Self::Sequential(_) => "Sequential",
        };
        f.debug_struct("StaticModel")
            .field("variant", &variant)
            .field("channels", &self.channels())
            .field("receptive_field", &self.receptive_field())
            .field("in_channels", &self.in_channels())
            .field("out_channels", &self.num_output_channels())
            .finish()
    }
}

#[cfg(test)]
#[path = "static_model_test.rs"]
mod static_model_test;
