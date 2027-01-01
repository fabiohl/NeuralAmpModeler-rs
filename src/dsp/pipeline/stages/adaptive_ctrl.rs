// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Adaptive control — evaluates CPU load state and adjusts model layer count or slimmable size.

use crate::common::spsc::RtStatusFlags;
use crate::dsp::adaptive::{AdaptiveCompute, AdaptiveComputeMode, AdaptiveState, SlimOverride};
use crate::dsp::oversample::SriModelBank;
use crate::models::StaticModel;

/// The model surface the adaptive controller drives.
///
/// Implemented by both the single-model path ([`StaticModel`]) and the
/// polyphase bank ([`SriModelBank`]). The bank implementation forwards every
/// call to its `M` phases in lockstep, which is what keeps the polyphase
/// classes aligned across an adaptive transition.
pub(crate) trait AdaptiveTarget {
    /// Number of layers in the model's graph.
    fn layer_count(&self) -> usize;

    /// Sets the number of layers the next processing pass may use.
    fn set_effective_layers(&mut self, layers: usize);

    /// `true` when the model is a WaveNet (layer-skip capable).
    fn is_wavenet(&self) -> bool;

    /// Requests a slimmable quality tier.
    fn set_slimmable_size(&mut self, val: f32, rt_status: Option<&RtStatusFlags>);
}

impl AdaptiveTarget for StaticModel {
    #[inline(always)]
    fn layer_count(&self) -> usize {
        StaticModel::layer_count(self)
    }

    #[inline(always)]
    fn set_effective_layers(&mut self, layers: usize) {
        StaticModel::set_effective_layers(self, layers);
    }

    #[inline(always)]
    fn is_wavenet(&self) -> bool {
        StaticModel::is_wavenet(self)
    }

    #[inline(always)]
    fn set_slimmable_size(&mut self, val: f32, rt_status: Option<&RtStatusFlags>) {
        StaticModel::set_slimmable_size(self, val, rt_status);
    }
}

impl AdaptiveTarget for SriModelBank {
    #[inline(always)]
    fn layer_count(&self) -> usize {
        SriModelBank::layer_count(self)
    }

    #[inline(always)]
    fn set_effective_layers(&mut self, layers: usize) {
        SriModelBank::set_effective_layers(self, layers);
    }

    #[inline(always)]
    fn is_wavenet(&self) -> bool {
        SriModelBank::is_wavenet(self)
    }

    #[inline(always)]
    fn set_slimmable_size(&mut self, val: f32, rt_status: Option<&RtStatusFlags>) {
        SriModelBank::set_slimmable_size(self, val, rt_status);
    }
}

/// Applies the adaptive quality decision to a single target.
#[inline(always)]
fn configure_target<T: AdaptiveTarget + ?Sized>(
    target: Option<&mut T>,
    adaptive: &AdaptiveCompute,
    hold_layers: bool,
    rt_status: &RtStatusFlags,
) {
    let Some(t) = target else {
        return;
    };
    match adaptive.state() {
        // Full quality mode: restore every layer array to its own full depth
        // (`usize::MAX` clamps per array, avoiding truncation when `array2` is
        // deeper than `array1`) and set the maximum negotiated channel width.
        AdaptiveState::Full => {
            if !hold_layers {
                t.set_effective_layers(usize::MAX);
            }
            t.set_slimmable_size(adaptive.slimmable_size(), Some(rt_status));
        }
        // Reduced / minimal load mode: decrease effective WaveNet layer count to
        // meet deadline budgets while preserving acceptable perceptual fidelity.
        AdaptiveState::Reduced | AdaptiveState::Minimal => {
            if t.is_wavenet() {
                let layers = t.layer_count();
                let effective = adaptive.wavenet_effective_layers(layers);
                if !hold_layers {
                    t.set_effective_layers(effective);
                }
            }
            t.set_slimmable_size(adaptive.slimmable_size(), Some(rt_status));
        }
    }
}

/// Restores any reduced legacy models and polyphase banks back to full quality.
#[cold]
#[inline(never)]
fn restore_all_to_full(
    model_l: &mut Option<Box<StaticModel>>,
    model_r: &mut Option<Box<StaticModel>>,
    sri_l: Option<&mut SriModelBank>,
    sri_r: Option<&mut SriModelBank>,
    adaptive: &AdaptiveCompute,
    rt_status: &RtStatusFlags,
) {
    let legacy_l = if sri_l.is_some() {
        None
    } else {
        model_l.as_deref_mut()
    };
    let legacy_r = if sri_r.is_some() {
        None
    } else {
        model_r.as_deref_mut()
    };
    configure_target(legacy_l, adaptive, false, rt_status);
    configure_target(legacy_r, adaptive, false, rt_status);
    configure_target(
        sri_l.map(|b| b as &mut SriModelBank),
        adaptive,
        false,
        rt_status,
    );
    configure_target(
        sri_r.map(|b| b as &mut SriModelBank),
        adaptive,
        false,
        rt_status,
    );
}

#[inline(never)]
fn configure_adaptive_model_active(
    model_l: &mut Option<Box<StaticModel>>,
    model_r: &mut Option<Box<StaticModel>>,
    sri_l: Option<&mut SriModelBank>,
    sri_r: Option<&mut SriModelBank>,
    adaptive: &AdaptiveCompute,
    rt_status: &RtStatusFlags,
) -> bool {
    // A bank attached to a channel owns that channel's model: drive the bank
    // and leave the legacy slot alone (it is not processed in that mode).
    let legacy_l = if sri_l.is_some() {
        None
    } else {
        model_l.as_deref_mut()
    };
    let legacy_r = if sri_r.is_some() {
        None
    } else {
        model_r.as_deref_mut()
    };

    // Minimal emergency mode: severe overload condition.
    // For recurrent LSTMs, dynamic layer reduction is impossible because feedback states
    // depend on all gates; skipping processing entirely avoids hard deadline overrun.
    // The check follows the *effective* left-channel target, so a bank replaces
    // the legacy slot in the decision.
    if matches!(adaptive.state(), AdaptiveState::Minimal)
        && (sri_l.as_deref().is_some_and(|b| b.is_lstm())
            || legacy_l.as_deref().is_some_and(|m| m.is_lstm()))
    {
        return true;
    }

    // When actively crossfading between quality levels, we hold effective layers constant
    // to avoid abrupt buffer state resets or audible discontinuity transients (pops/clicks).
    let hold_layers = adaptive.is_crossfading();

    configure_target(legacy_l, adaptive, hold_layers, rt_status);
    configure_target(legacy_r, adaptive, hold_layers, rt_status);
    configure_target(
        sri_l.map(|b| b as &mut SriModelBank),
        adaptive,
        hold_layers,
        rt_status,
    );
    configure_target(
        sri_r.map(|b| b as &mut SriModelBank),
        adaptive,
        hold_layers,
        rt_status,
    );
    false
}

/// Evaluates adaptive compute FSM state and updates model effective layer count or slimmable size.
///
/// Returns `true` if model processing should be skipped for this block (e.g., minimal mode on LSTM).
///
/// The polyphase banks (`sri_l` / `sri_r`) take precedence over the legacy model
/// slots: when a bank is attached it owns the channel's model, so the legacy
/// slot for that channel is left untouched by this function.
#[inline(always)]
pub(crate) fn configure_adaptive_model(
    model_l: &mut Option<Box<StaticModel>>,
    model_r: &mut Option<Box<StaticModel>>,
    sri_l: Option<&mut SriModelBank>,
    sri_r: Option<&mut SriModelBank>,
    adaptive: &mut AdaptiveCompute,
    rt_status: &RtStatusFlags,
) -> bool {
    // If adaptive compute is disabled and no manual slimmable override is requested,
    // restore any previously reduced models/banks to Full once, then stay zero-overhead.
    if adaptive.mode() == AdaptiveComputeMode::Off && adaptive.slim_override() == SlimOverride::Auto
    {
        if adaptive.take_needs_full_restore() {
            restore_all_to_full(model_l, model_r, sri_l, sri_r, adaptive, rt_status);
        }
        return false;
    }

    configure_adaptive_model_active(model_l, model_r, sri_l, sri_r, adaptive, rt_status)
}
