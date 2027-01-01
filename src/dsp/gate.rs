// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Gate logic with Dynamic Hysteresis for DSP optimizations.
//!
//! This module implements a Finite State Machine (FSM) to detect
//! silence or mono signal with temporal and amplitude hysteresis (Schmitt Trigger).
//! The goal is to prevent "chattering" (fast state oscillation) and audible
//! artifacts (clicks/zipper noise) when switching between processing modes.

use crate::math::common::SimdMath;

/// Configuration parameters for the Gate and Hysteresis logic.
///
/// Construct with [`Self::new`], [`Self::default`], or [`Self::builder`].
/// Direct struct literals are not available outside this crate.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(align(128))] // Avoids false sharing on the SPSC channel
pub struct GateParams {
    /// Threshold to open the gate (transition from Silence to Signal), in dB.
    pub threshold_open_db: f32,
    /// Threshold to close the gate (transition from Signal to Silence), in dB.
    pub threshold_close_db: f32,
    /// Number of frames (samples) to wait in silence before closing the gate.
    pub hold_frames: usize,
    /// Number of frames (samples) to perform the fade-in/fade-out (smoothing).
    pub fade_frames: usize,
    /// Pre-computed `1.0 / fade_frames as f32` (`fade_frames` clamped to at least 1), kept for
    /// inspection and API stability. The FSM derives the ramp slope from `fade_frames` on every
    /// [`DynamicHysteresis::update`] call, so mutating this field cannot desynchronize the ramp.
    pub inv_fade_frames: f32,
    /// Absolute tolerance between L/R channels for Mono signal detection.
    pub mono_epsilon: f32,
}

impl GateParams {
    /// Creates new gate parameters by computing `inv_fade_frames = 1.0 / fade_frames`.
    ///
    /// # Examples
    ///
    /// ```
    /// use neural_amp_modeler_rs::dsp::gate::GateParams;
    ///
    /// let params = GateParams::new(-70.0, -80.0, 2048, 256, 1e-4);
    /// assert_eq!(params.inv_fade_frames, 1.0 / 256.0);
    /// ```
    pub fn new(
        threshold_open_db: f32,
        threshold_close_db: f32,
        hold_frames: usize,
        fade_frames: usize,
        mono_epsilon: f32,
    ) -> Self {
        let div = fade_frames.max(1) as f32;
        Self {
            threshold_open_db,
            threshold_close_db,
            hold_frames,
            fade_frames,
            inv_fade_frames: 1.0 / div,
            mono_epsilon,
        }
    }

    /// Creates a new builder initialized with default gate parameters.
    ///
    /// # Examples
    ///
    /// ```
    /// use neural_amp_modeler_rs::prelude::*;
    ///
    /// let params = GateParams::builder()
    ///     .threshold_open_db(-65.0)
    ///     .hysteresis_db(10.0)
    ///     .hold_frames(2048)
    ///     .release_samples(256)
    ///     .energy_floor(1e-4)
    ///     .build();
    ///
    /// assert_eq!(params.threshold_open_db, -65.0);
    /// assert_eq!(params.threshold_close_db, -75.0);
    /// ```
    pub fn builder() -> GateParamsBuilder {
        GateParamsBuilder::default()
    }
}

impl Default for GateParams {
    fn default() -> Self {
        Self::new(-70.0, -80.0, 2048, 256, 1e-4)
    }
}

/// Builder for constructing `GateParams` with custom thresholds, timings, or hysteresis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GateParamsBuilder {
    threshold_open_db: f32,
    threshold_close_db: f32,
    hold_frames: usize,
    fade_frames: usize,
    mono_epsilon: f32,
}

impl Default for GateParamsBuilder {
    fn default() -> Self {
        Self {
            threshold_open_db: -70.0,
            threshold_close_db: -80.0,
            hold_frames: 2048,
            fade_frames: 256,
            mono_epsilon: 1e-4,
        }
    }
}

impl GateParamsBuilder {
    /// Creates a new builder with default parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the gate open threshold in dB.
    pub fn threshold_open_db(mut self, db: f32) -> Self {
        self.threshold_open_db = db;
        self
    }

    /// Sets the gate close threshold in dB.
    pub fn threshold_close_db(mut self, db: f32) -> Self {
        self.threshold_close_db = db;
        self
    }

    /// Configures hysteresis relative to the open threshold.
    ///
    /// Sets `threshold_close_db = threshold_open_db - hysteresis_db.abs()`.
    pub fn hysteresis_db(mut self, hyst: f32) -> Self {
        self.threshold_close_db = self.threshold_open_db - hyst.abs();
        self
    }

    /// Sets the hold duration in audio frames / samples.
    pub fn hold_frames(mut self, frames: usize) -> Self {
        self.hold_frames = frames;
        self
    }

    /// Alias for `hold_frames`.
    pub fn hold_samples(self, samples: usize) -> Self {
        self.hold_frames(samples)
    }

    /// Sets the fade-in/out smoothing duration in audio frames / samples.
    pub fn fade_frames(mut self, frames: usize) -> Self {
        self.fade_frames = frames;
        self
    }

    /// Alias for `fade_frames`.
    pub fn release_samples(self, samples: usize) -> Self {
        self.fade_frames(samples)
    }

    /// Sets the absolute tolerance between L/R channels for mono signal detection.
    pub fn mono_epsilon(mut self, eps: f32) -> Self {
        self.mono_epsilon = eps;
        self
    }

    /// Alias for `mono_epsilon`.
    pub fn energy_floor(self, eps: f32) -> Self {
        self.mono_epsilon(eps)
    }

    /// Builds the `GateParams` struct, precomputing `inv_fade_frames`.
    ///
    /// # Examples
    ///
    /// ```
    /// use neural_amp_modeler_rs::prelude::*;
    ///
    /// let params = GateParamsBuilder::default()
    ///     .threshold_open_db(-65.0)
    ///     .hold_frames(4096)
    ///     .build();
    ///
    /// assert_eq!(params.hold_frames, 4096);
    /// assert_eq!(params.threshold_close_db, -80.0);
    /// ```
    pub fn build(self) -> GateParams {
        GateParams::new(
            self.threshold_open_db,
            self.threshold_close_db,
            self.hold_frames,
            self.fade_frames,
            self.mono_epsilon,
        )
    }
}

/// Represents the possible states of the gate with hysteresis.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GateState {
    /// Gate open: normal processing.
    Open,
    /// Starting transition to closed (fade-out).
    FadingOut,
    /// Gate closed: full bypass/silence.
    Closed,
    /// Starting transition to open (fade-in).
    FadingIn,
}

/// Dynamic Hysteresis FSM Implementation (Schmitt Trigger).
pub struct DynamicHysteresis {
    state: GateState,
    hold_counter: usize,
    fade_counter: usize,
    current_multiplier: f32,
    ramp_start_multiplier: f32,
    ramp_samples: usize,
    last_fade_frames: Option<usize>,
}

impl Default for DynamicHysteresis {
    fn default() -> Self {
        Self::new()
    }
}

impl DynamicHysteresis {
    /// Creates a new instance in the initial Open state.
    #[cold]
    pub fn new() -> Self {
        Self {
            state: GateState::Open,
            hold_counter: 0,
            fade_counter: 0,
            current_multiplier: 1.0,
            ramp_start_multiplier: 1.0,
            ramp_samples: 0,
            last_fade_frames: None,
        }
    }

    /// Creates a new instance in the initial Closed state (multiplier 0.0, no ramp).
    #[inline]
    pub fn new_closed() -> Self {
        Self {
            state: GateState::Closed,
            hold_counter: 0,
            fade_counter: 0,
            current_multiplier: 0.0,
            ramp_start_multiplier: 0.0,
            ramp_samples: 0,
            last_fade_frames: None,
        }
    }

    /// Resets the FSM to its initial Open state (multiplier 1.0, no ramp),
    /// as if freshly constructed. RT-safe: zero allocations.
    #[inline(always)]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Resets the FSM to the Closed state (multiplier 0.0, no ramp).
    /// RT-safe: zero allocations.
    #[inline(always)]
    pub fn reset_closed(&mut self) {
        *self = Self::new_closed();
    }

    /// Returns the current state of the FSM.
    pub fn state(&self) -> GateState {
        self.state
    }

    /// Returns the current gain multiplier (0.0 to 1.0).
    pub fn multiplier(&self) -> f32 {
        self.current_multiplier
    }

    /// Returns `true` when the gate is in a steady state (no active fade ramp).
    #[inline]
    pub fn is_steady(&self) -> bool {
        self.ramp_samples == 0
    }

    /// Decides whether the noise gate should open, close, or remain as is,
    /// based on the current audio volume.
    ///
    /// # Parameters
    /// - `value`: The currently detected volume. On the direct API, `NaN`
    ///   inputs fail threshold comparisons (`false`) without triggering state
    ///   transitions; callers that sanitize upstream (e.g. the main pipeline)
    ///   should continue to filter non-finite samples before detection.
    /// - `threshold_open`: The volume threshold to "open" the gate.
    /// - `threshold_close`: The volume below which the gate should start to "close".
    /// - `params`: Timing settings (how long to wait and how slow to close).
    ///   Hold duration is quantized to block boundaries (`hold_counter` advances
    ///   by `n_samples`).
    /// - `n_samples`: Number of sound samples being processed now. Passing `0`
    ///   still evaluates threshold transitions and sets `ramp_samples = 0`
    ///   without advancing hold/fade counters.
    pub fn update(
        &mut self,
        value: f32,
        threshold_open: f32,
        threshold_close: f32,
        params: &GateParams,
        n_samples: usize,
    ) {
        self.ramp_start_multiplier = self.current_multiplier;
        // Ramp slope from the authoritative `fade_frames`: one division per call (per block),
        // never per sample. Same expression as `GateParams::new`, so coherent parameters yield
        // bit-identical multipliers, while direct mutation of `inv_fade_frames` is ignored.
        let inv_fade = 1.0 / params.fade_frames.max(1) as f32;
        // A parameter change mid-fade remaps progress proportionally so changing
        // `fade_frames` never reverses ramp direction or jumps above the current
        // multiplier during a fade-out (e.g. shrinking 256 -> 32 mid-fade).
        if matches!(self.state, GateState::FadingIn | GateState::FadingOut) {
            if let Some(prev_frames) = self.last_fade_frames {
                if prev_frames != params.fade_frames {
                    if params.fade_frames == 0 {
                        self.fade_counter = 0;
                    } else if prev_frames > 0 {
                        let scaled = (self.fade_counter as u128)
                            .saturating_mul(params.fade_frames as u128)
                            / (prev_frames as u128);
                        self.fade_counter = (scaled as usize).min(params.fade_frames);
                    }
                    self.current_multiplier = self.fade_counter as f32 * inv_fade;
                    self.ramp_start_multiplier = self.current_multiplier;
                }
            } else {
                self.fade_counter = self.fade_counter.min(params.fade_frames);
            }
        } else {
            self.fade_counter = self.fade_counter.min(params.fade_frames);
        }
        self.last_fade_frames = Some(params.fade_frames);
        match self.state {
            GateState::Open => self.update_open(value, threshold_close, params, n_samples),
            GateState::FadingOut => {
                self.update_fading_out(value, threshold_open, params, inv_fade, n_samples)
            }
            GateState::Closed => {
                self.update_closed(value, threshold_open, params, inv_fade, n_samples)
            }
            GateState::FadingIn => {
                self.update_fading_in(value, threshold_close, params, inv_fade, n_samples)
            }
        }
    }

    /// Evaluates state transitions while the gate is fully open (`current_multiplier == 1.0`).
    ///
    /// ## Schmitt Trigger Hysteresis & Hold Counter
    /// When the monitored signal falls below `threshold_close` (the lower hysteresis threshold),
    /// we do not close immediately to prevent "chatter" (rapid toggling during brief musical pauses).
    /// Instead, `hold_counter` accumulates processed frames.
    ///
    /// - If `hold_counter >= params.hold_frames`: the hold interval has elapsed.
    ///   - If `params.fade_frames == 0`: close immediately (`GateState::Closed`, multiplier 0.0).
    ///   - Otherwise: transition to `GateState::FadingOut`, initializing `fade_counter = params.fade_frames`.
    /// - If the signal recovers above `threshold_close`: reset `hold_counter = 0`.
    fn update_open(
        &mut self,
        value: f32,
        threshold_close: f32,
        params: &GateParams,
        n_samples: usize,
    ) {
        if value < threshold_close {
            self.hold_counter = self.hold_counter.saturating_add(n_samples);
            if self.hold_counter >= params.hold_frames {
                if params.fade_frames == 0 {
                    self.state = GateState::Closed;
                    self.current_multiplier = 0.0;
                    self.fade_counter = 0;
                    self.ramp_samples = 0;
                } else {
                    self.state = GateState::FadingOut;
                    self.fade_counter = params.fade_frames;
                    self.ramp_samples = 0;
                }
            } else {
                self.ramp_samples = 0;
            }
        } else {
            self.hold_counter = 0;
            self.ramp_samples = 0;
        }
    }

    /// Evaluates state transitions while actively fading out towards silence.
    ///
    /// ## Linear Fade Multiplier & Re-Triggering
    /// - **Re-opening**: If the signal exceeds `threshold_open` (upper hysteresis threshold)
    ///   mid-fade, the gate immediately aborts closure and reverses into `GateState::FadingIn`.
    /// - **Linear Fade**: Otherwise, `fade_counter` decrements by `n_samples`. The gain multiplier
    ///   is computed as `fade_counter * (1 / fade_frames)` (a linear ramp from 1.0 down to 0.0).
    /// - **Closure**: When `fade_counter <= n_samples`, the fade-out completes on the current block,
    ///   transitioning to `GateState::Closed` with multiplier 0.0.
    fn update_fading_out(
        &mut self,
        value: f32,
        threshold_open: f32,
        params: &GateParams,
        inv_fade: f32,
        n_samples: usize,
    ) {
        if value >= threshold_open {
            self.state = GateState::FadingIn;
            if self.fade_counter.saturating_add(n_samples) < params.fade_frames {
                self.fade_counter = self.fade_counter.saturating_add(n_samples);
                self.current_multiplier = self.fade_counter as f32 * inv_fade;
                self.ramp_samples = n_samples;
            } else {
                self.ramp_samples = params.fade_frames.saturating_sub(self.fade_counter);
                self.state = GateState::Open;
                self.current_multiplier = 1.0;
                self.fade_counter = params.fade_frames;
                self.hold_counter = 0;
            }
        } else if self.fade_counter > n_samples {
            self.fade_counter -= n_samples;
            self.current_multiplier = self.fade_counter as f32 * inv_fade;
            self.ramp_samples = n_samples;
        } else {
            self.ramp_samples = self.fade_counter;
            self.state = GateState::Closed;
            self.current_multiplier = 0.0;
            self.fade_counter = 0;
        }
    }

    /// Evaluates state transitions while the gate is fully closed (`current_multiplier == 0.0`).
    ///
    /// ## Schmitt Trigger Opening
    /// The gate remains closed until the input signal exceeds `threshold_open` (the upper
    /// hysteresis threshold). This prevents low-level ambient noise below `threshold_open`
    /// from accidentally unmuting the audio path.
    ///
    /// - If `params.fade_frames == 0`: instant opening (`GateState::Open`, multiplier 1.0).
    /// - Otherwise: transition to `GateState::FadingIn`, resetting `fade_counter = 0`.
    ///   If the incoming block `n_samples >= params.fade_frames`, the fade finishes within
    ///   the block, transitioning immediately to `GateState::Open`.
    fn update_closed(
        &mut self,
        value: f32,
        threshold_open: f32,
        params: &GateParams,
        inv_fade: f32,
        n_samples: usize,
    ) {
        if value >= threshold_open {
            if params.fade_frames == 0 {
                self.state = GateState::Open;
                self.current_multiplier = 1.0;
                self.fade_counter = 0;
                self.hold_counter = 0;
                self.ramp_samples = 0;
            } else {
                self.state = GateState::FadingIn;
                self.fade_counter = 0;
                self.hold_counter = 0;
                if n_samples < params.fade_frames {
                    self.fade_counter += n_samples;
                    self.current_multiplier = self.fade_counter as f32 * inv_fade;
                    self.ramp_samples = n_samples;
                } else {
                    self.ramp_samples = params.fade_frames.saturating_sub(self.fade_counter);
                    self.state = GateState::Open;
                    self.current_multiplier = 1.0;
                    self.fade_counter = params.fade_frames;
                }
            }
        } else {
            self.ramp_samples = 0;
        }
    }

    /// Evaluates state transitions while actively fading in towards full unity gain.
    ///
    /// ## Linear Fade Multiplier & Abort Handling
    /// - **Closure Abort**: If the signal drops below `threshold_close` (lower hysteresis threshold)
    ///   while opening, the gate immediately aborts opening and reverses into `GateState::FadingOut`.
    /// - **Linear Fade**: Otherwise, `fade_counter` increments by `n_samples`. The multiplier is
    ///   computed as `fade_counter * (1 / fade_frames)` (a linear ramp from 0.0 up to 1.0).
    /// - **Completion**: When `fade_counter + n_samples >= params.fade_frames`, the gate reaches
    ///   full unity gain, transitioning to `GateState::Open` with multiplier 1.0.
    fn update_fading_in(
        &mut self,
        value: f32,
        threshold_close: f32,
        params: &GateParams,
        inv_fade: f32,
        n_samples: usize,
    ) {
        if value < threshold_close {
            self.state = GateState::FadingOut;
            if self.fade_counter > n_samples {
                self.fade_counter -= n_samples;
                self.current_multiplier = self.fade_counter as f32 * inv_fade;
                self.ramp_samples = n_samples;
            } else {
                self.ramp_samples = self.fade_counter;
                self.state = GateState::Closed;
                self.current_multiplier = 0.0;
                self.fade_counter = 0;
            }
        } else if self.fade_counter.saturating_add(n_samples) < params.fade_frames {
            self.fade_counter = self.fade_counter.saturating_add(n_samples);
            self.current_multiplier = self.fade_counter as f32 * inv_fade;
            self.ramp_samples = n_samples;
        } else {
            self.ramp_samples = params.fade_frames.saturating_sub(self.fade_counter);
            self.state = GateState::Open;
            self.current_multiplier = 1.0;
            self.fade_counter = params.fade_frames;
            self.hold_counter = 0;
        }
    }

    /// Applies the current volume (gain) to the sound.
    /// If the gate is opening or closing, it performs a smooth change (ramp).
    /// If it is fully open or closed, it applies a constant volume.
    ///
    /// ## RT-Safety (defensive clamping)
    ///
    /// Never panics for any buffer length (including `len == 0`) and never
    /// produces NaN/Inf from a zero `n_samples`: the ramp length and the
    /// per-sample step are clamped to the actual buffer/block length, so a
    /// host delivering a sub-block shorter than the remaining `ramp_samples`
    /// gets a smooth ramp that completes at the end of the block instead of
    /// a `split_at_mut` panic on the audio thread.
    pub fn apply_gain_rt(&self, buffer: &mut [f32], n_samples: usize) {
        let n = buffer.len().min(n_samples);
        if n == 0 {
            return;
        }
        let buf = &mut buffer[..n];

        if self.ramp_samples == 0 {
            // Volume is stable (not in the middle of a fade).
            if self.current_multiplier == 0.0 {
                // Total silence.
                buf.fill(0.0);
            } else if (self.current_multiplier - 1.0).abs() > 1e-6 {
                // Applies a constant volume (e.g., 50%).
                crate::math::dsp::gain::apply_gain_simd(buf, self.current_multiplier);
            }
            // If volume is 1.0 (100%), nothing needs to be done.
            return;
        }

        let start_mult = self.ramp_start_multiplier;
        let end_mult = self.current_multiplier;

        if self.ramp_samples >= n {
            // The smooth volume change will span the entire block.
            if (start_mult - end_mult).abs() < 1e-6 {
                crate::math::dsp::gain::apply_gain_simd(buf, end_mult);
            } else {
                // Computes the volume "step" for each sound sample.
                // NOTE: If n = 1, step = (end - start) / 1.0.
                // The resulting value will be applied to the single sample, which is the
                // expected behavior for sample-accurate transitions in host block subdivision.
                let step = (end_mult - start_mult) / (n as f32);
                crate::math::dsp::gain::apply_ramp_simd(buf, start_mult, step);
            }
        } else {
            // Special case: the volume change finishes before the end of the block.
            // We split the block into two parts: the ramp and the final constant volume.
            // `ramp_len` is clamped to the buffer length (defensive): a buffer shorter
            // than the remaining ramp still gets a panic-free, complete ramp.
            let ramp_len = self.ramp_samples.min(n);
            let (ramp_part, const_part) = buf.split_at_mut(ramp_len);

            if (start_mult - end_mult).abs() < 1e-6 {
                crate::math::dsp::gain::apply_gain_simd(ramp_part, end_mult);
            } else {
                let step = (end_mult - start_mult) / (ramp_len as f32);
                crate::math::dsp::gain::apply_ramp_simd(ramp_part, start_mult, step);
            }

            // Fills the rest of the block with the stabilized final volume.
            if end_mult == 0.0 {
                const_part.fill(0.0);
            } else if (end_mult - 1.0).abs() > 1e-6 {
                crate::math::dsp::gain::apply_gain_simd(const_part, end_mult);
            }
        }
    }

    /// Does the same as the function above, but for stereo sound (left and right channels).
    /// Processing is done jointly for improved speed.
    ///
    /// ## RT-Safety (defensive clamping)
    ///
    /// Never panics for any buffer length (including empty or unequal
    /// L/R lengths): both channels are processed over the common prefix
    /// `n = min(left.len(), right.len(), n_samples)` — channel symmetry — and
    /// the ramp split is clamped to `n`, so a host delivering a sub-block
    /// shorter than the remaining `ramp_samples` gets a panic-free ramp that
    /// completes at the end of the block.
    pub fn apply_gain_rt_stereo<M: SimdMath>(
        &self,
        left: &mut [f32],
        right: &mut [f32],
        n_samples: usize,
    ) {
        let n = left.len().min(right.len()).min(n_samples);
        if n == 0 {
            return;
        }
        let (left, right) = (&mut left[..n], &mut right[..n]);

        if self.ramp_samples == 0 {
            // ── Case A: No ramp — apply constant gain to entire block ──
            if self.current_multiplier == 0.0 {
                left.fill(0.0);
                right.fill(0.0);
            } else if (self.current_multiplier - 1.0).abs() > 1e-6 {
                // SAFETY: `M::apply_gain_stereo` operates on mutable f32
                // slices `left` and `right` of equal length (n).
                // The SIMD kernel only reads the multiplier and writes
                // in-place within slice bounds.
                unsafe { M::apply_gain_stereo(left, right, self.current_multiplier) };
            }
            return;
        }

        let start_mult = self.ramp_start_multiplier;
        let end_mult = self.current_multiplier;

        if self.ramp_samples >= n {
            // ── Case B: Ramp spans the entire block (no stable tail) ──
            if (start_mult - end_mult).abs() < 1e-6 {
                // SAFETY: same invariants as apply_gain_stereo above.
                unsafe { M::apply_gain_stereo(left, right, end_mult) };
            } else {
                // NOTE: With n = 1, the 1-sample "ramp"
                // results in a direct jump to the target value, which is accepted by design.
                let step = (end_mult - start_mult) / (n as f32);
                // SAFETY: `M::apply_ramp_stereo` operates on mutable f32
                // slices `left` and `right` of equal length (n).
                // The SIMD kernel reads start_mult and step, writes
                // in-place within slice bounds.
                unsafe { M::apply_ramp_stereo(left, right, start_mult, step) };
            }
        } else {
            // ── Case C: Ramp finishes mid-block → split into ramp + stable regions ──
            // `ramp_len` is clamped to n (defensive): a block shorter than the
            // remaining ramp still gets a panic-free, complete ramp.
            let ramp_len = self.ramp_samples.min(n);
            let (ramp_l, const_l) = left.split_at_mut(ramp_len);
            let (ramp_r, const_r) = right.split_at_mut(ramp_len);

            if (start_mult - end_mult).abs() < 1e-6 {
                // SAFETY: ramp_l and ramp_r have equal length (ramp_len).
                // Same SIMD invariants as the global-ramp path.
                unsafe { M::apply_gain_stereo(ramp_l, ramp_r, end_mult) };
            } else {
                let step = (end_mult - start_mult) / (ramp_len as f32);
                // SAFETY: ramp_l and ramp_r have equal length (ramp_len).
                // Same SIMD invariants as apply_ramp_stereo above.
                unsafe { M::apply_ramp_stereo(ramp_l, ramp_r, start_mult, step) };
            }

            // ── Stable tail: apply constant end gain to the remainder ──
            if end_mult == 0.0 {
                const_l.fill(0.0);
                const_r.fill(0.0);
            } else if (end_mult - 1.0).abs() > 1e-6 {
                // SAFETY: const_l and const_r have equal length (the
                // remainder after splitting off ramp_len). Same
                // SIMD invariants as apply_gain_stereo.
                unsafe { M::apply_gain_stereo(const_l, const_r, end_mult) };
            }
        }
    }
}

#[cfg(test)]
#[path = "gate_test.rs"]
mod gate_test;
