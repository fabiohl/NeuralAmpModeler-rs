// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Smoothing filter for audio parameters.
//!
//! Implements a 1-pole IIR filter (Low-pass) to avoid clicks and zipper noise
//! when changing gains during real-time processing.
//!
//! The accumulator is kept in `f64` internally. At `f32` precision, a ramp can
//! settle on a value that differs from the target by one or more ULPs, which is
//! far above any absolute epsilon comparison and permanently stalls the ramp
//! (and consequently the SIMD fast path). The `f64` state makes the fixed point
//! impossible for any supported sample rate while keeping every public `f32`
//! signature unchanged.

/// Parameter smoother based on a 1-pole IIR filter.
/// y\[n\] = α * target + (1 - α) * y\[n-1\]
#[derive(Debug, Clone, Copy)]
pub struct ParamSmoother {
    current: f64,
    target: f64,
    alpha: f64,
}

impl ParamSmoother {
    /// Creates a new smoother with initial value and alpha coefficient.
    ///
    /// Non-finite `initial_value` is sanitized to `0.0`. Non-finite `sample_rate`
    /// or `cutoff_hz` (or `sample_rate <= 0.0`) forces `alpha = 1.0`.
    ///
    /// # Parameters
    /// * `initial_value`: Initial value (and initial target).
    /// * `sample_rate`: Sampling rate (fs).
    /// * `cutoff_hz`: Cutoff frequency (fc). Recommended ~20Hz for gains.
    pub fn new(initial_value: f32, sample_rate: f32, cutoff_hz: f32) -> Self {
        let init = if initial_value.is_finite() {
            f64::from(initial_value)
        } else {
            0.0
        };
        let alpha = if sample_rate.is_finite() && sample_rate > 0.0 && cutoff_hz.is_finite() {
            // α = 1 - exp(-2π * fc / fs). `exp` is only evaluated here (off-RT).
            let raw = 1.0
                - (-(2.0 * std::f64::consts::PI * f64::from(cutoff_hz)) / f64::from(sample_rate))
                    .exp();
            if raw.is_finite() {
                raw.clamp(0.0, 1.0)
            } else {
                1.0
            }
        } else {
            1.0
        };

        Self {
            current: init,
            target: init,
            alpha,
        }
    }

    /// Updates the target value of the parameter (ignores non-finite values).
    #[inline]
    pub fn set_target(&mut self, target: f32) {
        if target.is_finite() {
            self.target = f64::from(target);
        }
    }

    /// Jumps immediately to the target value (without smoothing).
    #[inline]
    pub fn snap_to_target(&mut self) {
        if !self.target.is_finite() {
            self.target = 0.0;
        }
        self.current = self.target;
    }

    /// Returns `true` when the accumulator has converged to the target.
    ///
    /// The tolerance is proportional to the target magnitude, so it remains
    /// meaningful for both unity gains and very small calibration factors.
    #[inline]
    pub fn is_settled(&self) -> bool {
        self.settled_at(self.current)
    }

    /// Advances one sample and returns the smoothed value.
    ///
    /// Called per-sample in the output gain smoothing path.
    /// Micro-opt: `#[inline]` eliminates the function-call
    /// overhead for this hot-path 1-pole IIR tick.
    #[inline]
    pub fn tick(&mut self) -> f32 {
        if !self.target.is_finite() {
            self.target = 0.0;
        }
        if !self.current.is_finite() {
            self.current = self.target;
            return self.current as f32;
        }
        if self.settled_at(self.current) {
            self.current = self.target;
        } else {
            let next = self.alpha * self.target + (1.0 - self.alpha) * self.current;
            if !next.is_finite() || next == self.current || self.settled_at(next) {
                // Snap exactly so `peek()` is bit-identical to `target_value()`
                // and the caller can return to the SIMD fast path immediately.
                self.current = self.target;
            } else {
                self.current = next;
                // Fade-to-zero guard (RT-Safety §2.1).
                //
                // With DAZ/FTZ active in MXCSR (set at boot and periodically
                // reaffirmed by the host/runtime processor), actual f32 subnormals
                // (abs < ~1.18e-38) are never created — FPU hardware flushes
                // them to zero automatically.  Therefore this check is not
                // about denormal protection (which DAZ/FTZ already provides).
                //
                // The threshold 1e-15 is ~17 orders of magnitude above the
                // subnormal boundary.  It serves a *sonic* purpose: kill the
                // inaudible tail of the smoother to prevent a theoretically
                // infinite decay when values get so small they no longer
                // produce any audible output (< -300 dBFS).
                if self.current.abs() < 1e-15 {
                    self.current = 0.0;
                }
            }
        }
        self.current as f32
    }

    /// Applies the smoothed gain to a mono block in place.
    ///
    /// When already settled, delegates to the SIMD constant-gain kernel. While
    /// ramping, the accumulator advances per sample in `f64` and snaps exactly
    /// to the target as soon as convergence is reached, so the remainder of the
    /// block uses the fast kernel.
    pub fn apply_block_mono(&mut self, buf: &mut [f32]) {
        if self.is_settled() {
            self.current = self.target;
            if (self.target - 1.0).abs() < 1e-7 {
                return;
            }
            crate::math::dsp::gain::apply_gain_simd(buf, self.target as f32);
            return;
        }

        let mut index = 0usize;
        while index < buf.len() {
            if self.is_settled() {
                self.current = self.target;
                let gain = self.target as f32;
                if (self.target - 1.0).abs() >= 1e-7 {
                    crate::math::dsp::gain::apply_gain_simd(&mut buf[index..], gain);
                }
                return;
            }

            let next = self.alpha * self.target + (1.0 - self.alpha) * self.current;
            let gain = if !next.is_finite() || next == self.current || self.settled_at(next) {
                self.current = self.target;
                self.target as f32
            } else {
                self.current = next;
                next as f32
            };
            buf[index] *= gain;
            index += 1;
        }
    }

    /// Applies the smoothed gain to a stereo block in place.
    ///
    /// Buffers are processed over their common length. See
    /// [`Self::apply_block_mono`] for the settle/snap behavior.
    pub fn apply_block_stereo(&mut self, left: &mut [f32], right: &mut [f32]) {
        let len = left.len().min(right.len());
        if self.is_settled() {
            self.current = self.target;
            if (self.target - 1.0).abs() < 1e-7 {
                return;
            }
            let gain = self.target as f32;
            // SAFETY: both slices are valid for the common length `len`.
            unsafe {
                crate::math::dsp::gain::apply_gain_stereo(
                    &mut left[..len],
                    &mut right[..len],
                    gain,
                );
            }
            return;
        }

        let mut index = 0usize;
        while index < len {
            if self.is_settled() {
                self.current = self.target;
                let gain = self.target as f32;
                if (self.target - 1.0).abs() >= 1e-7 {
                    // SAFETY: both remaining slices are valid and have identical length.
                    unsafe {
                        crate::math::dsp::gain::apply_gain_stereo(
                            &mut left[index..len],
                            &mut right[index..len],
                            gain,
                        );
                    }
                }
                return;
            }

            let next = self.alpha * self.target + (1.0 - self.alpha) * self.current;
            let gain = if !next.is_finite() || next == self.current || self.settled_at(next) {
                self.current = self.target;
                self.target as f32
            } else {
                self.current = next;
                next as f32
            };
            left[index] *= gain;
            right[index] *= gain;
            index += 1;
        }
    }

    #[inline]
    fn settled_at(&self, value: f64) -> bool {
        let tolerance = 1e-6_f64 * self.target.abs().max(1.0);
        (value - self.target).abs() <= tolerance
    }

    /// Returns the current value (last computed).
    #[inline]
    pub fn current_value(&self) -> f32 {
        self.current as f32
    }

    /// Returns the target value.
    #[inline]
    pub fn target_value(&self) -> f32 {
        self.target as f32
    }

    /// Returns the current value (peek).
    #[inline]
    pub fn peek(&self) -> f32 {
        self.current as f32
    }

    /// Returns the IIR coefficient α.
    #[inline]
    pub fn alpha(&self) -> f32 {
        self.alpha as f32
    }

    /// Sets the current value (ignores non-finite values).
    #[inline]
    pub fn set(&mut self, val: f32) {
        if val.is_finite() {
            self.current = f64::from(val);
        }
    }
}

#[cfg(test)]
#[path = "smoother_test.rs"]
mod tests;
