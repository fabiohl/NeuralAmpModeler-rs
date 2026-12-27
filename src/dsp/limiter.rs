// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Transparent output safety limiter.
//!
//! Policies:
//! - `OutputLimitPolicy::Off`: pass-through (no sample touched).
//! - `OutputLimitPolicy::Clamp`: branchless `[-1, 1]` clamp with `NaN → 0`.
//! - `OutputLimitPolicy::SoftClip`: first-order residual ADAA whose linear
//!   path is aligned by a Thiran all-pass (`a = 1/3`). The residual
//!   `d(x) = x - f(x)` is exactly zero below `-1.5 dBFS`, so the linear path
//!   stays magnitude-flat (no `-3.9 dB` ADAA droop at Nyquist).
//! - `OutputLimitPolicy::TruePeak`: 4× polyphase detector with a `1.5 ms`
//!   look-ahead delay, linked stereo gain and `-0.5 dBTP` ceiling.
//!
//! The per-sample path performs no allocation, no locking, no logging and no
//! `libm` calls.

use crate::dsp::utils::DelayLine;
use crate::math::activations::tanh::high_fidelity::scalar_tanh_poly;
use crate::math::dsp::gain_lut::exp_poly_f64;

/// Soft-clip threshold (`-1.5 dBFS`) as a linear amplitude.
pub const SOFT_CLIP_THRESHOLD: f64 = 0.841_395_14;
/// Soft-clip ceiling (`-0.1 dBFS`) as a linear amplitude.
pub const SOFT_CLIP_CEILING: f64 = 0.988_553_09;
/// True-peak ceiling (`-0.5 dBTP`) as a linear amplitude.
pub const TRUE_PEAK_CEILING: f64 = 0.944_060_88;
/// True-peak detector look-ahead in seconds.
pub const TRUE_PEAK_LOOKAHEAD_S: f64 = 0.0015;
/// True-peak envelope release time in seconds.
pub const TRUE_PEAK_RELEASE_S: f64 = 0.080;
/// Hard output guard applied after every policy.
const OUTPUT_GUARD: f64 = 0.999;

const TP_PHASES: usize = 4;
const TP_TAPS: usize = 16;
const TP_CENTER: usize = 8;

/// Output protection policy.
#[non_exhaustive]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
pub enum OutputLimitPolicy {
    /// No processing.
    #[default]
    Off,
    /// Hard branchless clamp to `[-1, 1]` (`NaN → 0`).
    Clamp,
    /// Residual ADAA soft clip with a Thiran all-pass linear path.
    SoftClip,
    /// 4× oversampled look-ahead true-peak limiter.
    TruePeak,
}

impl OutputLimitPolicy {
    /// Stable identifier used in configuration and logs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Clamp => "clamp",
            Self::SoftClip => "soft-clip",
            Self::TruePeak => "true-peak",
        }
    }
}

/// Per-channel SoftClip state (`f64`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct SoftClipState {
    prev_x: f64,
    prev_d1: f64,
    ap_x1: f64,
    ap_y1: f64,
}

#[inline]
fn ln_1p(w: f64) -> f64 {
    if w <= 0.0 {
        return 0.0;
    }
    if w >= 1.0 {
        return std::f64::consts::LN_2;
    }
    // ln(1+w) = 2·atanh(w/(2+w)), with |z| ≤ 1/3.
    let z = w / (2.0 + w);
    let z2 = z * z;
    let mut term = z;
    let mut sum = 0.0;
    for k in 0..12 {
        sum += term / (2 * k + 1) as f64;
        term *= z2;
    }
    2.0 * sum
}

#[inline]
fn ln_cosh(u: f64) -> f64 {
    let a = u.abs();
    a - std::f64::consts::LN_2 + ln_1p(exp_poly_f64(-2.0 * a))
}

#[inline]
fn residual(x: f64) -> f64 {
    let a = x.abs();
    if a <= SOFT_CLIP_THRESHOLD {
        return 0.0;
    }
    let width = SOFT_CLIP_CEILING - SOFT_CLIP_THRESHOLD;
    let u = (a - SOFT_CLIP_THRESHOLD) / width;
    let t = f64::from(scalar_tanh_poly(u as f32));
    x.signum() * ((a - SOFT_CLIP_THRESHOLD) - width * t)
}

#[inline]
fn residual_antiderivative(x: f64) -> f64 {
    let a = x.abs();
    if a <= SOFT_CLIP_THRESHOLD {
        return 0.0;
    }
    let width = SOFT_CLIP_CEILING - SOFT_CLIP_THRESHOLD;
    let u = (a - SOFT_CLIP_THRESHOLD) / width;
    0.5 * u * u * width * width - width * width * ln_cosh(u)
}

impl SoftClipState {
    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let d1 = residual_antiderivative(x);
        let dx = x - self.prev_x;
        let adaa = if dx.abs() < 1e-5 {
            residual(0.5 * (x + self.prev_x))
        } else {
            (d1 - self.prev_d1) / dx
        };
        self.prev_x = x;
        self.prev_d1 = d1;

        let third: f64 = 1.0 / 3.0;
        let y_ap = third.mul_add(x, self.ap_x1 - third * self.ap_y1);
        self.ap_x1 = x;
        self.ap_y1 = y_ap;
        (y_ap - adaa).clamp(-OUTPUT_GUARD, OUTPUT_GUARD)
    }
}

/// RT-safe output limiter with pre-allocated look-ahead storage.
pub struct OutputLimiter {
    policy: OutputLimitPolicy,
    sample_rate: u32,
    soft: [SoftClipState; 2],
    delay: [DelayLine<f32>; 2],
    hist: [[f64; TP_TAPS]; 2],
    hist_pos: usize,
    coeffs: [[f32; TP_TAPS]; TP_PHASES],
    tp_env: f64,
    tp_gain: f64,
    tp_env_decay: f64,
    tp_delay: usize,
}

impl OutputLimiter {
    /// Creates an `Off` limiter sized for `sample_rate` (off-RT allocation).
    #[cold]
    pub fn new(sample_rate: u32) -> Self {
        let fs = sample_rate.max(1);
        let tp_delay = ((TRUE_PEAK_LOOKAHEAD_S * f64::from(fs)).round() as usize).max(1);
        let mut limiter = Self {
            policy: OutputLimitPolicy::Off,
            sample_rate: fs,
            soft: [SoftClipState::default(); 2],
            delay: [
                DelayLine::with_capacity(tp_delay, tp_delay),
                DelayLine::with_capacity(tp_delay, tp_delay),
            ],
            hist: [[0.0; TP_TAPS]; 2],
            hist_pos: 0,
            coeffs: [[0.0; TP_TAPS]; TP_PHASES],
            tp_env: 0.0,
            tp_gain: 1.0,
            tp_env_decay: 0.0,
            tp_delay,
        };
        limiter.recompute_off_rt();
        limiter
    }

    /// Creates a limiter with a specific policy.
    #[cold]
    pub fn with_policy(sample_rate: u32, policy: OutputLimitPolicy) -> Self {
        let mut limiter = Self::new(sample_rate);
        limiter.policy = policy;
        limiter
    }

    fn recompute_off_rt(&mut self) {
        let fs = f64::from(self.sample_rate);
        self.tp_env_decay = (-1.0 / (TRUE_PEAK_RELEASE_S * fs)).exp();
        let mut coeffs = [[0.0f32; TP_TAPS]; TP_PHASES];
        for (p, phase) in coeffs.iter_mut().enumerate() {
            let frac = p as f64 / TP_PHASES as f64;
            let mut sum = 0.0f64;
            for (k, c) in phase.iter_mut().enumerate() {
                let tau = TP_CENTER as f64 - k as f64 - frac;
                let sinc = if tau.abs() < 1e-12 {
                    1.0
                } else {
                    (std::f64::consts::PI * tau).sin() / (std::f64::consts::PI * tau)
                };
                let window = 0.5 + 0.5 * (std::f64::consts::PI * tau / TP_CENTER as f64).cos();
                let v = sinc * window;
                *c = v as f32;
                sum += v;
            }
            if sum.abs() > 1e-12 {
                for c in phase.iter_mut() {
                    *c /= sum as f32;
                }
            }
        }
        self.coeffs = coeffs;
    }

    /// Changes the active policy, resetting filter/detector state (RT-safe).
    #[inline]
    pub fn set_policy(&mut self, policy: OutputLimitPolicy) {
        if policy != self.policy {
            self.policy = policy;
            self.reset();
        }
    }

    /// Returns the active policy.
    #[inline]
    pub const fn policy(&self) -> OutputLimitPolicy {
        self.policy
    }

    /// Resizes look-ahead storage after a sample-rate change (off-RT only).
    #[cold]
    pub fn set_sample_rate_off_rt(&mut self, sample_rate: u32) {
        let fs = sample_rate.max(1);
        if fs != self.sample_rate {
            self.sample_rate = fs;
            self.tp_delay = ((TRUE_PEAK_LOOKAHEAD_S * f64::from(fs)).round() as usize).max(1);
            self.delay[0] = DelayLine::with_capacity(self.tp_delay, self.tp_delay);
            self.delay[1] = DelayLine::with_capacity(self.tp_delay, self.tp_delay);
            self.recompute_off_rt();
        }
        self.reset();
    }

    /// Clears all filter, detector and delay state.
    #[inline]
    pub fn reset(&mut self) {
        self.soft = [SoftClipState::default(); 2];
        self.delay[0].reset();
        self.delay[1].reset();
        self.hist = [[0.0; TP_TAPS]; 2];
        self.hist_pos = 0;
        self.tp_env = 0.0;
        self.tp_gain = 1.0;
    }

    /// Sample rate this limiter was sized for.
    #[inline]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Reported algorithmic latency in samples (`0` except `TruePeak`).
    #[inline]
    pub fn latency_samples(&self) -> u32 {
        match self.policy {
            OutputLimitPolicy::TruePeak => self.tp_delay as u32,
            _ => 0,
        }
    }

    /// Processes one mono sample.
    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let mut buf = [x];
        self.process_block_mono(&mut buf);
        buf[0]
    }

    /// Processes a mono buffer in place.
    pub fn process_block_mono(&mut self, buf: &mut [f32]) {
        match self.policy {
            OutputLimitPolicy::Off => {}
            OutputLimitPolicy::Clamp => {
                for s in buf {
                    *s = sanitize_clamp(*s);
                }
            }
            OutputLimitPolicy::SoftClip => {
                for s in buf {
                    let x = if s.is_finite() { f64::from(*s) } else { 0.0 };
                    *s = self.soft[0].process(x) as f32;
                }
            }
            OutputLimitPolicy::TruePeak => {
                for s in buf {
                    let x = if s.is_finite() { f64::from(*s) } else { 0.0 };
                    self.delay[0].push(x as f32);
                    let detector = self.detect_peak(0, x);
                    let delayed = f64::from(self.delay[0].pop());
                    *s = (delayed * self.tp_gain_step(detector)).clamp(-OUTPUT_GUARD, OUTPUT_GUARD)
                        as f32;
                }
            }
        }
    }

    /// Processes a stereo pair in place with a linked true-peak gain.
    pub fn process_block_stereo(&mut self, left: &mut [f32], right: &mut [f32]) {
        match self.policy {
            OutputLimitPolicy::Off => {}
            OutputLimitPolicy::Clamp => {
                for (l, r) in left.iter_mut().zip(right.iter_mut()) {
                    *l = sanitize_clamp(*l);
                    *r = sanitize_clamp(*r);
                }
            }
            OutputLimitPolicy::SoftClip => {
                for (l, r) in left.iter_mut().zip(right.iter_mut()) {
                    let xl = if l.is_finite() { f64::from(*l) } else { 0.0 };
                    let xr = if r.is_finite() { f64::from(*r) } else { 0.0 };
                    *l = self.soft[0].process(xl) as f32;
                    *r = self.soft[1].process(xr) as f32;
                }
            }
            OutputLimitPolicy::TruePeak => {
                for (l, r) in left.iter_mut().zip(right.iter_mut()) {
                    let xl = if l.is_finite() { f64::from(*l) } else { 0.0 };
                    let xr = if r.is_finite() { f64::from(*r) } else { 0.0 };
                    self.delay[0].push(xl as f32);
                    self.delay[1].push(xr as f32);
                    let det = self.detect_peak(0, xl).max(self.detect_peak(1, xr));
                    let gain = self.tp_gain_step(det);
                    let dl = f64::from(self.delay[0].pop());
                    let dr = f64::from(self.delay[1].pop());
                    *l = (dl * gain).clamp(-OUTPUT_GUARD, OUTPUT_GUARD) as f32;
                    *r = (dr * gain).clamp(-OUTPUT_GUARD, OUTPUT_GUARD) as f32;
                }
            }
        }
    }

    #[inline]
    fn detect_peak(&mut self, channel: usize, x: f64) -> f64 {
        if channel == 0 {
            self.hist_pos = (self.hist_pos + 1) % TP_TAPS;
        }
        self.hist[channel][self.hist_pos] = x;
        let mut peak = x.abs();
        for phase in &self.coeffs[1..] {
            let mut acc = 0.0f64;
            for (k, &c) in phase.iter().enumerate() {
                let idx = (self.hist_pos + TP_TAPS - k) % TP_TAPS;
                acc += f64::from(c) * self.hist[channel][idx];
            }
            peak = peak.max(acc.abs());
        }
        peak
    }

    #[inline]
    fn tp_gain_step(&mut self, detector: f64) -> f64 {
        self.tp_env = if detector > self.tp_env {
            detector
        } else {
            self.tp_env * self.tp_env_decay
        };
        let target = if self.tp_env > TRUE_PEAK_CEILING {
            TRUE_PEAK_CEILING / self.tp_env
        } else {
            1.0
        };
        if target < self.tp_gain {
            self.tp_gain = target;
        } else {
            self.tp_gain += (target - self.tp_gain) * (1.0 - self.tp_env_decay);
        }
        self.tp_gain.clamp(0.0, 1.0)
    }
}

impl std::fmt::Debug for OutputLimiter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OutputLimiter")
            .field("policy", &self.policy)
            .field("sample_rate", &self.sample_rate)
            .field("tp_delay", &self.tp_delay)
            .field("tp_env", &self.tp_env)
            .field("tp_gain", &self.tp_gain)
            .finish()
    }
}

impl Default for OutputLimiter {
    fn default() -> Self {
        Self::new(48_000)
    }
}

#[inline]
fn sanitize_clamp(x: f32) -> f32 {
    if x.is_nan() { 0.0 } else { x.clamp(-1.0, 1.0) }
}

#[cfg(test)]
#[path = "limiter_test.rs"]
mod limiter_test;
