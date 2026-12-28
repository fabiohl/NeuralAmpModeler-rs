// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Unified noise gate with three host-facing personalities.
//!
//! - [`crate::dsp::noise_gate::NoiseGateMode::ModernMusical`] (default): logarithmic-domain downward
//!   expander with a second-order Butterworth sidechain high-pass at `90 Hz`,
//!   true stereo linking (`key = max(l², r²)`), `5 dB` hysteresis, `6 dB`
//!   soft-knee, configurable ratio and millisecond ballistics. The gain
//!   envelope is delayed by an explicit sample count so the pre-model trigger
//!   lines up with post-model / pre-cabinet attenuation.
//! - [`crate::dsp::noise_gate::NoiseGateMode::EcoSilence`]: sample-rate invariant CPU-saving gate with
//!   millisecond hold/fade times, a cosine fade-in and an explicit
//!   [`crate::dsp::noise_gate::UnifiedNoiseGate::should_skip_inference`] hint.
//! - [`crate::dsp::noise_gate::NoiseGateMode::LegacyNamPlugin`]: bit-exact delegation to the existing
//!   [`crate::dsp::musical_gate::MusicalNoiseGate`] reference expander.
//!
//! Real-time contract:
//! - All buffers (`gains`, gain-envelope delay line, legacy scratch) are
//!   pre-allocated off-RT by [`crate::dsp::noise_gate::UnifiedNoiseGate::new`].
//! - The per-sample path performs no allocation, no locking and no logging.
//! - dB conversion uses pure IEEE-754 `fast_log2_f32` / `fast_exp2_f32`
//!   (bit decomposition of the mantissa plus minimax/Taylor polynomials), so
//!   the gate hot path pulls no `libm` symbols.

use crate::dsp::musical_gate::MusicalNoiseGate;
use crate::dsp::pipeline::MAX_RESAMP_BUF;
use crate::dsp::utils::delay_line::DelayLine;

/// Sidechain high-pass cutoff for [`crate::dsp::noise_gate::NoiseGateMode::ModernMusical`].
pub const MODERN_SIDECHAIN_HPF_HZ: f64 = 90.0;
/// Schmitt-trigger hysteresis for [`crate::dsp::noise_gate::NoiseGateMode::ModernMusical`].
pub const MODERN_HYSTERESIS_DB: f32 = 5.0;
/// Soft-knee width for [`crate::dsp::noise_gate::NoiseGateMode::ModernMusical`].
pub const MODERN_SOFT_KNEE_DB: f32 = 6.0;
/// Default expander ratio for [`crate::dsp::noise_gate::NoiseGateMode::ModernMusical`].
pub const MODERN_DEFAULT_RATIO: f32 = 2.0;
/// Opening (attack) time for [`crate::dsp::noise_gate::NoiseGateMode::ModernMusical`].
pub const MODERN_ATTACK_MS: f32 = 1.0;
/// Hold time before attenuation for [`crate::dsp::noise_gate::NoiseGateMode::ModernMusical`].
pub const MODERN_HOLD_MS: f32 = 45.0;
/// Closing (release) time for [`crate::dsp::noise_gate::NoiseGateMode::ModernMusical`].
pub const MODERN_RELEASE_MS: f32 = 110.0;
/// Power-envelope time constant for the modern detector.
pub const MODERN_DETECT_TIME_SEC: f64 = 0.01;
/// Hold time for [`crate::dsp::noise_gate::NoiseGateMode::EcoSilence`].
pub const ECO_HOLD_MS: f32 = 45.0;
/// Fade-in time for [`crate::dsp::noise_gate::NoiseGateMode::EcoSilence`].
pub const ECO_FADE_IN_MS: f32 = 1.0;
/// Fade-out time for [`crate::dsp::noise_gate::NoiseGateMode::EcoSilence`].
pub const ECO_FADE_OUT_MS: f32 = 12.0;
/// Schmitt-trigger hysteresis for [`crate::dsp::noise_gate::NoiseGateMode::EcoSilence`].
pub const ECO_HYSTERESIS_DB: f32 = 6.0;
/// Fully-closed duration that flags a state-cleanup reopen.
pub const ECO_REOPEN_CLEANUP_MS: f32 = 500.0;
/// Minimum tracked level in dB.
pub const MIN_GATE_LEVEL_DB: f32 = -120.0;
/// Maximum supported alignment latency (samples).
pub const MAX_LATENCY_ALIGN_SAMPLES: usize = 4096;

const MIN_POWER: f64 = 1e-12;
const MAX_POWER: f64 = 1e9;
const LOG2_10: f32 = core::f32::consts::LOG2_10;
const DB_PER_LOG2_POWER: f32 = 3.010_300_1;
const LOG2_PER_DB_AMPLITUDE: f32 = 0.166_096_4;
const SQRT2: f64 = core::f64::consts::SQRT_2;
const PI: f64 = core::f64::consts::PI;

/// Noise gate operating personality.
#[non_exhaustive]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
pub enum NoiseGateMode {
    /// Log-domain musical expander with linked stereo and aligned latency.
    #[default]
    ModernMusical,
    /// Sample-rate invariant CPU-saving gate with `should_skip_inference`.
    EcoSilence,
    /// Bit-exact delegation to [`crate::dsp::musical_gate::MusicalNoiseGate`].
    LegacyNamPlugin,
}

/// `log2(x)` for finite `x > 0` with pure IEEE-754 bit reduction.
///
/// Splits `x = 2^e * m` with `m in [1, 2)`, then evaluates
/// `ln(m) = 2(z + z³/3 + z⁵/5 + z⁷/7 + z⁹/9)` with `z = (m-1)/(m+1) <= 1/3`.
#[inline(always)]
pub(crate) fn fast_log2_f32(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return -128.0;
    }
    let bits = x.to_bits();
    let e = ((bits >> 23) & 0xff) as i32 - 127;
    let m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    let z = (m - 1.0) / (m + 1.0);
    let z2 = z * z;
    let poly = 1.0
        + z2 * ((1.0 / 3.0)
            + z2 * ((1.0 / 5.0) + z2 * ((1.0 / 7.0) + z2 * ((1.0 / 9.0) + z2 * (1.0 / 11.0)))));
    (e as f32) + 2.0 * z * poly * core::f32::consts::LOG2_E
}

/// `2^x` for `x <= 0` with pure IEEE-754 bit reconstruction.
///
/// Reduces `x = n + f` with `n` integer and `f in [0, 1)`, evaluates
/// `2^f = e^(f ln 2)` with a degree-7 Taylor polynomial and rebuilds `2^n`
/// by writing the biased exponent bits directly.
#[inline(always)]
pub(crate) fn fast_exp2_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let x = x.clamp(-126.0, 0.0);
    let mut n = x as i32;
    if x < n as f32 {
        n -= 1;
    }
    let f = x - n as f32;
    let p = 1.0
        + f * (core::f32::consts::LN_2
            + f * (0.240_226_5
                + f * (0.055_504_11
                    + f * (0.009_618_129
                        + f * (0.001_333_355_8 + f * (0.000_154_035_3 + f * 0.000_015_252_5))))));
    let bits = ((n + 127) as u32) << 23;
    p * f32::from_bits(bits)
}

/// `0.5 * (1 - cos(pi * t))` for `t in [0, 1]`, libm-free.
#[inline(always)]
fn s_curve(t: f32) -> f32 {
    let u = (PI as f32) * t.clamp(0.0, 1.0);
    let u2 = u * u;
    let cos = 1.0
        - u2 * (0.5
            - u2 * (0.041_666_668
                - u2 * (0.001_388_888_9
                    - u2 * (0.000_024_801_587
                        - u2 * (0.000_000_275_573_2 - u2 * 0.000_000_002_087_675)))));
    0.5 * (1.0 - cos)
}

/// Second-order Butterworth high-pass in transposed direct form II (`f64`).
#[derive(Debug, Clone, Copy)]
struct BiquadF64 {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    s1: f64,
    s2: f64,
}

impl BiquadF64 {
    fn new() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            s1: 0.0,
            s2: 0.0,
        }
    }

    /// Recomputes bilinear-transformed coefficients for `cutoff_hz`.
    ///
    /// `tan(pi f / fs)` is evaluated with a cubic/quintic Taylor expansion
    /// (`w <= 0.0065` for the supported rates), keeping `libm` out of the
    /// binary entirely.
    #[cold]
    fn prepare(&mut self, sample_rate: u32, cutoff_hz: f64) {
        let fs = sample_rate.max(1) as f64;
        let w = PI * cutoff_hz / fs;
        let w2 = w * w;
        let k = w + w * w2 / 3.0 + 2.0 * w * w2 * w2 / 15.0;
        let k2 = k * k;
        let norm = 1.0 / (1.0 + SQRT2 * k + k2);
        self.b0 = norm;
        self.b1 = -2.0 * norm;
        self.b2 = norm;
        self.a1 = 2.0 * (k2 - 1.0) * norm;
        self.a2 = (1.0 - SQRT2 * k + k2) * norm;
        self.reset();
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.s1 = 0.0;
        self.s2 = 0.0;
    }

    #[inline(always)]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.s1;
        self.s1 = self.b1 * x - self.a1 * y + self.s2;
        self.s2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// Static downward-expander gain reduction in dB (negative), with soft knee.
#[inline(always)]
fn expander_gr_db(level_db: f32, threshold_db: f32, ratio: f32, knee_db: f32) -> f32 {
    if !level_db.is_finite() {
        return 0.0;
    }
    let ratio = ratio.max(1.0);
    let inv = 1.0 - 1.0 / ratio;
    let y = level_db - threshold_db;
    let half = knee_db * 0.5;
    if y >= half {
        0.0
    } else if y <= -half {
        y * inv
    } else {
        let d = y - half;
        -inv * d * d / (2.0 * knee_db.max(1e-6))
    }
}

#[derive(Debug, Clone, Copy)]
struct ModernState {
    hp_l: BiquadF64,
    hp_r: BiquadF64,
    alpha: f64,
    beta: f64,
    envelope: f64,
    ratio: f32,
    max_gr_db: f32,
    attack_step: f32,
    release_step: f32,
    hold_samples: u32,
    hold_counter: u32,
    gr_db: f32,
    open: bool,
}

impl ModernState {
    fn new() -> Self {
        Self {
            hp_l: BiquadF64::new(),
            hp_r: BiquadF64::new(),
            alpha: 0.0,
            beta: 1.0,
            envelope: MIN_POWER,
            ratio: MODERN_DEFAULT_RATIO,
            max_gr_db: 0.0,
            attack_step: 1.0,
            release_step: 1.0,
            hold_samples: 1,
            hold_counter: 0,
            gr_db: 0.0,
            open: false,
        }
    }

    fn reset(&mut self, enabled: bool) {
        self.hp_l.reset();
        self.hp_r.reset();
        self.envelope = MIN_POWER;
        self.hold_counter = 0;
        self.open = false;
        self.gr_db = if enabled { self.max_gr_db } else { 0.0 };
    }
}

struct EcoState {
    phase: EcoPhase,
    open_mult: f32,
    fade_pos: u32,
    hold_counter: u32,
    closed_samples: u32,
    just_reopened: bool,
    fade_in_samples: u32,
    fade_out_samples: u32,
    hold_samples: u32,
    cleanup_samples: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EcoPhase {
    Open,
    FadingIn,
    Closed,
    FadingOut,
}

impl EcoState {
    fn new() -> Self {
        Self {
            phase: EcoPhase::Open,
            open_mult: 1.0,
            fade_pos: 0,
            hold_counter: 0,
            closed_samples: 0,
            just_reopened: false,
            fade_in_samples: 1,
            fade_out_samples: 1,
            hold_samples: 1,
            cleanup_samples: 1,
        }
    }

    fn reset(&mut self) {
        self.phase = EcoPhase::Open;
        self.open_mult = 1.0;
        self.fade_pos = 0;
        self.hold_counter = 0;
        self.closed_samples = 0;
        self.just_reopened = false;
    }
}

/// Unified, host-agnostic noise gate.
pub struct UnifiedNoiseGate {
    mode: NoiseGateMode,
    sample_rate: u32,
    threshold_db: f32,
    enabled: bool,
    latency_align_samples: usize,
    modern: ModernState,
    eco: EcoState,
    legacy: MusicalNoiseGate,
    gain_delay: DelayLine<f32>,
    gains: Box<[f32]>,
    valid_gains: usize,
    last_gr_db: f32,
}

impl UnifiedNoiseGate {
    /// Allocates all per-mode state and scratch off-RT.
    #[cold]
    pub fn new(mode: NoiseGateMode, sample_rate: u32) -> Self {
        let mut gate = Self {
            mode,
            sample_rate: sample_rate.max(1),
            threshold_db: -90.0,
            enabled: false,
            latency_align_samples: 0,
            modern: ModernState::new(),
            eco: EcoState::new(),
            legacy: MusicalNoiseGate::new(sample_rate.max(1)),
            gain_delay: DelayLine::with_capacity(MAX_LATENCY_ALIGN_SAMPLES, 0),
            gains: vec![1.0f32; MAX_RESAMP_BUF].into_boxed_slice(),
            valid_gains: 0,
            last_gr_db: 0.0,
        };
        gate.prepare(sample_rate);
        gate
    }

    /// Recomputes sample-rate constants and resets every mode.
    #[cold]
    #[inline(never)]
    pub fn prepare(&mut self, sample_rate: u32) {
        let sr = sample_rate.max(1);
        self.sample_rate = sr;
        let fs = sr as f64;
        self.modern.hp_l.prepare(sr, MODERN_SIDECHAIN_HPF_HZ);
        self.modern.hp_r.prepare(sr, MODERN_SIDECHAIN_HPF_HZ);
        self.modern.alpha =
            fast_exp2_f32(-1.0 / (MODERN_DETECT_TIME_SEC as f32 * sr as f32)) as f64;
        self.modern.beta = 1.0 - self.modern.alpha;
        self.modern.hold_samples = ((MODERN_HOLD_MS as f64 * 0.001 * fs) as u32).max(1);
        self.eco.hold_samples = ((ECO_HOLD_MS as f64 * 0.001 * fs) as u32).max(1);
        self.eco.fade_in_samples = ((ECO_FADE_IN_MS as f64 * 0.001 * fs) as u32).max(1);
        self.eco.fade_out_samples = ((ECO_FADE_OUT_MS as f64 * 0.001 * fs) as u32).max(1);
        self.eco.cleanup_samples = ((ECO_REOPEN_CLEANUP_MS as f64 * 0.001 * fs) as u32).max(1);
        self.legacy.prepare(sr);
        self.recompute_modern_ballistics();
        self.reset();
    }

    /// Recomputes coefficients only when `sample_rate` changes (cold path).
    #[inline]
    pub fn ensure_sample_rate(&mut self, sample_rate: u32) {
        if sample_rate.max(1) != self.sample_rate {
            self.prepare(sample_rate);
        }
    }

    /// Recomputes the modern expander range and per-sample slew steps.
    fn recompute_modern_ballistics(&mut self) {
        let max_gr = expander_gr_db(
            MIN_GATE_LEVEL_DB,
            self.threshold_db,
            self.modern.ratio,
            MODERN_SOFT_KNEE_DB,
        )
        .max(-96.0);
        self.modern.max_gr_db = max_gr;
        let span = (-max_gr).max(1e-6);
        let fs = self.sample_rate as f32;
        self.modern.attack_step = span / (MODERN_ATTACK_MS * 0.001 * fs).max(1.0);
        self.modern.release_step = span / (MODERN_RELEASE_MS * 0.001 * fs).max(1.0);
    }

    /// Resets every mode to a clean state; RT-safe (no allocations).
    #[inline]
    pub fn reset(&mut self) {
        self.modern.reset(self.enabled);
        self.eco.reset();
        self.legacy.reset();
        self.valid_gains = 0;
        let initial = self.modern_gain_linear(self.modern.gr_db);
        self.gain_delay.reset();
        for _ in 0..self.latency_align_samples {
            self.gain_delay.push(initial);
        }
        self.last_gr_db = 0.0;
    }

    fn modern_gain_linear(&self, gr_db: f32) -> f32 {
        if !self.enabled {
            return 1.0;
        }
        fast_exp2_f32(gr_db * LOG2_PER_DB_AMPLITUDE)
    }

    /// Returns the active mode.
    #[inline]
    pub const fn mode(&self) -> NoiseGateMode {
        self.mode
    }

    /// Switches mode, resetting only the state of the newly selected mode.
    #[inline]
    pub fn set_mode(&mut self, mode: NoiseGateMode) {
        if self.mode == mode {
            return;
        }
        self.mode = mode;
        self.valid_gains = 0;
        match mode {
            NoiseGateMode::ModernMusical => self.modern.reset(self.enabled),
            NoiseGateMode::EcoSilence => self.eco.reset(),
            NoiseGateMode::LegacyNamPlugin => {
                self.legacy
                    .set_threshold(self.threshold_db as f64, self.enabled);
            }
        }
        if mode == NoiseGateMode::LegacyNamPlugin {
            self.last_gr_db = 0.0;
        }
    }

    /// Returns the configured threshold in dB.
    #[inline]
    pub const fn threshold_db(&self) -> f32 {
        self.threshold_db
    }

    /// Sets the threshold in dB and optionally enables the gate.
    #[inline]
    pub fn set_threshold(&mut self, threshold_db: f32, enabled: bool) {
        let clamped = if threshold_db.is_finite() {
            threshold_db.clamp(MIN_GATE_LEVEL_DB, 0.0)
        } else {
            MIN_GATE_LEVEL_DB
        };
        let was_enabled = self.enabled;
        self.threshold_db = clamped;
        self.enabled = enabled;
        self.legacy.set_threshold(clamped as f64, enabled);
        self.recompute_modern_ballistics();
        if enabled != was_enabled {
            self.reset();
        } else if !enabled {
            self.modern.gr_db = 0.0;
            self.eco.reset();
        }
    }

    /// Sets the modern expander ratio (clamped to `>= 1.0`).
    #[inline]
    pub fn set_ratio(&mut self, ratio: f32) {
        self.modern.ratio = if ratio.is_finite() {
            ratio.max(1.0)
        } else {
            1.0
        };
        self.recompute_modern_ballistics();
    }

    /// Sets the number of samples the gain envelope is delayed by.
    ///
    /// Clamped to [`MAX_LATENCY_ALIGN_SAMPLES`]. The delay ring was
    /// pre-allocated, so retargeting never touches the heap.
    #[inline]
    pub fn set_latency_align_samples(&mut self, samples: usize) {
        self.latency_align_samples = samples.min(MAX_LATENCY_ALIGN_SAMPLES);
        self.gain_delay.set_delay(self.latency_align_samples);
    }

    /// Returns the configured alignment latency in samples.
    #[inline]
    pub const fn latency_align_samples(&self) -> usize {
        self.latency_align_samples
    }

    /// Last reported gain reduction in dB (negative; `0.0` when open).
    #[inline]
    pub fn current_gain_reduction_db(&self) -> f32 {
        self.last_gr_db
    }

    /// Whether the gate is currently attenuating more than `0.5 dB`.
    #[inline]
    pub fn is_attenuating(&self, process_mono: bool) -> bool {
        if !self.enabled {
            return false;
        }
        match self.mode {
            NoiseGateMode::LegacyNamPlugin => self.legacy.is_attenuating(process_mono),
            _ => self.last_gr_db < -0.5,
        }
    }

    /// `true` while [`crate::dsp::noise_gate::NoiseGateMode::EcoSilence`] is fully closed, allowing the
    /// host to skip neural inference.
    #[inline]
    pub fn should_skip_inference(&self) -> bool {
        self.enabled && self.mode == NoiseGateMode::EcoSilence && self.eco.phase == EcoPhase::Closed
    }

    /// `true` on the block that reopens an `EcoSilence` gate after it stayed
    /// fully closed for more than [`ECO_REOPEN_CLEANUP_MS`].
    #[inline]
    pub fn just_reopened(&self) -> bool {
        self.eco.just_reopened
    }

    /// Processes pre-model trigger samples into the internal gain scratch.
    #[inline]
    pub fn process_trigger(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        n_samples: usize,
        process_mono: bool,
        trigger_scale: f32,
    ) {
        let n = n_samples
            .min(MAX_RESAMP_BUF)
            .min(in_l.len())
            .min(if process_mono { in_l.len() } else { in_r.len() });
        self.valid_gains = n;
        self.eco.just_reopened = false;
        if n == 0 {
            return;
        }
        match self.mode {
            NoiseGateMode::LegacyNamPlugin => {
                self.legacy.process_trigger_scaled(
                    in_l,
                    in_r,
                    n,
                    process_mono,
                    trigger_scale as f64,
                );
                self.last_gr_db = 0.0;
            }
            NoiseGateMode::ModernMusical => {
                if !self.enabled {
                    return;
                }
                self.process_modern(in_l, in_r, n, process_mono, trigger_scale);
            }
            NoiseGateMode::EcoSilence => {
                if !self.enabled {
                    return;
                }
                self.process_eco(in_l, in_r, n, process_mono, trigger_scale);
            }
        }
    }

    fn process_modern(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        n: usize,
        process_mono: bool,
        trigger_scale: f32,
    ) {
        let scale = if trigger_scale.is_finite() {
            trigger_scale as f64
        } else {
            0.0
        };
        let threshold = self.threshold_db;
        let ratio = self.modern.ratio;
        let m = &mut self.modern;
        let mut env = m.envelope;
        let mut gr = m.gr_db;
        let mut hold = m.hold_counter;
        let mut open = m.open;
        // Sample-by-sample S-curve crossfade ramp during FadingIn / FadingOut transitions.
        let gains = &mut self.gains[..n];

        for (i, gain) in gains.iter_mut().enumerate() {
            let xl = if in_l[i].is_finite() {
                in_l[i] as f64 * scale
            } else {
                0.0
            };
            let xr = if !process_mono && in_r[i].is_finite() {
                in_r[i] as f64 * scale
            } else {
                0.0
            };
            // Sidechain key: stereo-link via max per-channel DC-blocked power.
            let hl = m.hp_l.process(xl);
            let hr = m.hp_r.process(xr);
            let key = if process_mono {
                hl * hl
            } else {
                (hl * hl).max(hr * hr)
            };
            env = (m.alpha * env + m.beta * key).clamp(MIN_POWER, MAX_POWER);
            let level_db = DB_PER_LOG2_POWER * fast_log2_f32(env as f32);

            // Schmitt-trigger hysteresis: remain open until below (threshold - hysteresis) for hold_samples.
            let hold_attached = if open {
                let below_close = level_db < threshold - MODERN_HYSTERESIS_DB;
                if below_close {
                    hold = hold.saturating_add(1);
                } else {
                    hold = 0;
                }
                if below_close && hold >= m.hold_samples {
                    open = false;
                    hold = 0;
                    false
                } else {
                    below_close
                }
            } else {
                if level_db >= threshold {
                    open = true;
                    hold = 0;
                }
                false
            };
            let target = if hold_attached {
                0.0
            } else {
                expander_gr_db(level_db, threshold, ratio, MODERN_SOFT_KNEE_DB).max(m.max_gr_db)
            };

            // Asymmetric attack/release gain slewing followed by look-ahead delay compensation.
            if target > gr {
                gr = (gr + m.attack_step).min(target);
                if gr > 0.0 {
                    gr = 0.0;
                }
            } else if target < gr {
                gr = (gr - m.release_step).max(target).max(m.max_gr_db);
            }
            m.gr_db = gr;

            let raw = fast_exp2_f32(gr * LOG2_PER_DB_AMPLITUDE);
            self.gain_delay.push(raw);
            *gain = self.gain_delay.pop();
        }

        m.envelope = env;
        m.hold_counter = hold;
        m.open = open;
        self.last_gr_db = gr;
    }

    fn process_eco(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        n: usize,
        process_mono: bool,
        trigger_scale: f32,
    ) {
        let scale = trigger_scale as f64;
        // Evaluate block-average power across active channels for the coarse eco FSM.
        let mut sum = 0.0f64;
        for i in 0..n {
            let l = if in_l[i].is_finite() {
                in_l[i] as f64 * scale
            } else {
                0.0
            };
            sum += l * l;
            if !process_mono {
                let r = if in_r[i].is_finite() {
                    in_r[i] as f64 * scale
                } else {
                    0.0
                };
                sum += r * r;
            }
        }
        let denom = if process_mono { n } else { 2 * n };
        let energy = (sum / denom as f64).max(MIN_POWER);
        let level_db = DB_PER_LOG2_POWER * fast_log2_f32(energy as f32);
        let threshold = self.threshold_db;

        // Block-level FSM transitions; Closed saturates up to cleanup_samples to arm just_reopened state resets.
        match self.eco.phase {
            EcoPhase::Open => {
                if level_db < threshold - ECO_HYSTERESIS_DB {
                    self.eco.hold_counter = self.eco.hold_counter.saturating_add(n as u32);
                    if self.eco.hold_counter >= self.eco.hold_samples {
                        self.eco.phase = EcoPhase::FadingOut;
                        self.eco.fade_pos = 0;
                    }
                } else {
                    self.eco.hold_counter = 0;
                }
            }
            EcoPhase::FadingOut => {
                if level_db >= threshold {
                    self.eco.phase = EcoPhase::FadingIn;
                }
            }
            EcoPhase::Closed => {
                self.eco.closed_samples = self
                    .eco
                    .closed_samples
                    .saturating_add(n as u32)
                    .min(self.eco.cleanup_samples);
                if level_db >= threshold {
                    self.eco.phase = EcoPhase::FadingIn;
                    self.eco.fade_pos = 0;
                    self.eco.just_reopened = self.eco.closed_samples >= self.eco.cleanup_samples;
                }
            }
            EcoPhase::FadingIn => {
                if level_db < threshold - ECO_HYSTERESIS_DB {
                    self.eco.phase = EcoPhase::FadingOut;
                }
            }
        }

        // Sample-by-sample S-curve crossfade ramp during FadingIn / FadingOut transitions.
        let gains = &mut self.gains[..n];
        for gain in gains.iter_mut() {
            // Block-level FSM transitions; Closed saturates up to cleanup_samples to arm just_reopened state resets.
            match self.eco.phase {
                EcoPhase::Open => {
                    self.eco.open_mult = 1.0;
                }
                EcoPhase::Closed => {
                    self.eco.open_mult = 0.0;
                }
                EcoPhase::FadingIn => {
                    self.eco.fade_pos = self.eco.fade_pos.saturating_add(1);
                    let t = self.eco.fade_pos as f32 / self.eco.fade_in_samples as f32;
                    self.eco.open_mult = s_curve(t);
                    if self.eco.fade_pos >= self.eco.fade_in_samples {
                        self.eco.phase = EcoPhase::Open;
                        self.eco.open_mult = 1.0;
                        self.eco.closed_samples = 0;
                        self.eco.hold_counter = 0;
                    }
                }
                EcoPhase::FadingOut => {
                    self.eco.fade_pos = self.eco.fade_pos.saturating_add(1);
                    let t = 1.0 - self.eco.fade_pos as f32 / self.eco.fade_out_samples as f32;
                    self.eco.open_mult = s_curve(t);
                    if self.eco.fade_pos >= self.eco.fade_out_samples {
                        self.eco.phase = EcoPhase::Closed;
                        self.eco.open_mult = 0.0;
                        self.eco.fade_pos = 0;
                        self.eco.closed_samples = 0;
                    }
                }
            }
            *gain = self.eco.open_mult;
        }
        self.last_gr_db = if self.eco.open_mult <= 1e-5 {
            -96.0
        } else {
            20.0 * fast_log2_f32(self.eco.open_mult) / LOG2_10
        };
    }

    /// Applies the gains computed by the last [`Self::process_trigger`] call.
    #[inline]
    pub fn apply_gain(
        &self,
        out_l: &mut [f32],
        out_r: &mut [f32],
        n_out: usize,
        process_mono: bool,
    ) {
        if !self.enabled {
            return;
        }
        if self.mode == NoiseGateMode::LegacyNamPlugin {
            self.legacy.apply_gain(out_l, out_r, n_out, process_mono);
            return;
        }
        apply_channel_gain(out_l, &self.gains, self.valid_gains, n_out);
        if !process_mono {
            apply_channel_gain(out_r, &self.gains, self.valid_gains, n_out);
        }
    }

    /// Read-only view of the gains computed in the last block (tests).
    #[cfg(test)]
    pub(crate) fn last_gains(&self, n: usize) -> &[f32] {
        &self.gains[..n.min(MAX_RESAMP_BUF).min(self.valid_gains)]
    }

    /// Modern-state open flag (tests).
    #[cfg(test)]
    pub(crate) fn modern_is_open(&self) -> bool {
        self.modern.open
    }
}

#[inline]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
unsafe fn apply_channel_gain_simd(out: &mut [f32], gains: &[f32], valid_gain: usize, n_out: usize) {
    use crate::arch::simd::*;

    let lim = n_out.min(out.len()).min(MAX_RESAMP_BUF);
    let valid_avail = valid_gain.min(gains.len());
    let valid = lim.min(valid_avail);

    let out_ptr = out.as_mut_ptr();
    let gains_ptr = gains.as_ptr();
    let mut i = 0usize;
    while i + 8 <= valid {
        // SAFETY: `i + 8 <= valid <= lim <= out.len().min(gains.len())`.
        unsafe {
            let yv = _mm256_loadu_ps(out_ptr.add(i));
            let gv = _mm256_loadu_ps(gains_ptr.add(i));
            _mm256_storeu_ps(out_ptr.add(i), _mm256_mul_ps(yv, gv));
        }
        i += 8;
    }
    while i < valid {
        // SAFETY: `i < valid <= lim <= out.len().min(gains.len())`.
        unsafe {
            *out_ptr.add(i) *= *gains_ptr.add(i);
        }
        i += 1;
    }

    if valid < lim {
        let tail = if valid_avail > 0 {
            gains[valid_avail - 1]
        } else {
            1.0
        };
        let gv = _mm256_set1_ps(tail);
        let mut j = valid;
        while j + 8 <= lim {
            // SAFETY: `j + 8 <= lim <= out.len()`.
            unsafe {
                let yv = _mm256_loadu_ps(out_ptr.add(j));
                _mm256_storeu_ps(out_ptr.add(j), _mm256_mul_ps(yv, gv));
            }
            j += 8;
        }
        while j < lim {
            // SAFETY: `j < lim <= out.len()`.
            unsafe {
                *out_ptr.add(j) *= tail;
            }
            j += 1;
        }
    }
}

#[inline]
fn apply_channel_gain(out: &mut [f32], gains: &[f32], valid_gain: usize, n_out: usize) {
    // SAFETY: x86-64-v3 (AVX2) / aarch64 (NEON) baseline guarantees SIMD.
    unsafe {
        apply_channel_gain_simd(out, gains, valid_gain, n_out);
    }
}

impl std::fmt::Debug for UnifiedNoiseGate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UnifiedNoiseGate")
            .field("mode", &self.mode)
            .field("sample_rate", &self.sample_rate)
            .field("threshold_db", &self.threshold_db)
            .field("enabled", &self.enabled)
            .field("latency_align_samples", &self.latency_align_samples)
            .field("valid_gains", &self.valid_gains)
            .field("last_gr_db", &self.last_gr_db)
            .finish()
    }
}

#[cfg(test)]
#[path = "noise_gate_test.rs"]
mod tests;
