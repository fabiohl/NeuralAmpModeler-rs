// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Cabinet IR level policies with continuous, sample-rate-independent gain.
//!
//! A guitar speaker is band-limited well below Nyquist, so an IR sampled while
//! preserving `H_c(f)` obeys `h[n] = h_c(n/f_s) / f_s`. Normalizing `Σ|h[n]|²`
//! to one therefore still shifts the gain by `+3.01 dB` when the rate doubles.
//! The continuous-energy formulation used here normalizes the *analog* energy
//! instead:
//!
//! ```text
//! g = sqrt(B_REF / f_s) / ||W * h||₂
//! ```
//!
//! where `W` is the ITU-R BS.1770-4 K-weighting filter for
//! [`IrLevelPolicy::LoudnessNormalized`] or the identity for
//! [`IrLevelPolicy::RmsNormalized`]. The result is invariant to sample rate and
//! phase, and the scalar gain is applied once off-RT (zero RT cost).
//!
//! Stereo IRs always receive a single linked scalar derived from the mean
//! energy of both channels; normalizing L and R independently would destroy
//! intentional dual-mic or room level differences.

/// Reference continuous bandwidth in Hz.
///
/// Calibrated on canonical `4×12` cabinet IRs at `48 kHz` so a unit-energy IR
/// lands near `0 dB` relative to the `-18 LUFS` playback reference.
pub const IR_LEVEL_REFERENCE_BANDWIDTH_HZ: f64 = 48_000.0;

/// Level policy applied to a cabinet impulse response before convolution.
#[non_exhaustive]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "kebab-case")]
pub enum IrLevelPolicy {
    /// Continuous K-weighted loudness normalization (ITU-R BS.1770-4).
    #[default]
    LoudnessNormalized,
    /// Continuous flat RMS normalization (`sqrt(B_REF / f_s) / ||h||₂`).
    RmsNormalized,
    /// Preserve the WAV amplitude after physically correct resampling.
    Preserved,
    /// Legacy peak normalization (`max|h| = 1`); phase and rate dependent.
    PeakNormalized,
    /// Legacy `NeuralAmpModelerPlugin` scaling: `10^(-18/20) * 48000 / f_s`.
    LegacyNamPlugin,
}

impl IrLevelPolicy {
    /// Stable kebab-case identifier used in state serialization and logs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LoudnessNormalized => "loudness-normalized",
            Self::RmsNormalized => "rms-normalized",
            Self::Preserved => "preserved",
            Self::PeakNormalized => "peak-normalized",
            Self::LegacyNamPlugin => "legacy-nam-plugin",
        }
    }

    /// Compact label for a GUI badge or selector.
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::LoudnessNormalized => "Loudness",
            Self::RmsNormalized => "RMS",
            Self::Preserved => "Preserved",
            Self::PeakNormalized => "Peak",
            Self::LegacyNamPlugin => "Legacy",
        }
    }

    /// Cycles to the next policy in UI order.
    pub const fn next(self) -> Self {
        match self {
            Self::LoudnessNormalized => Self::RmsNormalized,
            Self::RmsNormalized => Self::Preserved,
            Self::Preserved => Self::PeakNormalized,
            Self::PeakNormalized => Self::LegacyNamPlugin,
            Self::LegacyNamPlugin => Self::LoudnessNormalized,
        }
    }

    /// Encodes the policy as `u8` for lock-free atomic storage.
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::LoudnessNormalized => 0,
            Self::RmsNormalized => 1,
            Self::Preserved => 2,
            Self::PeakNormalized => 3,
            Self::LegacyNamPlugin => 4,
        }
    }

    /// Decodes an atomic `u8` back to [`IrLevelPolicy`], defaulting to loudness.
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::RmsNormalized,
            2 => Self::Preserved,
            3 => Self::PeakNormalized,
            4 => Self::LegacyNamPlugin,
            _ => Self::LoudnessNormalized,
        }
    }
}

impl std::fmt::Display for IrLevelPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One synthesized biquad in transposed direct form II (`f64` state).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0.mul_add(x, self.z1);
        self.z1 = self.b1.mul_add(x, self.z2 - self.a1 * y);
        self.z2 = self.b2.mul_add(x, -self.a2 * y);
        y
    }
}

/// K-weighting pair synthesized by bilinear transform for any sample rate.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct KWeighting {
    shelf: Biquad,
    high_pass: Biquad,
}

impl KWeighting {
    /// Synthesizes both BS.1770-4 stages (see ITU-R BS.1770-4 Tables 1–2).
    #[cold]
    fn new(sample_rate: f64) -> Self {
        // Stage 1: +4 dB high shelf.
        let f0 = 1_681.974_450_955_533;
        let gain_db = 3.999_843_853_973_347;
        let q = 0.707_175_236_955_419_6;
        let k = (std::f64::consts::PI * f0 / sample_rate).tan();
        let vh = 10_f64.powf(gain_db / 20.0);
        let vb = vh.powf(0.499_666_774_154_541_6);
        let a0 = 1.0 + k / q + k * k;
        let shelf = Biquad {
            b0: (vh + vb * k / q + k * k) / a0,
            b1: 2.0 * (k * k - vh) / a0,
            b2: (vh - vb * k / q + k * k) / a0,
            a1: 2.0 * (k * k - 1.0) / a0,
            a2: (1.0 - k / q + k * k) / a0,
            z1: 0.0,
            z2: 0.0,
        };

        // Stage 2: RLB high-pass.
        let f0 = 38.135_470_876_024_44;
        let q = 0.500_327_037_323_877_3;
        let k = (std::f64::consts::PI * f0 / sample_rate).tan();
        let a0 = 1.0 + k / q + k * k;
        let high_pass = Biquad {
            b0: 1.0,
            b1: -2.0,
            b2: 1.0,
            a1: 2.0 * (k * k - 1.0) / a0,
            a2: (1.0 - k / q + k * k) / a0,
            z1: 0.0,
            z2: 0.0,
        };

        Self { shelf, high_pass }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        self.high_pass.process(self.shelf.process(x))
    }
}

#[inline]
fn channel_energy(samples: &[f32], use_k_weighting: bool, sample_rate: u32) -> f64 {
    let mut weight = use_k_weighting.then(|| KWeighting::new(f64::from(sample_rate.max(1))));
    let mut energy = 0.0f64;
    for &sample in samples {
        let x = f64::from(sample);
        if !x.is_finite() {
            continue;
        }
        let y = match weight.as_mut() {
            Some(w) => w.process(x),
            None => x,
        };
        energy += y * y;
    }
    energy
}

#[inline]
fn peak_of(samples: &[f32]) -> f64 {
    samples
        .iter()
        .fold(0.0f64, |acc, &s| acc.max(f64::from(s).abs()))
}

fn policy_gain(energy_mean: f64, peak: f64, policy: IrLevelPolicy, target_rate: u32) -> f64 {
    let rate = f64::from(target_rate.max(1));
    match policy {
        IrLevelPolicy::LoudnessNormalized => norm_gain(energy_mean.sqrt(), rate),
        IrLevelPolicy::RmsNormalized => norm_gain(energy_mean.sqrt(), rate),
        IrLevelPolicy::Preserved => 1.0,
        IrLevelPolicy::PeakNormalized => {
            if peak.is_finite() && peak > 0.0 {
                1.0 / peak
            } else {
                1.0
            }
        }
        IrLevelPolicy::LegacyNamPlugin => {
            10_f64.powf(-18.0 / 20.0) * (IR_LEVEL_REFERENCE_BANDWIDTH_HZ / rate)
        }
    }
}

#[inline]
fn norm_gain(norm: f64, rate: f64) -> f64 {
    if !norm.is_finite() || norm < 1e-9 {
        return 1.0;
    }
    (IR_LEVEL_REFERENCE_BANDWIDTH_HZ / rate).sqrt() / norm
}

#[inline]
fn scale_in_place(samples: &mut [f32], gain: f64) {
    let gain = gain as f32;
    for sample in samples {
        *sample *= gain;
    }
}

/// Applies `policy` to a mono IR at `target_rate`, returning the linear gain.
#[cold]
pub fn apply_ir_level_policy(samples: &mut [f32], policy: IrLevelPolicy, target_rate: u32) -> f32 {
    let energy_mean = channel_energy(
        samples,
        matches!(policy, IrLevelPolicy::LoudnessNormalized),
        target_rate,
    );
    let peak = peak_of(samples);
    let gain = policy_gain(energy_mean, peak, policy, target_rate);
    scale_in_place(samples, gain);
    gain as f32
}

/// Applies one linked `policy` gain to both stereo channels, returning the gain.
#[cold]
pub fn apply_ir_level_policy_stereo(
    left: &mut [f32],
    right: &mut [f32],
    policy: IrLevelPolicy,
    target_rate: u32,
) -> f32 {
    let use_k = matches!(policy, IrLevelPolicy::LoudnessNormalized);
    let energy_mean = 0.5
        * (channel_energy(left, use_k, target_rate) + channel_energy(right, use_k, target_rate));
    let peak = peak_of(left).max(peak_of(right));
    let gain = policy_gain(energy_mean, peak, policy, target_rate);
    scale_in_place(left, gain);
    scale_in_place(right, gain);
    gain as f32
}

/// Converts a linear gain to dB for reporting (`-∞` is clamped to `-120 dB`).
#[inline]
pub fn gain_to_db(gain: f32) -> f32 {
    if !gain.is_finite() || gain <= 0.0 {
        return -120.0;
    }
    20.0 * gain.log10()
}

#[cfg(test)]
#[path = "level_policy_test.rs"]
mod level_policy_test;
