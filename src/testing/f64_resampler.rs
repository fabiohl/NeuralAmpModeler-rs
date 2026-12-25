// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Independent `f64` linear-phase polyphase sinc oracle for sample-rate conversion.
//!
//! This oracle is intentionally independent from the production
//! [`crate::dsp::resampler::NamResampler`]: it has its own windowed-sinc kernel,
//! its own phase table, and its own center-aligned (zero group-delay) offline
//! alignment. It exists so cross-rate linear-phase or phase-invariant parity
//! tests do not reuse the production resampler as their own reference.
//!
//! Because this filter is linear-phase (symmetric), do not compare its output
//! sample-by-sample against the minimum-phase [`crate::dsp::resampler::NamResampler::new`]:
//! use [`crate::dsp::resampler::NamResampler::new_linear`] or phase-invariant
//! magnitude/RMS metrics. When isolating model parity against a minimum-phase
//! streaming path, wrap the model oracle with the matching minimum-phase
//! resampler (the same pattern used for oversampling half-band filters).
//!
//! The prototype lowpass is evaluated in `f64` and sampled at every rational
//! phase of the reduced rate ratio (`from_rate / to_rate`). For each output
//! sample the corresponding polyphase branch is convolved with the
//! zero-padded input. The symmetric kernel is centered on the output time
//! position, so the continuous-time delay of the conversion is zero; callers
//! only need to exclude the filter's finite edge ringing (`edge_guard_samples`)
//! when comparing streaming output.

use std::f64::consts::PI;

/// Stable identity of the oracle design for parity matrices and receipts.
pub const ORACLE_IDENTITY: &str = "f64-linear-phase-kaiser-sinc-v1";

/// Filter half-width in input samples at unity rate (`from == to`).
pub const TAPS_PER_SIDE: usize = 64;

/// Kaiser window shape parameter (stopband attenuation and transition width).
pub const KAISER_BETA: f64 = 12.0;

/// Fraction of the ideal Nyquist cutoff retained by the prototype filter.
pub const CUTOFF_GUARD: f64 = 0.9;

/// Upper bound on the number of reduced phases to keep the offline table bounded.
const MAX_PHASES: u64 = 65_536;

/// Independent `f64` polyphase windowed-sinc resampler.
#[derive(Debug, Clone)]
pub struct F64PolyphaseResampler {
    from_rate: u32,
    to_rate: u32,
    step_num: u64,
    step_den: u64,
    half_width: usize,
    taps: usize,
    coefficients: Vec<f64>,
}

impl F64PolyphaseResampler {
    /// Creates an oracle for `from_rate -> to_rate`.
    ///
    /// # Errors
    ///
    /// Returns an error when either rate is zero or the reduced phase count
    /// exceeds the offline table bound.
    pub fn new(from_rate: u32, to_rate: u32) -> Result<Self, String> {
        if from_rate == 0 || to_rate == 0 {
            return Err("f64 oracle requires non-zero sample rates".to_string());
        }
        let g = gcd_u64(u64::from(from_rate), u64::from(to_rate));
        let step_num = u64::from(from_rate) / g;
        let step_den = u64::from(to_rate) / g;
        if step_den > MAX_PHASES {
            return Err(format!(
                "f64 oracle phase count {step_den} exceeds limit {MAX_PHASES}"
            ));
        }

        let ratio = f64::from(to_rate) / f64::from(from_rate);
        let phase_scale = ratio.min(1.0);
        let half_width = ((TAPS_PER_SIDE as f64) / phase_scale).ceil() as usize;
        let taps = half_width * 2 + 1;
        let gain = CUTOFF_GUARD * phase_scale;
        let beta_i0 = bessel_i0(KAISER_BETA);

        let mut coefficients = vec![0.0_f64; (step_den as usize) * taps];
        for phase in 0..step_den as usize {
            let frac = phase as f64 / step_den as f64;
            let row = &mut coefficients[phase * taps..(phase + 1) * taps];
            for (j, coefficient) in row.iter_mut().enumerate() {
                let offset = j as isize - half_width as isize;
                let u = frac - offset as f64;
                let distance = u.abs();
                if distance >= half_width as f64 {
                    continue;
                }
                let x = gain * u;
                let sinc = if x == 0.0 {
                    1.0
                } else {
                    let px = PI * x;
                    px.sin() / px
                };
                let window = kaiser_window(distance / half_width as f64, beta_i0);
                *coefficient = gain * sinc * window;
            }
        }

        Ok(Self {
            from_rate,
            to_rate,
            step_num,
            step_den,
            half_width,
            taps,
            coefficients,
        })
    }

    /// Input sample rate of this oracle.
    #[must_use]
    pub const fn from_rate(&self) -> u32 {
        self.from_rate
    }

    /// Output sample rate of this oracle.
    #[must_use]
    pub const fn to_rate(&self) -> u32 {
        self.to_rate
    }

    /// Filter half-width in input samples.
    #[must_use]
    pub const fn half_width_input_samples(&self) -> usize {
        self.half_width
    }

    /// Number of output samples affected by the centered kernel at an edge.
    #[must_use]
    pub fn edge_guard_output_samples(&self) -> usize {
        let scaled = (self.half_width as f64 * f64::from(self.to_rate) / f64::from(self.from_rate))
            .ceil() as usize;
        scaled + 2
    }

    /// Converts a `f64` signal with the independent center-aligned oracle.
    #[must_use]
    pub fn resample_f64(&self, input: &[f64]) -> Vec<f64> {
        if input.is_empty() {
            return Vec::new();
        }
        if self.from_rate == self.to_rate {
            return input.to_vec();
        }
        let out_len = ((input.len() as u128 * u128::from(self.to_rate))
            / u128::from(self.from_rate)) as usize;
        let mut output = Vec::with_capacity(out_len);
        let taps = self.taps;
        let half = self.half_width;
        for m in 0..out_len {
            let pos = (m as u64) * self.step_num;
            let base = (pos / self.step_den) as isize;
            let phase = (pos % self.step_den) as usize;
            let row = &self.coefficients[phase * taps..(phase + 1) * taps];
            let mut acc = 0.0_f64;
            for (j, coefficient) in row.iter().enumerate() {
                let index = base + j as isize - half as isize;
                if index >= 0 && (index as usize) < input.len() {
                    acc += coefficient * input[index as usize];
                }
            }
            output.push(acc);
        }
        output
    }

    /// Converts an `f32` signal in `f64` arithmetic and casts the result to `f32`.
    #[must_use]
    pub fn resample_f32(&self, input: &[f32]) -> Vec<f32> {
        let widened: Vec<f64> = input.iter().map(|&sample| f64::from(sample)).collect();
        self.resample_f64(&widened)
            .into_iter()
            .map(|sample| sample as f32)
            .collect()
    }
}

/// Convenience `f32 -> f32` conversion using a fresh independent oracle.
#[must_use]
pub fn resample_f32(signal: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    F64PolyphaseResampler::new(from_rate, to_rate)
        .expect("valid sample rates for f64 oracle")
        .resample_f32(signal)
}

/// Convenience `f64 -> f64` conversion using a fresh independent oracle.
#[must_use]
pub fn resample_f64(signal: &[f64], from_rate: u32, to_rate: u32) -> Vec<f64> {
    F64PolyphaseResampler::new(from_rate, to_rate)
        .expect("valid sample rates for f64 oracle")
        .resample_f64(signal)
}

/// Edge-guard length in output samples for a conversion between these rates.
#[must_use]
pub fn edge_guard_samples(from_rate: u32, to_rate: u32) -> usize {
    F64PolyphaseResampler::new(from_rate, to_rate)
        .expect("valid sample rates for f64 oracle")
        .edge_guard_output_samples()
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn bessel_i0(x: f64) -> f64 {
    let half = x / 2.0;
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    for k in 1..=64 {
        term *= (half / k as f64).powi(2);
        sum += term;
        if term <= sum * 1e-17 {
            break;
        }
    }
    sum
}

fn kaiser_window(normalized_distance: f64, beta_i0: f64) -> f64 {
    let squared = normalized_distance * normalized_distance;
    if squared >= 1.0 {
        0.0
    } else {
        bessel_i0(KAISER_BETA * (1.0 - squared).sqrt()) / beta_i0
    }
}
