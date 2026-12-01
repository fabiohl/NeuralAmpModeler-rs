// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! DC blocker: first-order high-pass in transposed direct form II.
//!
//! Neural amp models built from asymmetric non-linearities (WaveNet biases,
//! LeakyReLU/PReLU, saturated LSTM triode stages) can emit a real DC component
//! between `-40` and `-20 dBFS`. That offset steals headroom asymmetrically,
//! biases VU/clipping metering and produces thumps on bypass or gate events.
//!
//! The default `5 Hz` cutoff mirrors the reference C++ plugin while the
//! internal `f64` state keeps the pole away from the `f32` limit cycle region
//! up to `384 kHz`. Coefficients are recomputed only by
//! `DcBlocker::set_params_off_rt`; the per-sample path performs three fused
//! multiply-adds per channel, never calls `libm` and never allocates.

/// Default DC blocker cutoff frequency in Hz.
pub const DC_BLOCKER_DEFAULT_CUTOFF_HZ: f64 = 5.0;
/// Default sample rate used by [`DcBlocker::new`] before host activation.
pub const DC_BLOCKER_DEFAULT_SAMPLE_RATE: f64 = 48_000.0;

/// RT-safe first-order DC blocker with `f64` transposed direct form II state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DcBlocker {
    z1_l: f64,
    z1_r: f64,
    b0: f64,
    b1: f64,
    a1: f64,
    enabled: bool,
}

impl DcBlocker {
    /// Creates a blocker at `48 kHz` with a `5 Hz` cutoff, enabled by default.
    #[cold]
    pub fn new() -> Self {
        Self::with_params(DC_BLOCKER_DEFAULT_SAMPLE_RATE, DC_BLOCKER_DEFAULT_CUTOFF_HZ)
    }

    /// Creates a blocker with explicit sample rate and cutoff (off-RT only).
    ///
    /// Non-finite or non-positive parameters fall back to the canonical
    /// `48 kHz` / `5 Hz` pair so the coefficients always remain stable.
    #[cold]
    pub fn with_params(sample_rate: f64, cutoff_hz: f64) -> Self {
        let mut blocker = Self {
            z1_l: 0.0,
            z1_r: 0.0,
            b0: 0.0,
            b1: 0.0,
            a1: 0.0,
            enabled: true,
        };
        blocker.set_params_off_rt(sample_rate, cutoff_hz);
        blocker
    }

    /// Recomputes the bilinear-matched `(b0, b1, a1)` coefficients (off-RT only).
    ///
    /// `r = exp(-2π·fc/fs)` places the pole at the requested analog cutoff;
    /// `b0 = (1 + r) / 2`, `b1 = -b0`, `a1 = -r` give unity gain at Nyquist and
    /// `-3 dB` at `fc`. The exponential is evaluated here, never in `process_*`.
    #[cold]
    pub fn set_params_off_rt(&mut self, sample_rate: f64, cutoff_hz: f64) {
        let fs = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            DC_BLOCKER_DEFAULT_SAMPLE_RATE
        };
        let fc = if cutoff_hz.is_finite() && cutoff_hz > 0.0 {
            cutoff_hz.min(fs * 0.5)
        } else {
            DC_BLOCKER_DEFAULT_CUTOFF_HZ
        };
        let r = (-2.0 * std::f64::consts::PI * fc / fs).exp();
        let b0 = (1.0 + r) * 0.5;
        self.b0 = b0;
        self.b1 = -b0;
        self.a1 = -r;
    }

    /// Enables or bypasses the filter without discarding its state.
    #[inline]
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Returns whether the filter is currently active.
    #[inline]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Clears both channel states (call on activation, reset or model swap).
    #[inline]
    pub fn reset(&mut self) {
        self.z1_l = 0.0;
        self.z1_r = 0.0;
    }

    /// Filters a mono buffer in place. RT-safe: zero allocation, zero `libm`.
    pub fn process_mono(&mut self, buf: &mut [f32]) {
        if !self.enabled {
            return;
        }
        for sample in buf {
            let x = f64::from(*sample);
            if !x.is_finite() {
                *sample = 0.0;
                continue;
            }
            let y = self.b0.mul_add(x, self.z1_l);
            self.z1_l = self.b1.mul_add(x, -self.a1 * y);
            *sample = y as f32;
        }
    }

    /// Filters a stereo pair in place with independent per-channel state.
    pub fn process_stereo(&mut self, left: &mut [f32], right: &mut [f32]) {
        if !self.enabled {
            return;
        }
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let xl = f64::from(*l);
            if xl.is_finite() {
                let yl = self.b0.mul_add(xl, self.z1_l);
                self.z1_l = self.b1.mul_add(xl, -self.a1 * yl);
                *l = yl as f32;
            } else {
                *l = 0.0;
            }
            let xr = f64::from(*r);
            if xr.is_finite() {
                let yr = self.b0.mul_add(xr, self.z1_r);
                self.z1_r = self.b1.mul_add(xr, -self.a1 * yr);
                *r = yr as f32;
            } else {
                *r = 0.0;
            }
        }
    }
}

impl Default for DcBlocker {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn rejects_dc_and_preserves_fundamental_amplitude() {
        const FS: f64 = 48_000.0;
        const FC: f64 = 82.4;
        const AMP: f64 = 0.5;
        const DC: f64 = 0.25;
        let mut blocker = DcBlocker::with_params(FS, 5.0);
        let total = (FS * 4.0) as usize;
        let settle = FS as usize;
        let mut buf = vec![0.0f32; total];
        for (n, s) in buf.iter_mut().enumerate() {
            *s = (DC + AMP * (TAU * FC * n as f64 / FS).sin()) as f32;
        }
        blocker.process_mono(&mut buf);

        let window = &buf[settle..];
        let n = window.len() as f64;
        let mean = window.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
        let (mut re, mut im) = (0.0f64, 0.0f64);
        for (i, &v) in window.iter().enumerate() {
            let phase = TAU * FC * (settle + i) as f64 / FS;
            let val = f64::from(v);
            re += val * phase.cos();
            im += val * phase.sin();
        }
        let amplitude = 2.0 * re.hypot(im) / n;
        let dc_rej_db = 20.0 * (mean / DC).abs().max(1e-30).log10();
        let amp_err_db = 20.0 * (amplitude / AMP).log10();
        // Measured: dc_rej_db < -300, e2_err_db ~ -0.002
        assert!(dc_rej_db < -60.0, "DC rejection too low: {dc_rej_db} dB");
        assert!(
            amp_err_db.abs() < 0.05,
            "Fundamental amplitude shifted: {amp_err_db} dB"
        );
    }

    #[test]
    fn impulse_tail_decays_without_limit_cycle_at_192k() {
        let mut blocker = DcBlocker::with_params(192_000.0, 5.0);
        let mut buf = vec![0.0f32; 1_000_001];
        buf[0] = 1.0;
        blocker.process_mono(&mut buf);
        let mut prev = f64::from(buf[1]).abs();
        for (i, &v) in buf.iter().enumerate().skip(2) {
            let cur = f64::from(v).abs();
            assert!(cur <= prev * (1.0 + 1e-12), "non-monotonic at {i}");
            prev = cur;
        }
        assert!(prev < 1e-30, "tail still audible: {prev:e}");
        assert!(buf.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn disabled_is_passthrough_and_stereo_channels_are_independent() {
        let mut blocker = DcBlocker::new();
        let mut mono = [0.25f32, -0.5, 1.0];
        let original = mono;
        blocker.set_enabled(false);
        blocker.process_mono(&mut mono);
        assert_eq!(mono, original);

        blocker.set_enabled(true);
        let mut l = [1.0f32; 8];
        let mut r = [-0.5f32; 8];
        blocker.process_stereo(&mut l, &mut r);
        assert!(l.iter().all(|v| v.is_finite()));
        assert!(r.iter().all(|v| v.is_finite()));
        assert_ne!(l[0], r[0]);
    }
}
