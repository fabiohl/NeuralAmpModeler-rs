// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Robust WAV IR loader: orchestration of parsing, resampling, and normalization.
//!
//! Loading, resampling, and normalization happen **outside** the audio thread.
//! The resulting `CabSimIr` is transferred to the RT callback via lock-free SPSC,
//! following the same pattern as `NamResampler` swapping.

use super::ir_parse;
use super::ir_resample;
use super::level_policy::{
    IrLevelPolicy, apply_ir_level_policy, apply_ir_level_policy_stereo, gain_to_db,
};
use log::{debug, info};

use std::io;
use std::path::Path;

/// A loaded impulse response ready for convolution.
///
/// All memory is pre-allocated at load time (outside the audio thread).
/// The struct holds the resampled, normalized mono samples alongside
/// the original metadata needed for convolution setup.
pub struct CabSimIr {
    /// Mono IR samples (f32).
    pub samples: Vec<f32>,
    /// Sample rate of the IR after resampling (i.e., the effective rate of `samples`).
    pub sample_rate: u32,
    /// Sample rate of the original WAV file (before resampling, if applicable).
    pub original_rate: u32,
    /// Whether the IR was normalized (peak = 1.0).
    pub normalized: bool,
}

impl CabSimIr {
    /// Loads a mono WAV impulse response from `path`.
    ///
    /// Supported formats: PCM16, PCM24, IEEE float32.
    ///
    /// # Parameters
    /// - `path`: path to the `.wav` file.
    /// - `target_rate`: desired sample rate after resampling. If 0, no resampling.
    /// - `normalize`: if true, normalize samples so peak amplitude = 1.0.
    ///
    /// # Errors
    /// Returns `io::Error` on I/O failures, invalid headers, unsupported formats,
    /// or resampling errors. Never panics.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::path::Path;
    /// use neural_amp_modeler_rs::dsp::cabsim::loader::CabSimIr;
    ///
    /// let ir = CabSimIr::load(Path::new("path/to/ir.wav"), 48000, true)
    ///     .expect("Failed to load impulse response");
    /// assert_eq!(ir.sample_rate, 48000);
    /// ```
    #[cold]
    pub fn load(path: &Path, target_rate: u32, normalize: bool) -> io::Result<Box<Self>> {
        let data = ir_parse::read_file(path)?;
        let file_size_bytes = data.len();
        info!(
            "[Loader] Loading IR from \"{}\" (size: {} bytes, target_rate={} Hz, normalize={})",
            path.display(),
            file_size_bytes,
            target_rate,
            normalize
        );
        Self::load_from_memory(&data, target_rate, normalize)
    }

    /// Loads a mono WAV impulse response directly from in-memory `data`.
    ///
    /// # Parameters
    /// - `data`: byte slice containing raw `.wav` data.
    /// - `target_rate`: desired sample rate after resampling. If 0, no resampling.
    /// - `normalize`: if true, normalize samples so peak amplitude = 1.0.
    #[cold]
    pub fn load_from_memory(
        data: &[u8],
        target_rate: u32,
        normalize: bool,
    ) -> io::Result<Box<Self>> {
        let file_size_bytes = data.len();
        let (samples, original_rate) = ir_parse::parse_wav(data)?;

        let mut samples = if target_rate != 0 && target_rate != original_rate {
            info!(
                "[Loader] IR resampling: {} Hz -> {} Hz",
                original_rate, target_rate
            );
            ir_resample::resample(&samples, original_rate, target_rate)?
        } else {
            samples
        };

        let effective_rate = if target_rate != 0 && target_rate != original_rate {
            target_rate
        } else {
            original_rate
        };

        let normalized = if normalize {
            let was_normalized = Self::normalize_in_place(&mut samples);
            if was_normalized {
                info!("[Loader] IR normalized to peak 1.0");
            } else {
                debug!("[Loader] IR normalization skipped (peak already ~1.0 or zero)");
            }
            was_normalized
        } else {
            false
        };

        info!(
            "[Loader] IR loaded successfully: {} samples, {} Hz (original: {} Hz, mono, {} bytes, normalized={})",
            samples.len(),
            effective_rate,
            original_rate,
            file_size_bytes,
            normalized
        );

        Ok(Box::new(Self {
            samples,
            sample_rate: effective_rate,
            original_rate,
            normalized,
        }))
    }

    /// Normalizes samples in-place so the absolute peak becomes 1.0.
    ///
    /// Returns `true` if normalization was applied (peak > 0).
    /// If all samples are zero, they are left unchanged and returns `false`.
    fn normalize_in_place(samples: &mut [f32]) -> bool {
        let peak = samples.iter().fold(0.0f32, |acc, &s| acc.max(s.abs()));

        if peak <= 0.0 || peak >= 1.0 && (peak - 1.0).abs() < f32::EPSILON {
            return false;
        }

        let gain = 1.0 / peak;
        for s in samples.iter_mut() {
            *s *= gain;
        }
        true
    }

    /// Resamples `input` from `input_rate` to `output_rate` using the polyphase resampler.
    ///
    /// Public delegate to `ir_resample::resample` — preserved for external consumers
    /// (e.g. downstream integration test suites).
    pub fn resample(input: &[f32], input_rate: u32, output_rate: u32) -> io::Result<Vec<f32>> {
        ir_resample::resample(input, input_rate, output_rate)
    }
}

/// A WAV IR loaded with physical sample-rate resampling and level normalization.
///
/// Unlike the legacy [`CabSimIr`], this struct supports stereo IRs, applies
/// [`IrLevelPolicy`] and reports the exact scalar gain. All operations are
/// strictly off-RT.
#[non_exhaustive]
pub struct CabSimLoadedIr {
    /// Deinterleaved left (or mono) channel at `sample_rate`.
    pub samples_l: Vec<f32>,
    /// Deinterleaved right channel when the source WAV is stereo.
    pub samples_r: Option<Vec<f32>>,
    /// Effective rate of the returned samples.
    pub sample_rate: u32,
    /// Sample rate of the source WAV before resampling.
    pub original_rate: u32,
    /// Policy applied to the samples.
    pub policy: IrLevelPolicy,
    /// Scalar gain applied by the policy, in dB.
    pub applied_gain_db: f32,
}

impl CabSimLoadedIr {
    /// Loads a mono or stereo WAV IR from `path` (off-RT only).
    #[cold]
    pub fn load_from_path(
        path: &Path,
        target_rate: u32,
        policy: IrLevelPolicy,
    ) -> io::Result<Box<Self>> {
        let data = ir_parse::read_file(path)?;
        info!(
            "[Loader] Loading policy-aware IR from \"{}\" ({} bytes, target_rate={} Hz, policy={})",
            path.display(),
            data.len(),
            target_rate,
            policy
        );
        Self::load_from_memory(&data, target_rate, policy)
    }

    /// Loads a mono or stereo WAV IR from in-memory bytes (off-RT only).
    #[cold]
    pub fn load_from_memory(
        data: &[u8],
        target_rate: u32,
        policy: IrLevelPolicy,
    ) -> io::Result<Box<Self>> {
        let (mut left, right, original_rate) = ir_parse::parse_wav_stereo(data)?;
        let needs_resample = target_rate != 0 && target_rate != original_rate;
        let effective_rate = if needs_resample {
            target_rate
        } else {
            original_rate
        };

        let mut right = right;
        if needs_resample {
            let mut channel_lens = vec![left.len()];
            channel_lens.extend(right.as_ref().map(Vec::len));
            ir_resample::validate_channel_output_capacity(
                &channel_lens,
                original_rate,
                effective_rate,
            )?;
            info!(
                "[Loader] Policy IR resampling: {} Hz -> {} Hz (aligned)",
                original_rate, effective_rate
            );
            left = ir_resample::resample_ir_aligned(&left, original_rate, effective_rate)?;
            if let Some(ch) = right.as_mut() {
                *ch = ir_resample::resample_ir_aligned(ch, original_rate, effective_rate)?;
            }
        }

        let gain = match right.as_mut() {
            Some(r) => apply_ir_level_policy_stereo(&mut left, r, policy, effective_rate),
            None => apply_ir_level_policy(&mut left, policy, effective_rate),
        };
        let applied_gain_db = gain_to_db(gain);

        info!(
            "[Loader] Policy IR loaded: {} samples/ch, {} Hz (original {} Hz, {}, policy={}, gain={:+.2} dB)",
            left.len(),
            effective_rate,
            original_rate,
            if right.is_some() { "stereo" } else { "mono" },
            policy,
            applied_gain_db
        );

        Ok(Box::new(Self {
            samples_l: left,
            samples_r: right,
            sample_rate: effective_rate,
            original_rate,
            policy,
            applied_gain_db,
        }))
    }
}

#[cfg(test)]
#[path = "loader_test.rs"]
mod loader_test;
