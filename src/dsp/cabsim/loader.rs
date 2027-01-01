// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Robust WAV IR loader: orchestration of parsing, resampling, and normalization.
//!
//! Loading, resampling, and normalization happen **outside** the audio thread.
//! The resulting [`CabSimLoadedIr`](crate::dsp::cabsim::loader::CabSimLoadedIr) is transferred to the RT callback via lock-free SPSC,
//! following the same pattern as `NamResampler` swapping.

use super::adapter::CabSimPairError;
use super::ir_parse;
use super::ir_resample;
use super::level_policy::{
    IrLevelPolicy, apply_ir_level_policy, apply_ir_level_policy_stereo, gain_to_db,
};
use log::info;

use std::path::Path;

/// A mono or stereo WAV IR with physical sample-rate resampling and level policy applied.
///
/// All operations are strictly off-RT.
#[derive(Clone)]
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
        path: impl AsRef<Path>,
        target_rate: u32,
        policy: IrLevelPolicy,
    ) -> Result<Self, CabSimPairError> {
        let path = path.as_ref();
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
    ///
    /// For [`IrLevelPolicy::LegacyNamPlugin`], `policy` is evaluated at
    /// `effective_rate` because [`ir_resample::resample_ir_aligned`] combines
    /// the interpolating resampler (unit-impulse sum `effective_rate / original_rate`)
    /// with the `original_rate / effective_rate` continuous-time integral scale,
    /// yielding a unit DC sum (`1.0`). Applying `LegacyNamPlugin` at
    /// `effective_rate` therefore produces the exact net convolution gain
    /// `10^(-18/20) * 48000 / effective_rate`.
    #[cold]
    pub fn load_from_memory(
        data: &[u8],
        target_rate: u32,
        policy: IrLevelPolicy,
    ) -> Result<Self, CabSimPairError> {
        let (mut left, right, original_rate) = ir_parse::parse_wav_stereo(data)?;
        let needs_resample = target_rate != 0 && target_rate != original_rate;
        let effective_rate = if needs_resample {
            target_rate
        } else {
            original_rate
        };

        let mut right = right;
        if needs_resample {
            if !(ir_parse::MIN_IR_SAMPLE_RATE..=ir_parse::MAX_IR_SAMPLE_RATE)
                .contains(&effective_rate)
            {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!(
                        "IR target sample rate {effective_rate} Hz is outside {}..={} Hz",
                        ir_parse::MIN_IR_SAMPLE_RATE,
                        ir_parse::MAX_IR_SAMPLE_RATE
                    ),
                )
                .into());
            }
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
            if let Some(ch) = right.as_mut() {
                let (res_l, res_r) = ir_resample::resample_ir_stereo_aligned(
                    &left,
                    ch,
                    original_rate,
                    effective_rate,
                )?;
                left = res_l;
                *ch = res_r;
            } else {
                left = ir_resample::resample_ir_aligned(&left, original_rate, effective_rate)?;
            }
        }

        // `resample_ir_aligned` preserves unit-impulse DC sum (1.0): the
        // interpolating resampler's `effective_rate / original_rate` impulse sum
        // cancels the `original_rate / effective_rate` scale. Evaluating at
        // `effective_rate` keeps net LegacyNamPlugin gain at
        // `10^(-18/20) * 48000 / effective_rate`.
        let gain = match right.as_mut() {
            Some(r) => apply_ir_level_policy_stereo(&mut left, r, policy, effective_rate),
            None => apply_ir_level_policy(&mut left, policy, effective_rate),
        };
        let all_finite = left.iter().all(|s| s.is_finite())
            && right
                .as_ref()
                .is_none_or(|r| r.iter().all(|s| s.is_finite()));
        if !all_finite {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "IR level policy produced non-finite sample(s)",
            )
            .into());
        }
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

        Ok(Self {
            samples_l: left,
            samples_r: right,
            sample_rate: effective_rate,
            original_rate,
            policy,
            applied_gain_db,
        })
    }
}

impl std::fmt::Debug for CabSimLoadedIr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CabSimLoadedIr")
            .field("samples_l_len", &self.samples_l.len())
            .field("samples_r_len", &self.samples_r.as_ref().map(Vec::len))
            .field("sample_rate", &self.sample_rate)
            .field("original_rate", &self.original_rate)
            .field("policy", &self.policy)
            .field("applied_gain_db", &self.applied_gain_db)
            .finish()
    }
}

#[cfg(test)]
#[path = "loader_test.rs"]
mod loader_test;
