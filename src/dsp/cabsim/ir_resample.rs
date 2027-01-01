// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! IR resampling: polyphase sample-rate conversion for impulse responses.
//!
//! Extracted from `loader.rs` (E-RF4).

use crate::dsp::pipeline::MAX_RESAMP_BUF;
use crate::dsp::resampler::NamResampler;
use crate::dsp::sinc_kernel::TAPS_PER_PHASE;

use std::io;

/// Slack added to the analytic output length to absorb the polyphase tail.
const OUTPUT_TAIL_SLACK_FRAMES: u128 = 256;

fn output_overflow_error(input_rate: u32, output_rate: u32) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!("IR resample output length overflows usize ({input_rate} Hz → {output_rate} Hz)"),
    )
}

/// Returns the number of output frames a resample of `input_len` frames from
/// `input_rate` to `output_rate` needs, including the polyphase tail slack.
///
/// Uses checked integer arithmetic only; rejects zero rates and lengths whose
/// result does not fit in `usize`.
pub(crate) fn output_frame_capacity(
    input_len: usize,
    input_rate: u32,
    output_rate: u32,
) -> io::Result<usize> {
    if input_rate == 0 || output_rate == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("IR resample rates must be non-zero ({input_rate} Hz → {output_rate} Hz)"),
        ));
    }
    let frames = (input_len as u128)
        .checked_mul(u128::from(output_rate))
        .ok_or_else(|| output_overflow_error(input_rate, output_rate))?
        .div_ceil(u128::from(input_rate))
        .checked_add(OUTPUT_TAIL_SLACK_FRAMES)
        .ok_or_else(|| output_overflow_error(input_rate, output_rate))?;
    usize::try_from(frames).map_err(|_| output_overflow_error(input_rate, output_rate))
}

/// Validates the aggregate output length of every channel before any channel is
/// resampled, so an overflowing stereo pair is rejected without partial work.
pub(crate) fn validate_channel_output_capacity(
    channel_lens: &[usize],
    input_rate: u32,
    output_rate: u32,
) -> io::Result<()> {
    channel_lens
        .iter()
        .try_fold(0usize, |acc, &len| {
            let capacity = output_frame_capacity(len, input_rate, output_rate)?;
            acc.checked_add(capacity)
                .ok_or_else(|| output_overflow_error(input_rate, output_rate))
        })
        .map(|_| ())
}

fn push_fallible(output: &mut Vec<f32>, src: &[f32]) -> io::Result<()> {
    output.try_reserve(src.len()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::OutOfMemory,
            format!("IR resample could not reserve {} output samples", src.len()),
        )
    })?;
    output.extend_from_slice(src);
    Ok(())
}

/// Resamples `input` from `input_rate` to `output_rate` using the polyphase resampler.
///
/// This is a batch/offline operation: feeds the entire IR through `NamResampler`
/// and pads with zeros to flush the filter’s delay line. Production loading uses
/// [`resample_ir_aligned`]; this raw variant exists for the conformance suite.
#[cfg(test)]
pub(crate) fn resample(input: &[f32], input_rate: u32, output_rate: u32) -> io::Result<Vec<f32>> {
    resample_impl(input, input_rate, output_rate).map(|(output, _)| output)
}

/// Resamples an IR from `input_rate` (Hz) to `output_rate` (Hz), trimming only
/// effectively null leading samples and applying continuous-time rate scaling.
///
/// # Parameters
/// - `input`: mono IR samples at `input_rate` (Hz).
/// - `input_rate`: source sample rate of `input`, in Hz.
/// - `output_rate`: target sample rate of the returned vector, in Hz.
///
/// # Alignment & Scaling Contract
/// This function:
/// 1. Resamples `input` through the polyphase converter (`input_rate` →
///    `output_rate` Hz) and drains the FIR window.
/// 2. Trims only leading output samples whose magnitude is effectively zero
///    (`|x| <= 1e-9 * max_abs`), capped at the unit-impulse probe peak index
///    (in output-rate samples) so neither the causal rising edge before the
///    minimum-phase peak nor intentional IR pre-delay beyond the kernel delay
///    is discarded. The input-rate analytic group delay is not used to trim
///    output samples.
/// 3. Scales every remaining sample by `input_rate / output_rate` (dimensionless)
///    so a continuous-time IR preserves its physical integral/energy across
///    sample rates.
pub fn resample_ir_aligned(
    input: &[f32],
    input_rate: u32,
    output_rate: u32,
) -> io::Result<Vec<f32>> {
    let (mut output, _group_delay) = resample_impl(input, input_rate, output_rate)?;
    let probe_peak = impulse_peak_delay(input_rate, output_rate).unwrap_or(0);
    let max_abs = output
        .iter()
        .fold(0.0f64, |acc, &s| acc.max(f64::from(s).abs()));
    let threshold = 1e-9 * max_abs;
    let leading_null = if max_abs > 0.0 {
        output
            .iter()
            .take_while(|&&s| f64::from(s).abs() <= threshold)
            .count()
    } else {
        0
    };
    let skip = leading_null
        .min(probe_peak)
        .min(output.len().saturating_sub(1));
    if skip > 0 {
        output.drain(..skip);
    }
    let scale = f64::from(input_rate) / f64::from(output_rate);
    for sample in &mut output {
        let scaled = (f64::from(*sample) * scale) as f32;
        if !scaled.is_finite() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "IR resample produced non-finite sample ({input_rate} Hz → {output_rate} Hz)"
                ),
            ));
        }
        *sample = scaled;
    }
    Ok(output)
}

/// Resamples a stereo IR pair jointly, trimming both channels by the same
/// leading-silence skip so inter-channel L–R delay and equal length are preserved.
pub(crate) fn resample_ir_stereo_aligned(
    left: &[f32],
    right: &[f32],
    input_rate: u32,
    output_rate: u32,
) -> io::Result<(Vec<f32>, Vec<f32>)> {
    let (mut out_l, _gd_l) = resample_impl(left, input_rate, output_rate)?;
    let (mut out_r, _gd_r) = resample_impl(right, input_rate, output_rate)?;
    let probe_peak = impulse_peak_delay(input_rate, output_rate).unwrap_or(0);

    let leading_null = |buf: &[f32]| -> usize {
        let max_abs = buf
            .iter()
            .fold(0.0f64, |acc, &s| acc.max(f64::from(s).abs()));
        if max_abs <= 0.0 {
            return 0;
        }
        let threshold = 1e-9 * max_abs;
        buf.iter()
            .take_while(|&&s| f64::from(s).abs() <= threshold)
            .count()
    };

    let skip = leading_null(&out_l)
        .min(leading_null(&out_r))
        .min(probe_peak)
        .min(out_l.len().saturating_sub(1))
        .min(out_r.len().saturating_sub(1));
    if skip > 0 {
        out_l.drain(..skip);
        out_r.drain(..skip);
    }

    let scale = f64::from(input_rate) / f64::from(output_rate);
    for (name, buf) in [("left", &mut out_l), ("right", &mut out_r)] {
        for sample in buf.iter_mut() {
            let scaled = (f64::from(*sample) * scale) as f32;
            if !scaled.is_finite() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "IR stereo resample ({name}) produced non-finite sample ({input_rate} Hz → {output_rate} Hz)"
                    ),
                ));
            }
            *sample = scaled;
        }
    }

    Ok((out_l, out_r))
}

/// Returns the output index of the resampled unit impulse (the kernel peak).
fn impulse_peak_delay(input_rate: u32, output_rate: u32) -> io::Result<usize> {
    if input_rate == output_rate {
        return Ok(0);
    }
    let mut impulse = vec![0.0f32; TAPS_PER_PHASE];
    impulse[0] = 1.0;
    let (probe, _) = resample_impl(&impulse, input_rate, output_rate)?;
    Ok(probe
        .iter()
        .enumerate()
        .fold((0usize, 0.0f32), |(bi, bp), (i, &v)| {
            if v.abs() > bp { (i, v.abs()) } else { (bi, bp) }
        })
        .0)
}

fn resample_impl(input: &[f32], input_rate: u32, output_rate: u32) -> io::Result<(Vec<f32>, f64)> {
    let mut resampler = NamResampler::new(input_rate, output_rate).map_err(|e| {
        io::Error::other(format!(
            "IR resample failed ({} Hz → {} Hz): {}",
            input_rate, output_rate, e
        ))
    })?;
    let group_delay = resampler.input_group_delay();

    // Bounded by both buffers: when downsampling, the output bound exceeds `in_buf`.
    let max_input_chunk =
        NamResampler::max_input_samples_checked(MAX_RESAMP_BUF, input_rate, output_rate)
            .ok_or_else(|| {
                io::Error::other(format!(
                    "IR resample invalid chunk bound ({input_rate} Hz → {output_rate} Hz)"
                ))
            })?
            .min(MAX_RESAMP_BUF);
    if max_input_chunk == 0 {
        return Err(io::Error::other(format!(
            "IR resample computed zero chunk size ({input_rate} Hz → {output_rate} Hz)"
        )));
    }

    let est_len = output_frame_capacity(input.len(), input_rate, output_rate)?;
    let mut output = Vec::new();
    output.try_reserve_exact(est_len).map_err(|_| {
        io::Error::new(
            io::ErrorKind::OutOfMemory,
            format!("IR resample could not reserve {est_len} output samples"),
        )
    })?;

    let mut in_buf = vec![0.0f32; MAX_RESAMP_BUF];
    let mut out_l = vec![0.0f32; MAX_RESAMP_BUF];
    let mut out_r = vec![0.0f32; MAX_RESAMP_BUF];

    let mut pos = 0usize;
    while pos < input.len() {
        let chunk = (input.len() - pos).min(max_input_chunk);
        in_buf[..chunk].copy_from_slice(&input[pos..pos + chunk]);
        let written = resampler
            .process_input_mono(&in_buf[..chunk], &mut out_l, &mut out_r)
            .samples_written;
        push_fallible(&mut output, &out_l[..written])?;
        pos += chunk;
    }

    // Drain the polyphase delay lines with a single zero block. Each phase's
    // FIR window is exactly `TAPS_PER_PHASE` input samples wide, so pushing one
    // window worth of zeros empties it and recovers the full (short) tail; any
    // further zeros are guaranteed-zero padding. Feeding full `MAX_RESAMP_BUF`
    // blocks here would append ~1.048.576 near-silent samples (Finding F-1).
    let flush_len = TAPS_PER_PHASE.min(in_buf.len());
    in_buf[..flush_len].fill(0.0);
    let written = resampler
        .process_input_mono(&in_buf[..flush_len], &mut out_l, &mut out_r)
        .samples_written;
    push_fallible(&mut output, &out_l[..written])?;

    if output.is_empty() {
        return Err(io::Error::other("IR resample produced no output samples"));
    }

    Ok((output, group_delay))
}

#[cfg(test)]
#[path = "ir_resample_alignment_test.rs"]
mod ir_resample_alignment_test;
