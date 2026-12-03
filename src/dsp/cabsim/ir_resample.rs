// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! IR resampling: polyphase sample-rate conversion for impulse responses.
//!
//! Extracted from `loader.rs` (E-RF4).

use crate::dsp::pipeline::MAX_RESAMP_BUF;
use crate::dsp::resampler::NamResampler;
use crate::dsp::sinc_kernel::TAPS_PER_PHASE;

use std::io;

/// Resamples `input` from `input_rate` to `output_rate` using the polyphase resampler.
///
/// This is a batch/offline operation: feeds the entire IR through `NamResampler`
/// and pads with zeros to flush the filter’s delay line.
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
/// The legacy [`CabSimIr::resample`](super::loader::CabSimIr::resample) path
/// preserves raw polyphase output without trimming or scaling. This function
/// instead:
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
        output = output.split_off(skip);
    }
    let scale = f64::from(input_rate) / f64::from(output_rate);
    for sample in &mut output {
        *sample = (f64::from(*sample) * scale) as f32;
    }
    Ok(output)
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
    let mut resampler = NamResampler::new_simple_typed(input_rate, output_rate).map_err(|e| {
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

    let est_len =
        ((input.len() as f64 * output_rate as f64 / input_rate as f64).ceil() as usize) + 256;
    let mut output = Vec::with_capacity(est_len);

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
        output.extend_from_slice(&out_l[..written]);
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
    output.extend_from_slice(&out_l[..written]);

    if output.is_empty() {
        return Err(io::Error::other("IR resample produced no output samples"));
    }

    Ok((output, group_delay))
}

#[cfg(test)]
#[path = "ir_resample_alignment_test.rs"]
mod ir_resample_alignment_test;
