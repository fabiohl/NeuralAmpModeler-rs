// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Gate-gain to streaming-output alignment characterization (sprint C5.1, A7).
//!
//! The plugin computes the Musical gate trigger and gains over the host input block and applies
//! them, index by index, to the first `n_out` samples of the streaming resampler output. That output
//! is delayed by the resampler latency, so the gain applied to output sample `k` belongs to input
//! sample `k`, while the audio at `k` belongs to input `k - d`. This probe measures the real delay
//! `d` of the streaming path with a steady tone (phase fit, not a cross-correlation peak, because
//! a sinusoid repeats every period) and quantifies the gate-to-audio mismatch with a
//! burst/silence envelope. It does not change production audio.

use neural_amp_modeler_rs::dsp::musical_gate::MusicalNoiseGate;
use neural_amp_modeler_rs::dsp::resampling::StreamingResampleBuffer;

const MODEL_RATE: u32 = 48_000;
const TONE_HZ: f64 = 1_000.0;
const TONE_AMP: f32 = 0.5;
const QUIET_AMP: f32 = 5e-4;
const GATE_THRESHOLD_DB: f64 = -40.0;
const ENVELOPE_SECONDS: f64 = 0.05;

fn identity_model(in_l: &[f32], in_r: &[f32], out_l: &mut [f32], out_r: &mut [f32]) -> usize {
    let n = in_l.len().min(in_r.len()).min(out_l.len()).min(out_r.len());
    out_l[..n].copy_from_slice(&in_l[..n]);
    out_r[..n].copy_from_slice(&in_r[..n]);
    n
}

fn make_stream(host_rate: u32, block: usize) -> StreamingResampleBuffer {
    StreamingResampleBuffer::new(host_rate, MODEL_RATE, block).expect("streaming adapter")
}

fn phase_of(sig: &[f32], omega: f64, from: usize, to: usize) -> f64 {
    let (mut sin_p, mut cos_p) = (0.0f64, 0.0f64);
    for (k, &s) in sig.iter().enumerate().take(to).skip(from) {
        let theta = omega * k as f64;
        sin_p += f64::from(s) * theta.sin();
        cos_p += f64::from(s) * theta.cos();
    }
    cos_p.atan2(sin_p)
}

fn run_stream(x: &[f32], host_rate: u32, block: usize) -> (Vec<f32>, usize, usize, usize) {
    let mut stream = make_stream(host_rate, block);
    let mut y = vec![0.0f32; x.len()];
    let mut out_r = vec![0.0f32; block];
    let mut out_l = vec![0.0f32; block];
    let (mut pos, mut short, mut underflow_blocks) = (0usize, 0usize, 0usize);
    while pos < x.len() {
        let n = block.min(x.len() - pos);
        let res = stream.process(
            &x[pos..pos + n],
            &x[pos..pos + n],
            &mut out_l[..n],
            &mut out_r[..n],
            identity_model,
        );
        if res.consumed != n || res.written != n {
            short += 1;
        }
        if res.underflow {
            underflow_blocks += 1;
        }
        y[pos..pos + n].copy_from_slice(&out_l[..n]);
        pos += n;
    }
    (
        y,
        stream.latency_samples() as usize,
        short,
        underflow_blocks,
    )
}

fn envelope_input(host_rate: u32, total: usize) -> Vec<f32> {
    let on_off = (ENVELOPE_SECONDS * f64::from(host_rate)) as usize;
    let omega = 2.0 * std::f64::consts::PI * TONE_HZ / f64::from(host_rate);
    (0..total)
        .map(|k| {
            let amp = if (k / on_off).is_multiple_of(2) {
                TONE_AMP
            } else {
                QUIET_AMP
            };
            amp * (omega * k as f64).sin() as f32
        })
        .collect()
}

fn gate_gains(x: &[f32], host_rate: u32, block: usize) -> Vec<f32> {
    let mut gate = MusicalNoiseGate::new(host_rate);
    gate.set_threshold(GATE_THRESHOLD_DB, true);
    let mut gains = vec![1.0f32; x.len()];
    let mut pos = 0usize;
    while pos < x.len() {
        let n = block.min(x.len() - pos);
        gate.process_trigger(&x[pos..pos + n], &x[pos..pos + n], n, true);
        let mut gl = vec![1.0f32; n];
        let mut gr = vec![1.0f32; n];
        gate.apply_gain(&mut gl, &mut gr, n, true);
        gains[pos..pos + n].copy_from_slice(&gl);
        pos += n;
    }
    gains
}

#[derive(Debug, Default)]
struct Mismatch {
    peak_err: f64,
    err_db: f64,
    early_close: usize,
    late_open: usize,
}

fn mismatch(y_stream: &[f32], gains: &[f32], shift: usize) -> Mismatch {
    let mut out = Mismatch::default();
    let (mut err_e, mut ref_e) = (0.0f64, 0.0f64);
    for k in shift..y_stream.len() {
        let y = f64::from(y_stream[k]);
        let as_applied = y * f64::from(gains[k]);
        let aligned = y * f64::from(gains[k - shift]);
        let e = (as_applied - aligned).abs();
        out.peak_err = out.peak_err.max(e);
        err_e += e * e;
        ref_e += aligned * aligned;
        if y.abs() > 0.01 {
            if gains[k] < 0.5 && gains[k - shift] >= 0.5 {
                out.early_close += 1;
            } else if gains[k] >= 0.5 && gains[k - shift] < 0.5 {
                out.late_open += 1;
            }
        }
    }
    out.err_db = 10.0 * (err_e / ref_e.max(1e-30)).max(1e-30).log10();
    out
}

fn tone_delay(host_rate: u32, block: usize, freq: f64, declared: f64) -> f64 {
    let omega = 2.0 * std::f64::consts::PI * freq / f64::from(host_rate);
    let total = host_rate as usize;
    let tone: Vec<f32> = (0..total)
        .map(|k| TONE_AMP * (omega * k as f64).sin() as f32)
        .collect();
    let (y, _, short, _) = run_stream(&tone, host_rate, block);
    assert_eq!(
        short, 0,
        "host {host_rate} block {block}: partial consumption/write in the streaming adapter"
    );
    let omega_hz = 2.0 * std::f64::consts::PI * freq / f64::from(host_rate);
    let from = total / 4;
    let to = 3 * total / 4;
    let phi_x = phase_of(&tone, omega_hz, from, to);
    let phi_y = phase_of(&y, omega_hz, from, to);
    let period = f64::from(host_rate) / freq;
    let base = (phi_x - phi_y).rem_euclid(2.0 * std::f64::consts::PI) / omega_hz;
    let mut best = base;
    for m in -2..=2 {
        let cand = base + f64::from(m) * period;
        if (cand - declared).abs() < (best - declared).abs() {
            best = cand;
        }
    }
    best
}

#[test]
fn c5_a7_gate_gain_is_applied_to_output_delayed_by_streaming_latency() {
    let blocks = [64usize, 256];
    let rates = [44_100u32, 48_000, 96_000];
    let freqs = [100.0f64, 1_000.0, 5_000.0];
    for &host_rate in &rates {
        for &block in &blocks {
            let (_, latency, _, _) = run_stream(&[0.0f32; 1], host_rate, block);
            let declared = latency as f64;
            let delays: Vec<String> = freqs
                .iter()
                .map(|&f| format!("{f:.0}Hz={:.2}", tone_delay(host_rate, block, f, declared)))
                .collect();
            eprintln!(
                "C5 A7 host={host_rate} block={block} L_declared={latency} measured_delay_samples[{}]",
                delays.join(" ")
            );
            if host_rate == MODEL_RATE {
                assert_eq!(latency, 0, "bypass rate must declare zero latency");
            }
        }
    }
    for &host_rate in &rates {
        let block = 64usize;
        let total = host_rate as usize;
        let env = envelope_input(host_rate, total);
        let (y_env, latency, _, _) = run_stream(&env, host_rate, block);
        let gains = gate_gains(&env, host_rate, block);
        let d = tone_delay(host_rate, block, TONE_HZ, latency as f64);
        let shift = d.round().max(0.0) as usize;
        let m = mismatch(&y_env, &gains, shift);
        eprintln!(
            "C5 A7 gate host={host_rate} block={block} shift={shift} ({:.3} ms) max|Δy|={:.3e} err_db={:.1} early_close={} late_open={}",
            shift as f64 * 1000.0 / f64::from(host_rate),
            m.peak_err,
            m.err_db,
            m.early_close,
            m.late_open
        );
    }
}
